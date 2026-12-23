import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { useAuthSession } from '../hooks/useAuthSession';
import { hasPick, comparePick, canPick } from '../utils/personalScores';
import { limitHistory, savedForecast } from '../utils/localProfiles';
import { MAX_HISTORY_ENTRIES } from '../utils/predictionContextUtils';
import HistoryChart from './HistoryChart';
import { useScorePrompt } from './ScorePick';

const game = { season: 2026, week: 16, home_team: 'PHI', away_team: 'HOU', home_score: 16.2, away_score: 22.1,
  kind: 'pregame', kickoff: '2099-12-25T01:15:00Z' };
const scores = { pick_home: 0, pick_away: 21 };
const final = { final_away_score: 21, final_home_score: 0 };
const submit = () => fireEvent.click(screen.getByRole('button', { name: 'Save pick' }));
const enter = (away, home) => {
  const inputs = screen.getAllByRole('textbox');
  for (const [i, value] of [away, home].entries()) fireEvent.change(inputs[i], { target: { value } });
};
afterEach(() => { cleanup(); localStorage.clear(); sessionStorage.clear(); });

function Prompt({ save }) {
  const [offer, prompt] = useScorePrompt(save);
  return <><button onClick={() => offer(game)}>Ask</button>{prompt}</>;
}

it('allows skipping without saving and an empty field is never treated as zero', () => {
  const save = vi.fn();
  render(<MemoryRouter><Prompt save={save} /></MemoryRouter>);
  fireEvent.click(screen.getByText('Ask'));
  for (const away of ['', '-1', '1.5', '1e2', '1000']) {
    enter(away, '0');
    submit();
    expect(screen.getByRole('alert').textContent).toContain('whole numbers');
  }
  fireEvent.click(screen.getByText('Skip'));
  expect(save).not.toHaveBeenCalled();
  expect(screen.queryByLabelText('Houston Texans score')).toBeNull();
});

it('keeps a failed draft, then confirms a successful retry including a shutout', async () => {
  const save = vi.fn().mockResolvedValueOnce({ ok: false, message: 'Offline' }).mockResolvedValue({ ok: true });
  render(<MemoryRouter><Prompt save={save} /></MemoryRouter>);
  fireEvent.click(screen.getByText('Ask'));
  enter('21','0');
  submit();
  await screen.findByText('Offline');
  expect(screen.getByLabelText('Philadelphia Eagles score').value).toBe('0');
  submit();
  expect((await screen.findByRole('status')).textContent).toContain('HOU 21 – 0 PHI');
  expect(save).toHaveBeenLastCalledWith(game, scores);
});

it('persists to the right profile, keeps the original forecast and locks after a final', () => {
  const hook = renderHook(useAuthSession);
  const session = hook.result;
  let row;
  act(() => { session.current.addProfile({ name: 'Fan', color: 'Sky' }); });
  act(() => { row = session.current.saveForecast(game).saved; });
  act(() => { expect(session.current.savePick(row, scores).ok).toBe(true); });
  act(() => { session.current.saveForecast({ ...game, away_score: 28 }); });
  hook.unmount();
  const { result } = renderHook(useAuthSession);
  expect(result.current.user.history).toEqual([{ ...row, ...scores }]);
  act(() => { result.current.applyResults([{ ...game, home_score: 0, away_score: 21 }]); });
  expect(result.current.user.history[0]).toMatchObject({ ...final, ...scores, away_score: 22.1 });
  expect(result.current.savePick(row, { ...scores, pick_away: 0 }).ok).toBe(false);
  const stale = result.current.savePick;
  act(() => { result.current.addProfile({ name: 'Second', color: 'Mint' }); });
  expect(stale(row, scores).ok).toBe(false);
  expect(result.current.user.history).toHaveLength(0);
});

it('preserves personal picks past the browser forecast cache limit', () => {
  const old = { ...game, ...scores };
  const rows = limitHistory([...Array(MAX_HISTORY_ENTRIES + 2).fill(game), old]);
  expect(rows).toHaveLength(MAX_HISTORY_ENTRIES + 1);
  expect(rows.at(-1)).toBe(old);
  expect(hasPick(savedForecast({ ...game, pick_home: 0 }))).toBe(false);
});

it('requires an upcoming scheduled matchup and valid pregame scores', () => {
  expect(canPick(game, Date.parse(game.kickoff) - 1)).toBe(true);
  expect(canPick(game, Date.parse(game.kickoff))).toBe(false);
  for (const patch of [{ kickoff: undefined }, { kind: 'replay' }, final, { away_score: NaN }]) {
    expect(canPick({ ...game, ...patch })).toBe(false);
  }
});

it('compares both displayed scores including ties without grading replays or pending games', () => {
  const row = { ...game, ...scores, ...final };
  expect(comparePick(row)).toEqual({ yours: 0, model: 17, result: 'you' });
  expect(comparePick({ ...row, pick_home: 17 }).result).toBe('draw');
  expect(comparePick({ ...row, pick_away: 0, pick_home: 21 }).result).toBe('model');
  expect(comparePick({ ...row, kind: 'replay' })).toBeNull();
  expect(comparePick({ ...row, final_away_score: undefined })).toBeNull();
});

it('shows all three scorelines and filters to personal picks while leaving skipped scores absent', () => {
  render(<HistoryChart history={[{...game, ...scores, ...final}, { ...game, home_team: 'SEA' }]} onSavePick={vi.fn()} />);
  const item = within(screen.getByRole('article', { name: /HOU@PHI/ }));
  expect(item.getAllByRole('columnheader').map(th => th.textContent)).toEqual(['Team', 'Model', 'Your pick', 'Final']);
  expect(item.getAllByRole('cell').map(td => td.textContent)).toEqual(['22','21','21','16','0','0']);
  expect(item.getByText(/Perfect pick/)).toBeTruthy();
  expect(item.queryByRole('button')).toBeNull();
  fireEvent.click(screen.getByText('My picks'));
  expect(screen.queryByRole('article', { name: /HOU@SEA/ })).toBeNull();
});

it('keeps pending picks editable without presenting an empty competition record', () => {
  render(<MemoryRouter><HistoryChart history={[{ ...game, ...scores }, { ...game, home_team: 'SEA' }]}
    onSavePick={vi.fn()} /></MemoryRouter>);
  expect(screen.getByText(/1 pick pending/)).toBeTruthy();
  expect(screen.queryByRole('region', { name: 'Your score record' })).toBeNull();
  expect(screen.getByRole('button', { name: 'Add pick for HOU at SEA' })).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Edit pick for HOU at PHI' }));
  expect(screen.getByLabelText('Houston Texans score').value).toBe('21');
  expect(screen.getByLabelText('Philadelphia Eagles score').value).toBe('0');
});
