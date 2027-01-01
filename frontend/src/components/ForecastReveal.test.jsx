import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { buildMatchupKey } from '../utils/gameUtils';
import Card from './Card/Card';
import { useScorePrompt } from './ScorePick';

const first = {
  season: 2026, week: 17, away_team: 'KC', home_team: 'BUF', kind: 'pregame',
  kickoff: '2099-01-01T13:00:00Z', away_score: 31, home_score: 19,
  away_win_probability: .73, home_win_probability: .27, expert_reasoning: 'Chiefs favored',
};
const second = { ...first, away_team: 'HOU', home_team: 'PHI', away_score: 24 };

function Matchups({ save }) {
  const [offer, prompt, concealed] = useScorePrompt(save);
  return <>
    <button onClick={() => { offer(first); offer(second); }}>Offer both</button>
    {[first, second].map(game => <Card key={game.home_team} matchup={game} prediction={game}
      concealed={concealed.has(buildMatchupKey(game))} />)}
    {prompt}
  </>;
}

function start(save = vi.fn()) {
  render(<MemoryRouter><Matchups save={save} /></MemoryRouter>);
  fireEvent.click(screen.getByText('Offer both'));
  return save;
}

const scores = () => document.querySelector('.pick-model strong').textContent;
const advance = ms => act(() => { vi.advanceTimersByTime(ms); });
afterEach(() => { cleanup(); vi.useRealTimers(); });

it('hides scores, win chances, commentary and announcements for each queued matchup until dismissed', () => {
  const save = start();
  expect(document.body.textContent).not.toMatch(/31|73%|Chiefs favored|by 12|50 pts/);
  expect(document.querySelector('[data-leader]')).toBeNull();
  expect(screen.queryByText('Details')).toBeNull();
  fireEvent.click(screen.getByText('Skip'));
  const [a,b] = screen.getAllByRole('article');
  expect(a.textContent).toContain('KC by 12');
  expect(a.textContent).toContain('73%');
  expect(b.textContent).not.toMatch(/24|73%|Chiefs favored/);
  expect(scores()).not.toContain('24');
  fireEvent.click(screen.getByRole('dialog'));
  expect(b.textContent).toContain('HOU by 5');
  expect(save).not.toHaveBeenCalled();
});

it('reveals a blank forecast without submitting, and starts the next timer only when that dialog opens', () => {
  vi.useFakeTimers();
  const save = start();
  advance(11999);
  expect(scores()).not.toContain('31');
  advance(1);
  expect(scores()).toContain('KC 31 – 19 BUF');
  expect(screen.getAllByRole('textbox').every(field => field.value === '')).toBe(true);
  fireEvent.click(screen.getByText('Skip'));
  expect(scores()).not.toContain('24');
  advance(12000);
  expect(scores()).toContain('HOU 24 – 19 PHI');
  expect(save).not.toHaveBeenCalled();
});

it('stops the timer for a partial pick and reveals only after a successful save, including zero scores', async () => {
  vi.useFakeTimers();
  const save = start(vi.fn().mockResolvedValueOnce({ ok: false, message: 'Offline' }).mockResolvedValue({ ok: true }));
  const [away, home] = screen.getAllByRole('textbox');
  fireEvent.change(away, { target: { value: '0' } });
  advance(30000);
  expect(scores()).not.toContain('31');
  fireEvent.change(home, { target: { value: '21' } });
  const submit = () => act(async () => { fireEvent.click(screen.getByText('Save pick')); });
  await submit();
  expect(screen.getByRole('alert').textContent).toBe('Offline');
  expect(scores()).not.toContain('31');
  expect(away.value).toBe('0');
  await submit();
  expect(save).toHaveBeenLastCalledWith(first, { pick_away: 0, pick_home: 21 });
  expect(screen.getAllByRole('article')[0].textContent).toContain('KC by 12');
  expect(scores()).not.toContain('24');
});
