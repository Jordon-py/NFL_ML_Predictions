import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import Card from './Card.jsx';
import TeamGrid from './TeamGrid.jsx';
import { getGameDay, getMatchupHighlights } from '../../api/client.js';
import { refreshAfter, useGameDay } from '../../hooks/useGameDay.js';

vi.mock('../../api/client.js', () => ({ getGameDay: vi.fn(), getPremiumExplanation: vi.fn(), getMatchupHighlights: vi.fn() }));
const fixture = {
  home_team: 'PHI', away_team: 'HOU', season: 2026, week: 16,
  kickoff: '2026-12-25T01:15:00Z', venue: 'Lincoln Financial Field', roof: 'outdoor',
};
const weather = {
  ...fixture, weather: { temperature_f: 0, wind_mph: 0, precipitation_pct: 0, code: 73, source: 'open-meteo' },
};
const pick = Object.freeze({ away_score: 22.35, home_score: 15.89, home_win_probability: .28,
  away_win_probability: .72, kind: 'pregame' });
const live = { ...fixture, away_score: 0, home_score: 7, state: 'live', period: 3, clock: '6:21' };
const key = '2026-16-PHI-HOU';
const board = (...games) => ({ games, season: 2026, week: 16, updated_at: '2026-12-25T03:01:00Z' });
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.resetAllMocks();
});

it('keeps weather, live scores and the original prediction distinct', () => {
  const props = { matchup: fixture, conditions: weather, prediction: pick, now: Date.parse('2026-12-23') };
  const { rerender } = render(<Card {...props} gameUpdate={{ ...live, state: 'scheduled' }} />);
  expect(screen.getByRole('table', { name: 'Forecast' })).toBeTruthy();
  const row = screen.getByLabelText(/Kickoff forecast, Lincoln Financial Field, 0°F, Snow/);
  expect(row.textContent).toContain('0 mph');
  expect(row.textContent).toContain('0%');
  fireEvent.click(row);
  expect(row.parentElement.open).toBe(true);
  rerender(<Card {...props} gameUpdate={live} />);
  expect(screen.getByText('Q3 · 6:21')).toBeTruthy();
  const scores = within(screen.getByRole('table', { name: 'Live score' }));
  expect(scores.getByText('0')).toBeTruthy();
  expect(scores.getByText('7')).toBeTruthy();
  expect(screen.getByText('HOU 22 · PHI 16')).toBeTruthy();
  rerender(<Card {...props} gameUpdate={{ ...live, state: 'halftime', period: 2 }} />);
  expect(screen.getByText('Halftime')).toBeTruthy();
  rerender(<Card {...props} gameUpdate={{ ...live, state: 'final', period: 5 }} />);
  expect(screen.getByText('Final / OT')).toBeTruthy();
  expect(screen.queryByLabelText('Official game highlights')).toBeNull();
  expect(getMatchupHighlights).not.toHaveBeenCalled();
  expect(screen.getByRole('table', { name: 'Final score' })).toBeTruthy();
  expect(screen.getByText('HOU 22 · PHI 16')).toBeTruthy();
});

it('calls out roof type, flex changes, missing forecasts and stale scores', () => {
  const props = { matchup: fixture, conditions: { ...weather, roof: 'retractable' } };
  const { rerender } = render(<Card {...props} />);
  expect(screen.getByText('Retractable roof')).toBeTruthy();
  expect(screen.getByText(/Roof position unconfirmed/)).toBeTruthy();
  rerender(<Card {...props} gameUpdate={{ ...live, kickoff: '2026-12-24T21:05:00Z', stale: true }} />);
  expect(screen.getByText('Weather unavailable')).toBeTruthy();
  expect(screen.getByRole('table', { name: 'Last score' })).toBeTruthy();
  expect(screen.queryByText('Live')).toBeNull();
  rerender(<Card matchup={fixture} gameUpdate={{ ...live, state: 'postponed' }}
    conditions={{ ...fixture, availability: 'tbd' }} />);
  expect(screen.getByText('Weather pending kickoff time')).toBeTruthy();
  expect(screen.getByText('Postponed')).toBeTruthy();
  expect(screen.queryByRole('table', { name: 'Live score' })).toBeNull();
});

it('joins by week and teams, filters live games, and never sends live scores to prediction actions', async () => {
  const other = { ...fixture, away_team: 'NYJ', home_team: 'KC' };
  const onPredict = vi.fn();
  getGameDay.mockImplementation(async feed => feed === 'weather'
    ? board(weather) : board({ ...other, state: 'scheduled' }, { ...live, kickoff: '2026-12-25T00:15:00Z' }));
  render(<TeamGrid games={[other, fixture]} onPredict={onPredict} />);
  await screen.findByText('Q3 · 6:21');
  fireEvent.click(screen.getByRole('button', { name: 'Filters & sort' }));
  fireEvent.change(screen.getByLabelText('Filter games by kickoff'), { target: { value: 'live' } });
  expect(screen.getAllByRole('article')).toHaveLength(1);
  expect(screen.getByText('Philadelphia Eagles')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Run historical forecast' }));
  const [game] = onPredict.mock.calls[0];
  expect(game.kickoff).toBe('2026-12-25T00:15:00Z');
  expect(game.home_score).toBeUndefined();
  expect(game.weather).toBeUndefined();
});

it('polls once per slate, pauses while hidden, preserves the score on error and stops at final', async () => {
  vi.useFakeTimers();
  let hidden = false;
  vi.spyOn(document, 'hidden', 'get').mockImplementation(() => hidden);
  let state = 'live';
  getGameDay.mockImplementation(async feed => {
    if (feed === 'weather') return board(weather);
    if (state === 'error') throw Error('offline');
    return board({ ...live, state });
  });
  const { result } = renderHook(() => useGameDay(2026, 16));
  const count = () => getGameDay.mock.calls.filter(([feed]) => feed === 'scoreboard').length;
  await act(() => vi.advanceTimersByTimeAsync(0));
  expect(count()).toBe(1);
  state = 'error';
  await act(() => vi.advanceTimersByTimeAsync(20_000));
  expect(count()).toBe(2);
  expect(result.current.scores.games[key]).toMatchObject({ stale: true, home_score: 7 });
  hidden = true;
  act(() => document.dispatchEvent(new Event('visibilitychange')));
  await act(() => vi.advanceTimersByTimeAsync(90_000));
  expect(count()).toBe(2);
  state = 'final';
  hidden = false;
  await act(async () => document.dispatchEvent(new Event('visibilitychange')));
  expect(result.current.scores.games[key].state).toBe('final');
  await act(() => vi.advanceTimersByTimeAsync(90_000));
  expect(count()).toBe(3);
});

it('aborts earlier weeks and discards their late responses', async () => {
  let send;
  const pending = new Promise(resolve => { send = resolve; });
  getGameDay.mockImplementation((feed, season, week) => week === 16 ? pending : Promise.resolve({
    season, week, games: [{ ...fixture, week, state: 'scheduled' }],
  }));
  const { result, rerender } = renderHook(w => useGameDay(2026, w), { initialProps: 16 });
  const signal = getGameDay.mock.calls[0][3];
  rerender(17);
  expect(signal.aborted).toBe(true);
  await act(async () => send(board(live)));
  expect(result.current.scores.games[key]).toBeUndefined();
  expect(result.current.scores.games['2026-17-PHI-HOU'].state).toBe('scheduled');
});

it('uses the earliest game to shorten polling and keeps weather separate', () => {
  const now = Date.parse(fixture.kickoff) - 61_000;
  expect(refreshAfter('scoreboard', [{ ...fixture, state: 'scheduled' }], now)).toBe(61_000);
  expect(refreshAfter('weather', [live], now)).toBe(1_800_000);
  expect(refreshAfter('scoreboard', [live], now)).toBe(20_000);
});
