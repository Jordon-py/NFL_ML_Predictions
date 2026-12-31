import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import AdminCompetition from './AdminCompetition';
import { resolveScores } from '../utils/competition';
import { loadCompetition } from '../api/neonAccounts';

vi.mock('../api/neonAccounts', () => ({ loadCompetition: vi.fn() }));
afterEach(() => { cleanup(); vi.resetAllMocks(); });
const game = { season: 2026, week: 16, home_team: 'LV', away_team: 'DEN',
  home_score: 0, away_score: 21, status: 'final' };
const key = '2026-16-LV-DEN';

it('deduplicates season requests and matches exact games, including zero and legacy kickoff', async () => {
  const results = vi.fn(async () => [game, { ...game, week: 15, status: 'live' }, { ...game, week: 14, home_score: null }]);
  const schedule = vi.fn(async () => [{ ...game, kickoff: '2026-12-26T00:00:00Z' }]);
  const report = await resolveScores({ [key]: true, '2026-15-LV-DEN': false, '2026-14-LV-DEN': false }, results, schedule);
  expect(results).toHaveBeenCalledTimes(1);
  expect(schedule).toHaveBeenCalledWith(2026,16);
  expect(report.scores).toEqual({ [key]: { home: 0, away: 21, kickoff: '2026-12-26T00:00:00Z' } });
});

it('excludes conflicting finals and flags unavailable seasons', async () => {
  const results = async season => {
    if (season === 2025) throw Error('offline');
    return [game, { ...game, away_score: 17 }];
  };
  expect(await resolveScores({ [key]: false, '2025-16-LV-DEN': false }, results)).toEqual({ partial: true, scores: {} });
});

it('filters current favorites without collapsing duplicate display names', async () => {
  const fan = { name: 'Alex', team: 'LV', saves: 3, picks: 2, wins: 1, losses: 0, draws: 1, identical: 1 };
  loadCompetition.mockResolvedValueOnce({}).mockResolvedValueOnce([fan, { ...fan, team: null }]);
  render(<AdminCompetition onDenied={vi.fn()} />);
  fireEvent.click(await screen.findByRole('button', { name: /Raiders/ }));
  expect(screen.getByText(/matched the model/).textContent).toContain('2 draws, 2 matched');
  expect(screen.getAllByText('Alex')).toHaveLength(1);
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'other' } });
  expect(screen.getByText('No matching profiles.')).toBeTruthy();
  fireEvent.click(screen.getByText('Reset'));
  expect(screen.getAllByText('Alex')).toHaveLength(2);
});

it('clears access on a denied second request', async () => {
  const deny = vi.fn();
  loadCompetition.mockResolvedValueOnce({}).mockRejectedValueOnce({ code: '42501' });
  render(<AdminCompetition onDenied={deny} />);
  await waitFor(() => expect(deny).toHaveBeenCalledOnce());
});
