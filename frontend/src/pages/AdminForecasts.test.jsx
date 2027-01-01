import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { loadModelForecasts } from '../api/neonAccounts';
import { getCompletedScores } from '../api/client';
import { gradeForecasts, chartSeries } from '../utils/forecastReport';
import AdminForecasts from './AdminForecasts';

vi.mock('../api/neonAccounts', () => ({ loadModelForecasts: vi.fn() }));
vi.mock('../api/client', () => ({ getCompletedScores: vi.fn() }));
afterEach(() => { cleanup(); vi.resetAllMocks(); });

const one = { game: '2026-16-SEA-LAR', home: 24, away: 20, homeChance: .6, awayChance: .4 };
const two = { game: '2026-16-LV-DEN', home: 20.3, away: 20.4, homeChance: .49, awayChance: .51 };
const tied = { ...one, game: '2026-16-CHI-GB' };
const pending = { ...one, game: '2026-17-NE-KC' };

it('orients the margin to the pick and uses unrounded predictions for mean absolute error', () => {
  const rows = gradeForecasts([one, two], {
    [one.game]: { home: 27, away: 20 }, [two.game]: { home: 17, away: 10 },
  });
  expect(rows.map(row => row.outcome)).toEqual(['correct', 'missed']);
  expect(rows[1].margin.actual).toBe(-7);
  expect(chartSeries(rows, 'margin').mae).toBeCloseTo(5.05);
  expect(chartSeries(rows, 'total').mae).toBeCloseTo(8.35);
  expect(chartSeries(rows, 'margin').ticks).toContain(0);
});

it('keeps ties and unplayed games out of accuracy, filters misses and handles weekly empty states', async () => {
  loadModelForecasts.mockResolvedValue([one, two, tied, pending]);
  getCompletedScores.mockResolvedValue([
    { home_team: 'SEA', away_team: 'LA', home_score: 17, away_score: 0 },
    { home_team: 'LV', away_team: 'DEN', home_score: 17, away_score: 10 },
    { home_team: 'CHI', away_team: 'GB', home_score: 10, away_score: 10 },
  ].map(row => ({ ...row, status: 'final', season: 2026, week: 16 })));
  render(<AdminForecasts onDenied={vi.fn()} />);
  await screen.findByRole('img', { name: '50% correct' });
  expect(screen.getByText('1 without a final · 1 tied')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: '1 Missed' }));
  expect(screen.queryByRole('button', { name: /LAR at SEA/ })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Total' }));
  expect(screen.getByText('40.7 → 27')).toBeTruthy();
  fireEvent.click(screen.getByText('Show all games'));
  fireEvent.change(screen.getByRole('combobox'), { target: { value: '2026 · Week 17' } });
  expect(screen.getByText(/No winners to grade/)).toBeTruthy();
  expect(getCompletedScores).toHaveBeenCalledTimes(1);
});

it('never turns a missing score feed into a loss', async () => {
  loadModelForecasts.mockResolvedValue([one]);
  getCompletedScores.mockRejectedValue(Error('offline'));
  render(<AdminForecasts onDenied={vi.fn()} />);
  await screen.findByText(/Some finals are unavailable/);
  expect(screen.queryByRole('img')).toBeNull();
});

it('clears the dashboard on revoked access', async () => {
  const deny = vi.fn();
  loadModelForecasts.mockRejectedValue({ code: '42501' });
  render(<AdminForecasts onDenied={deny} />);
  await waitFor(() => expect(deny).toHaveBeenCalledOnce());
  expect(getCompletedScores).not.toHaveBeenCalled();
});
