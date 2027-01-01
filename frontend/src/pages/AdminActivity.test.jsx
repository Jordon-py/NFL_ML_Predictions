import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import AdminActivity from './AdminActivity';
import { loadActivity } from '../api/neonAccounts';

vi.mock('../api/neonAccounts', () => ({ loadActivity: vi.fn(), loadModelForecasts: async () => [], loadCompetition: async () => { throw Error('Offline'); }, loadVisitors: async () => ({ accounts: 1, guests: 2 }), loadWeekly: async () => null }));
vi.mock('../components/NavBar/NavBar', () => ({ default: () => null }));

function show(cloud = true) {
  return render(<MemoryRouter><AdminActivity authSession={{ cloud, userId: 'test' }} /></MemoryRouter>);
}
function report(days = 7) {
  return {
    asOf: '2026-12-31T02:00:00Z', profiles: 12, forecasters: 4, repeat: 0,
    pregame: 4, picks: 1, replays: 2, reach: { predictions: 5 }, started: '2026-12-30',
    matchups: [{ game: '2026-16-LV-DEN', fans: 2, saves: 3 }],
    daily: Array.from({ length: days }, (_, i) => ({
      day: '2026-12-' + String(32 - days + i).padStart(2, '0'),
      fans: i === 0 ? 4 : 0, pregame: i === 0 ? 4 : 0, replays: i === 0 ? 2 : 0,
    })),
  };
}

afterEach(() => { cleanup(); localStorage.clear(); vi.resetAllMocks(); });

it('never requests data for a local profile', () => {
  show(false);
  expect(screen.getByRole('alert').textContent).toContain('Admin access required');
  expect(loadActivity).not.toHaveBeenCalled();
});

it('shows retained saves and drops the report if refresh loses permission', async () => {
  loadActivity.mockResolvedValueOnce(report()).mockRejectedValueOnce({ code: '42501' });
  show();
  await screen.findByText('25%');
  expect(screen.getByRole('rowheader').textContent).toContain('DEN at LV');
  fireEvent.change(screen.getByRole('slider'), { target: { value: '0' } });
  expect(screen.getByRole('slider').getAttribute('aria-valuetext')).toContain('4 pregame');
  fireEvent.click(screen.getByRole('button', { name: 'Refresh dashboard' }));
  expect((await screen.findByRole('alert')).textContent).toContain('Admin access required');
  expect(screen.queryByText('25%')).toBeNull();
});

it('retries a failed query and switches time windows without dividing by zero', async () => {
  loadActivity.mockRejectedValueOnce(new Error('Connection failed')).mockResolvedValueOnce(report())
    .mockResolvedValueOnce({ ...report(30), pregame: 0, picks: 0, started: null, reach: {} });
  show();
  fireEvent.click(await screen.findByText('Try again'));
  await screen.findByText('25%');
  fireEvent.click(screen.getByText('30 days'));
  await waitFor(() => expect(loadActivity).toHaveBeenLastCalledWith(30));
  await screen.findByText('No pregame forecasts saved yet.');
  expect(screen.getByRole('slider').max).toBe('29');
  expect(screen.queryByText('25%')).toBeNull();
});

it('restores the range for this account without saving report data', async () => {
  localStorage.setItem('nfl.admin.days.test', '30');
  loadActivity.mockResolvedValueOnce(report(30));
  show();
  await screen.findByText('25%');
  expect(loadActivity).toHaveBeenCalledWith(30);
  expect(localStorage.getItem('nfl.admin.days.test')).toBe('30');
});

it('exports only aggregate fields for the chosen dates', async () => {
  const { activityCsv } = await import('../utils/activityCsv');
  const csv = activityCsv({ ...report(), email: 'private', owner: 'private' });
  expect(csv).toContain('Daily,2026-12-25,2026-12-25,Saves,Pregame,4');
  expect(csv).toContain('2026 Week 16 DEN at LV,Fans,2');
  expect(csv).toContain('Reach,2026-12-30,2026-12-31,Predictions,Accounts,5');
  expect(csv).not.toMatch(/private|owner|email/);
  expect(activityCsv({ ...report(), started: null })).not.toContain('Reach,');
});

it('selects the most recent peak on a quiet day and jumps back to today', async () => {
  const data = report();
  data.daily[3] = { ...data.daily[0], day: data.daily[3].day };
  loadActivity.mockResolvedValueOnce({ ...data, repeat: 4, pregame: 8, replays: 4 });
  show();
  const slider = await screen.findByRole('slider');
  expect(slider.value).toBe('3');
  fireEvent.click(screen.getByRole('button', { name: /Today/ }));
  expect(slider.value).toBe('6');
  fireEvent.click(screen.getByRole('button', { name: /Peak/ }));
  expect(slider.getAttribute('aria-valuetext')).toContain('Dec 28');
  expect(screen.getByText('100%')).toBeTruthy();
});

it('keeps missing denominators distinct from zero in the report and CSV', async () => {
  const { activitySummary, activityCsv } = await import('../utils/activityCsv');
  expect(activitySummary({ ...report(), repeat: 2 })).toEqual({ saves: 6, repeatRate: 50, perFan: 1.5 });
  const empty = { ...report(), forecasters: 0, pregame: 0, replays: 0, picks: 0,
    daily: report().daily.map(d => ({ ...d, fans: 0, pregame: 0, replays: 0 })), matchups: [] };
  expect(activityCsv(empty)).toContain('Repeat rate (%),\r\n');
  loadActivity.mockResolvedValueOnce(empty);
  show();
  await screen.findByText('No forecasts saved in this period.');
  expect(screen.queryByRole('slider')).toBeNull();
  expect(screen.getAllByText('—')).toHaveLength(3);
});
