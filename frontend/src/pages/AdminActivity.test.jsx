import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import AdminActivity from './AdminActivity';
import { loadActivity } from '../api/neonAccounts';

vi.mock('../api/neonAccounts', () => ({ loadActivity: vi.fn() }));
vi.mock('../components/NavBar/NavBar', () => ({ default: () => null }));

function show(cloud = true) {
  return render(<MemoryRouter><AdminActivity authSession={{ cloud }} /></MemoryRouter>);
}
function report(days = 7) {
  return {
    asOf: '2026-12-31T02:00:00Z', profiles: 12, forecasters: 4, repeat: 1,
    pregame: 4, picks: 1, replays: 2, reach: { predictions: 5 }, started: '2026-12-30',
    matchups: [{ game: '2026-16-LV-DEN', fans: 2, saves: 3 }],
    daily: Array.from({ length: days }, (_, i) => ({
      day: '2026-12-' + String(32 - days + i).padStart(2, '0'),
      fans: i === 0 ? 4 : 0, pregame: i === 0 ? 4 : 0, replays: i === 0 ? 2 : 0,
    })),
  };
}

afterEach(() => { cleanup(); vi.resetAllMocks(); });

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
