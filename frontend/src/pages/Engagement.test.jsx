import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { LiveVisitors, WeeklyReport } from './Engagement';
import { loadVisitors, loadWeekly } from '../api/neonAccounts';

vi.mock('../api/neonAccounts', () => ({ loadVisitors: vi.fn(), loadWeekly: vi.fn() }));
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.resetAllMocks(); });

it('shows zero separately from outages, refreshes and handles loss of access', async () => {
  vi.useFakeTimers();
  const onDenied = vi.fn();
  loadVisitors.mockResolvedValueOnce({ guests: 0, accounts: 0 })
    .mockRejectedValueOnce(new Error('offline'))
    .mockResolvedValueOnce({ guests: 5, accounts: 4 })
    .mockRejectedValueOnce({ code: '42501' });
  await act(async () => { render(<LiveVisitors onDenied={onDenied} />); });
  const live = screen.getByRole('region', { name: 'Live visitors' });
  expect(live.querySelector('strong').textContent).toBe('0');
  const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(30000); });
  await tick();
  expect(live.textContent).toContain('unavailable');
  await tick();
  expect(live.querySelector('strong').textContent).toBe('9');
  await tick();
  expect(onDenied).toHaveBeenCalledOnce();
  cleanup();
  await tick();
  expect(loadVisitors).toHaveBeenCalledTimes(4);
});

it('labels partial coverage, changes in saves and missing score denominators', async () => {
  const week = { start: '2026-12-22', end: '2026-12-28', forecasters: 2, repeat: 0,
    saves: 2, pregame: 0, replays: 2, picks: 0, coverage: 'partial', reach: {} };
  loadWeekly.mockResolvedValueOnce({ latest: week, prior: { ...week, saves: 1 } });
  render(<WeeklyReport onDenied={vi.fn()} />);
  fireEvent.click(await screen.findByText('Weekly report'));
  expect(screen.getByText('+1 save')).toBeTruthy();
  expect(screen.getByText('Partial week of tracking')).toBeTruthy();
  expect(screen.getByText('—')).toBeTruthy();
});
