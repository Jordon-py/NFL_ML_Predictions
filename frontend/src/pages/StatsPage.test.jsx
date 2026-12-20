import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { expect, it, vi } from 'vitest';
import { getHealthStatus, getNextWeekSchedule } from '../api/client.js';
import StatsPage from './StatsPage.jsx';

vi.mock('../api/client.js', () => ({ getHealthStatus: vi.fn(), getNextWeekSchedule: vi.fn() }));

it('keeps service readiness visible when the schedule fails and retries to an exact slate link', async () => {
  getHealthStatus.mockResolvedValue({ status: 'healthy' });
  getNextWeekSchedule.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce([
    { away_team: 'KC', home_team: 'BUF', season: 2026, week: 16, kickoff: '2026-12-20T19:00:00Z' },
  ]);
  render(<MemoryRouter><StatsPage /></MemoryRouter>);
  const status = screen.getByRole('region', { name: 'Forecast service' });
  expect(await within(status).findByText('Ready')).toBeTruthy();
  expect(await screen.findByText(/Couldn’t load the schedule/)).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Refresh overview' }));
  expect((await screen.findByRole('link', { name: 'Open Week 16' })).getAttribute('href')).toBe('/app?season=2026&week=16');
});
