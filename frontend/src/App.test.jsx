import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import App from './App';
import { getScheduleForWeek, getNextWeekSchedule } from './api/client.js';

vi.mock('./hooks/useAuthSession', () => ({
  useAuthSession: () => ({ isAuthenticated: true, userId: 'fan', user: { name: 'Fan' } }),
}));
vi.mock('./components/Card/TeamGrid.jsx', () => ({ default: () => null }));
vi.mock('./api/client.js', () => ({
  getOffseasonStatus: async () => ({ offseason_mode: false }),
  getHealthStatus: async () => ({ status: 'healthy' }),
  getTeamLogos: async () => ({}),
  getHistorySummary: async () => ({}),
  getPredictionHistory: async () => ({ entries: [] }),
  getScheduleForWeek: vi.fn(async (season, week) => [{ season, week }]),
  getNextWeekSchedule: vi.fn(async () => [{ season: 2026, week: 15 }]),
  getSeasonContext: async ([game]) => ({ current_season: game.season, display_week: game.week }),
}));

afterEach(() => {
  cleanup();
  window.history.replaceState(null, '', '/');
});

it('keeps the address and loaded week together across navigation, Back, Forward, and upcoming', async () => {
  window.history.replaceState(null, '', '/app?season=2026&week=16');
  render(<App />);
  const displayed = (week) => screen.findByRole('heading', { name: `Week ${week} predictions` }, { timeout: 5000 });
  await displayed(16);
  fireEvent.click(screen.getByRole('button', { name: /next week/i }));
  await displayed(17);
  expect(window.location.search).toBe('?season=2026&week=17');
  expect(getScheduleForWeek).toHaveBeenCalledTimes(2);

  const traverse = (method) => act(() => new Promise((resolve) => {
    window.addEventListener('popstate', () => resolve(), { once: true });
    window.history[method]();
  }));
  await traverse('back');
  await displayed(16);
  expect(window.location.search).toBe('?season=2026&week=16');
  await traverse('forward');
  await displayed(17);

  fireEvent.click(screen.getByRole('button', { name: 'Jump to week' }));
  fireEvent.click(screen.getByRole('button', { name: 'Upcoming games' }));
  await displayed(15);
  expect(window.location.pathname + window.location.search).toBe('/app');
  expect(getNextWeekSchedule).toHaveBeenCalledTimes(1);
});
