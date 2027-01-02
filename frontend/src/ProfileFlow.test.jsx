import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import App from './App';
import { predictGame, getPredictionHistory, clearPredictionHistory } from './api/client';

vi.mock('./api/client', async (original) => {
  const game = { home_team: 'BUF', away_team: 'KC', season: 2026, week: 16 };
  return {
    ...(await original()),
    getHealthStatus: async () => ({ status: 'healthy' }),
    getOffseasonStatus: async () => ({}),
    getTeamLogos: async () => ({}),
    getScheduleForWeek: async () => [game],
    getNextWeekSchedule: async () => [game],
    getSeasonContext: async () => ({ current_season: 2026, display_week: 16 }),
    getPredictionHistory: vi.fn(), clearPredictionHistory: vi.fn(),
    predictGame: vi.fn(async () => ({ ...game, home_score: 27, away_score: 17, home_win_probability: .72 })),
    getCompletedScores: async () => [{ ...game, home_score: 30, away_score: 7 }],
  };
});

afterEach(() => {
  cleanup();
  localStorage.clear();
  sessionStorage.clear();
  window.history.replaceState(null, '', '/');
});

it('round-trips two local profiles, keeps history separate and only removes the confirmed profile', async () => {
  window.history.replaceState(null, '', '/app?season=2026&week=16');
  const click = async (name, role = 'button') => fireEvent.click(await screen.findByRole(role, { name }, { timeout: 5000 }));
  const enter = async (name, scope = screen) =>
    fireEvent.change(await scope.findByLabelText('Display name'), { target: { value: name } });

  render(<App />);
  await click('Use a browser-only profile');
  await enter('Sky');
  await click('Create profile & open Week 16');
  await click('Generate prediction');
  await screen.findByText('Projected score');
  expect(predictGame).toHaveBeenCalledWith(expect.objectContaining({ home_team: 'BUF' }), null, { local: true });
  await click('History', 'link');
  const score = within(await screen.findByRole('table', { name: 'KC at BUF scores' }));
  await score.findByText('30');
  expect(score.getAllByRole('cell').map(cell => cell.textContent)).toEqual(['17', '7', '27', '30']);
  await click('Account', 'link');
  await screen.findByRole('link', { name: '1 saved forecast' });
  await click('Add profile');
  await enter('Gold', within(screen.getByRole('region', { name: 'Create your profile' })));
  await click('Create profile');
  await screen.findByRole('button', { name: 'Generate prediction' });
  expect(screen.queryByText('Projected score')).toBeNull();
  await click('History', 'link');
  await screen.findByText(/No saved predictions yet/);
  await click('Sign out');
  await click('Use a browser-only profile');
  await click('Open Sky');
  await screen.findByText('Projected score');
  await click('Account', 'link');
  await enter('Minty');
  await click('Save changes');
  await screen.findByText('Profile saved.');
  await click('Open Gold');
  await screen.findByRole('button', { name: 'Generate prediction' });
  await click('Account', 'link');
  await click('Remove profile');
  await screen.findByText('Remove Gold from this browser? This cannot be undone.');
  await click('Cancel');
  await click('Remove profile');
  await click('Yes, remove profile');
  await click('Use a browser-only profile');
  await screen.findByRole('button', { name: 'Open Minty' });
  expect(screen.queryByRole('button', { name: 'Open Gold' })).toBeNull();
  await click('Open Minty');
  await screen.findByText('Projected score');
  expect(getPredictionHistory).not.toHaveBeenCalled();
  expect(clearPredictionHistory).not.toHaveBeenCalled();
}, 15000);
