import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import WeekCarousel, { MatchupDeck } from './WeekCarousel';

const kickoff = Date.parse('2027-01-02T21:00:00Z');
const player = { name: 'Example Starter', short: 'E. Starter', position: 'QB', status: 'Out', date: kickoff - 86400000 };
const games = ['BUF-MIA', 'KC-LAC', 'DET-CHI', 'GB-MIN', 'DEN-LV'].map(id => {
  const [away, home] = id.split('-');
  return { id, kickoff, away: { code: away, record: '9-6', injuries: [player] },
    home: { code: home, record: '8-7', injuries: null } };
});
const cards = () => screen.getAllByRole('button', { name: /Open injury report/ });
const advance = ms => act(() => vi.advanceTimersByTime(ms));

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(kickoff - 3600000);
  vi.stubGlobal('matchMedia', () => ({ matches: false }));
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

it('rotates two matchups every seven seconds and wraps an odd slate without a blank card', () => {
  render(<MatchupDeck games={games} />);
  expect(cards()).toHaveLength(2);
  advance(6999);
  expect(cards()[0].textContent).toContain('Bills');
  advance(1);
  expect(cards()[0].textContent).toContain('Lions');
  advance(7000);
  expect(cards()[0].textContent).toContain('Broncos');
  expect(cards()[1].textContent).toContain('Bills');
  advance(7000);
  expect(cards()[0].textContent).toContain('Bills');
});

it('respects pause, keyboard navigation and touch gestures without opening a dialog on swipe', () => {
  render(<MatchupDeck games={games} />);
  fireEvent.click(screen.getByLabelText('Pause carousel'));
  advance(14000);
  expect(cards()[0].textContent).toContain('Bills');
  fireEvent.keyDown(cards()[0], { key: 'ArrowLeft' });
  expect(cards()[0].textContent).toContain('Broncos');
  fireEvent.touchStart(cards()[0], { touches: [{ clientX: 230, clientY: 28 }] });
  fireEvent.touchEnd(cards()[0], { changedTouches: [{ clientX: 40, clientY: 32 }] });
  expect(cards()[0].textContent).toContain('Bills');
  expect(screen.queryByRole('dialog')).toBeNull();
  fireEvent.click(screen.getByLabelText('Play carousel'));
  advance(7000);
  expect(cards()[0].textContent).toContain('Lions');
});

it('pauses while reading both teams and restarts after dismissal', () => {
  render(<MatchupDeck games={games} />);
  fireEvent.click(cards()[0]);
  const dialog = within(screen.getByRole('dialog'));
  expect(dialog.getByText(player.name)).toBeTruthy();
  expect(dialog.getByText('Injury report unavailable.')).toBeTruthy();
  advance(9000);
  expect(cards()[0].textContent).toContain('Bills');
  fireEvent.click(dialog.getByLabelText('Close injury report'));
  advance(7000);
  expect(cards()[0].textContent).toContain('Lions');
});

it('starts paused for reduced motion and hides redundant controls for short schedules', () => {
  vi.stubGlobal('matchMedia', () => ({ matches: true }));
  const { rerender } = render(<MatchupDeck games={games} />);
  advance(14000);
  expect(cards()[0].textContent).toContain('Bills');
  expect(screen.getByLabelText('Play carousel')).toBeTruthy();
  rerender(<MatchupDeck games={games.slice(0, 1)} />);
  expect(screen.queryByLabelText('Next matchups')).toBeNull();
  expect(cards()).toHaveLength(1);
});

it('falls back to scheduled games on feed failure and removes each at kickoff', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(Error('offline')));
  const scheduled = { away_team: 'BUF', home_team: 'MIA', kickoff: new Date(kickoff).toISOString(), week: 17 };
  await act(async () => { render(<WeekCarousel schedule={[scheduled, { ...scheduled, kickoff: '2020-10-01' }]} />); });
  expect(cards()).toHaveLength(1);
  expect(cards()[0].textContent).toContain('Report unavailable');
  await act(async () => { await vi.advanceTimersByTimeAsync(3600000); });
  expect(screen.queryByLabelText('Upcoming matchups')).toBeNull();
});
