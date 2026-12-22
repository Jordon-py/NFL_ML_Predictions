import { afterEach, it, expect, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import Card from './Card.jsx';

const matchup = { season: 2026, week: 16, away_team: 'HOU', home_team: 'PHI' };
const pick = {
  away_score: 22, home_score: 16,
  away_win_probability: .72, home_win_probability: .28,
};
const button = (name) => screen.getByRole('button', { name });
const split = () => screen.getByRole('article').querySelector('[data-leader]');

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('retains the same focused control through a request, retry, details and reset', () => {
  const props = { matchup, onClick: vi.fn(), onReset: vi.fn() };
  const { rerender } = render(<Card {...props} />);
  const trigger = button('Generate prediction');
  trigger.focus();
  fireEvent.click(trigger);
  rerender(<Card {...props} loading />);
  expect(trigger.getAttribute('aria-disabled')).toBe('true');
  fireEvent.click(trigger);
  expect(props.onClick).toHaveBeenCalledTimes(1);
  expect(document.activeElement).toBe(trigger);
  rerender(<Card {...props} error="offline" />);
  expect(button('Try again')).toBe(trigger);
  fireEvent.click(trigger);
  expect(props.onClick).toHaveBeenCalledTimes(2);
  rerender(<Card {...props} prediction={pick} />);
  expect(button('Details')).toBe(trigger);
  expect(document.activeElement).toBe(trigger);
  expect(screen.getByRole('status').textContent).toContain('HOU 22, PHI 16');
  fireEvent.click(trigger);
  const reset = button('Reset prediction');
  reset.focus();
  fireEvent.keyDown(reset, { key: 'Escape' });
  expect(document.activeElement).toBe(trigger);
  expect(trigger.getAttribute('aria-expanded')).toBe('false');
  expect(props.onReset).not.toHaveBeenCalled();
  fireEvent.click(trigger);
  fireEvent.click(reset);
  expect(props.onReset).toHaveBeenCalledWith(matchup);
  rerender(<Card {...props} />);
  expect(button('Generate prediction')).toBe(document.activeElement);
});

it('scales the comparison by the displayed away percentage independently of the score', () => {
  const { rerender } = render(<Card matchup={matchup} prediction={{
    ...pick, away_win_probability: .445, home_win_probability: .555,
  }} />);
  expect(split().style.getPropertyValue('--away-share')).toBe('44%');
  expect(split().dataset.leader).toBe('home');
  expect(screen.getByText('HOU by 6')).toBeTruthy();
  rerender(<Card matchup={matchup} prediction={{ ...pick, away_win_probability: .5, home_win_probability: .5 }} />);
  expect(split().dataset.leader).toBe('even');
  expect(screen.getAllByText('50%')).toHaveLength(2);
  rerender(<Card matchup={matchup} prediction={{ ...pick, away_win_probability: 0, home_win_probability: 1 }} />);
  expect(split().style.getPropertyValue('--away-share')).toBe('0%');
  expect(split().children).toHaveLength(0);
});

it.each([[.49, .5], [undefined, .7], [-.1, 1.1], [NaN, NaN]])(
  'omits the split for unusable odds %s and %s', (away, home) => {
    render(<Card matchup={matchup} prediction={{ ...pick, away_win_probability: away, home_win_probability: home }} />);
    expect(split()).toBeNull();
    expect(screen.getByText('38 pts')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe('');
  }
);

it('keeps a failed save visible without opening the panel', () => {
  const retry = vi.fn();
  render(<Card matchup={matchup} onClick={retry} prediction={{ ...pick, kind: 'pregame', saveError: 'Offline' }} />);
  expect(screen.getByRole('alert').textContent).toContain('Offline');
  expect(screen.queryByText('Saved')).toBeNull();
  fireEvent.click(button('Retry save'));
  expect(retry).toHaveBeenCalledTimes(1);
});

it('skips the reveal for saved forecasts and reduced motion, and only animates a fresh result', () => {
  const animate = vi.fn();
  const original = Object.getOwnPropertyDescriptor(Element.prototype, 'animate');
  let motion = false;
  vi.stubGlobal('matchMedia', query => ({ matches: motion && query.includes('no-preference') }));
  Object.defineProperty(Element.prototype, 'animate', { configurable: true, value: animate });
  try {
    const { rerender } = render(<Card matchup={matchup} prediction={pick} />);
    rerender(<Card matchup={matchup} loading />);
    rerender(<Card matchup={matchup} prediction={pick} />);
    expect(animate).not.toHaveBeenCalled();
    motion = true;
    rerender(<Card matchup={matchup} prediction={{ ...pick }} />);
    expect(animate).not.toHaveBeenCalled();
    rerender(<Card matchup={matchup} loading />);
    rerender(<Card matchup={matchup} prediction={pick} />);
    expect(animate).toHaveBeenCalled();
    expect(screen.getByRole('status').textContent).toBe('');
  } finally {
    if (original) Object.defineProperty(Element.prototype, 'animate', original);
    else delete Element.prototype.animate;
  }
});
