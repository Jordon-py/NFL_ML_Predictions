import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import FanTheme, { AppearanceSettings, ModeSwitch } from './FanTheme';
import { fanPalette, teams } from '../utils/teams';

const root = document.documentElement;
const session = { cloud: true, isAuthenticated: true, userId: 'neon:one', user: { team: 'MIA' } };
const renderTheme = (fields = {}) => <FanTheme session={{ ...session, ...fields }}>
  <ModeSwitch /><AppearanceSettings />
</FanTheme>;
const choose = name => fireEvent.click(screen.getByRole('radio', { name }));
let media, meta;

beforeEach(() => {
  media = Object.assign(new EventTarget(), { matches: false });
  vi.stubGlobal('matchMedia', () => media);
  meta = document.createElement('meta');
  meta.name = 'theme-color';
  meta.content = '#080f17';
  document.head.appendChild(meta);
});

afterEach(() => {
  cleanup();
  meta.remove();
  localStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it('preserves the default for guests, browser profiles, missing and retired teams', () => {
  const { rerender } = render(renderTheme({ cloud: false }));
  for (const state of [{ cloud: false }, { isAuthenticated: false }, { user: null },
    { user: { team: 'OAK' } }, { user: { team: 'constructor' } }]) {
    rerender(renderTheme(state));
    expect(root.dataset.fanMode).toBeUndefined();
    expect(screen.queryByRole('button')).toBeNull();
    expect(root.style.getPropertyValue('--fan-base')).toBe('');
    expect(meta.content).toBe('#080f17');
  }
});

it('tracks device changes until explicitly switched and keeps the setting per account', () => {
  const { rerender, unmount } = render(renderTheme());
  expect(root.dataset.fanMode).toBe('dark');
  const systemLight = enabled => act(() => {
    media.matches = enabled;
    media.dispatchEvent(new Event('change'));
  });
  systemLight(true);
  expect(root.dataset.fanMode).toBe('light');
  fireEvent.click(screen.getByRole('button', { name: 'Switch to dark mode' }));
  systemLight(false);
  systemLight(true);
  expect(root.dataset.fanMode).toBe('dark');
  expect(screen.getByRole('radio', { name: 'Dark' }).checked).toBe(true);
  rerender(renderTheme({ userId: 'neon:two' }));
  expect(root.dataset.fanMode).toBe('light');
  rerender(renderTheme());
  expect(root.dataset.fanMode).toBe('dark');
  choose('System');
  expect(root.dataset.fanMode).toBe('light');
  expect(localStorage.length).toBe(0);
  unmount();
  expect(root.dataset.fanMode).toBeUndefined();
  expect(meta.content).toBe('#080f17');
  expect(root.style.getPropertyValue('--fan-glow')).toBe('');
});

it('applies both team colors without remounting the page and clears them on opting out', () => {
  const { rerender } = render(renderTheme());
  choose('Light');
  const control = screen.getByRole('button');
  for (const team of teams) {
    rerender(renderTheme({ user: { team } }));
    const { base, trim } = fanPalette(team);
    expect(root.style.getPropertyValue('--fan-base')).toBe(base);
    expect(root.style.getPropertyValue('--fan-trim')).toBe(trim);
    expect(base).not.toEqual(trim);
    expect(root.dataset.fanMode).toBe('light');
  }
  expect(screen.getByRole('button')).toBe(control);
  rerender(renderTheme({ user: { team: null } }));
  expect(root.dataset.fanMode).toBeUndefined();
  expect(root.style.getPropertyValue('--fan-trim')).toBe('');
  expect(meta.content).toBe('#080f17');
});

it('rejects an unknown stored option and honors a session-only switch when storage is blocked', () => {
  localStorage.setItem('nfl.appearance.neon:one', 'unsupported');
  render(renderTheme());
  expect(screen.getByRole('radio', { name: 'System' }).checked).toBe(true);
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw Error('denied'); });
  choose('Light');
  expect(root.dataset.fanMode).toBe('light');
  expect(screen.getByRole('status').textContent).toMatch(/Storage is unavailable/);
});

// Test contrast with a deliberately tinted background, in addition to plain glass.
function rgb(hex) {
  return hex.slice(1).match(/../g).map(pair => parseInt(pair, 16));
}
function luminance(channels) {
  return channels.reduce((sum, channel, i) => {
    const x = channel / 255;
    return sum + [0.2126, 0.7152, 0.0722][i] * (x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4);
  }, 0);
}
function contrast(a, b) {
  const [low, high] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + .05) / (low + .05);
}

it('keeps each team accent legible on both finishes and on primary buttons', () => {
  for (const team of teams) {
    const { light, dark, badge } = fanPalette(team);
    const tinted = background => rgb(background).map((x, i) => x * .82 + rgb(badge)[i] * .18);
    expect(contrast(rgb(light), tinted('#e0e4e8')), team).toBeGreaterThanOrEqual(4.5);
    expect(contrast(rgb(dark), tinted('#2a2b30')), team).toBeGreaterThanOrEqual(4.5);
    expect(contrast(rgb(light), rgb('#ffffff')), team).toBeGreaterThanOrEqual(4.5);
    expect(contrast(rgb(dark), rgb('#090b10')), team).toBeGreaterThanOrEqual(4.5);
  }
});
