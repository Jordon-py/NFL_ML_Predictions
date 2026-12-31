import { act, cleanup, render } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import VisitorPresence from './VisitorPresence';
import { pingVisitor } from '../api/neonAccounts';

vi.mock('../api/neonAccounts', () => ({ pingVisitor: vi.fn() }));
const view = (path, cloud) => render(<MemoryRouter initialEntries={[path]}><VisitorPresence cloud={cloud} /></MemoryRouter>);
const advance = ms => act(async () => { await vi.advanceTimersByTimeAsync(ms); await vi.advanceTimersByTimeAsync(1); });

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

it('reuses a short-lived browser ID across sign-in without transmitting URLs', async () => {
  view('/?private=yes', false);
  await advance(500);
  const [[id, signed]] = pingVisitor.mock.calls;
  expect(signed).toBe(false);
  expect(id).toMatch(/^[a-f0-9-]{36}$/);
  cleanup();
  view('/app', true);
  await advance(500);
  expect(pingVisitor.mock.calls[1]).toEqual([id, true]);
  cleanup();
  await advance(121000);
  view('/history', true);
  await advance(500);
  expect(pingVisitor.mock.calls[2][0]).not.toBe(id);
});

it('skips hidden screens, direct admin visits and admin sign-in redirects', async () => {
  view('/admin', true);
  await advance(46000);
  cleanup();
  view({ pathname: '/', state: { from: '/admin' } }, false);
  await advance(500);
  cleanup();
  vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
  view('/history', true);
  await advance(46000);
  expect(pingVisitor).not.toHaveBeenCalled();
});
