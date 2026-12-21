import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { useAuthSession } from './useAuthSession';
import { useGameStars } from './useGameStars';

afterEach(() => {
  cleanup();
  localStorage.clear();
  sessionStorage.clear();
});

it('handles external changes, ignores invalid keys and re-reads storage before a write', () => {
  const first = '2026-16-PHI-HOU';
  const second = '2026-16-CHI-GB';
  const { result } = renderHook(() => useGameStars('neon:one'));
  act(() => { result.current.toggle(first); });
  const key = localStorage.key(0);
  localStorage.setItem(key, JSON.stringify([second, 'invalid', null]));
  act(() => { window.dispatchEvent(new StorageEvent('storage', { key })); });
  expect([...result.current.games]).toEqual([second]);
  localStorage.setItem(key, JSON.stringify([first, second]));
  act(() => { result.current.toggle(second); });
  expect([...result.current.games]).toEqual([first]);
  localStorage.clear();
  act(() => { window.dispatchEvent(new StorageEvent('storage')); });
  expect(result.current.games.size).toBe(0);
});

it('deletes only the removed local profile’s stars', () => {
  const session = renderHook(useAuthSession).result;
  act(() => { session.current.addProfile({ name: 'Jordan', color: 'Mint' }); });
  const owner = session.current.userId;
  expect(owner).toBeTruthy();
  const list = renderHook(() => useGameStars(owner));
  const another = renderHook(() => useGameStars('neon:other'));
  act(() => {
    list.result.current.toggle('2026-16-PHI-HOU');
    another.result.current.toggle('2026-16-CHI-GB');
  });
  expect(list.result.current.games.size).toBe(1);
  act(() => { expect(session.current.removeProfile().ok).toBe(true); });
  expect(renderHook(() => useGameStars(owner)).result.current.games.size).toBe(0);
  expect(renderHook(() => useGameStars('neon:other')).result.current.games.size).toBe(1);
});
