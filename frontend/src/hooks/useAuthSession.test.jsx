import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useAuthSession } from './useAuthSession';
import { ACTIVE_PROFILE, OLD_SESSION, PROFILE_PREFIX, readProfile, profileDestination } from '../utils/localProfiles';

const game = { season: 2026, week: 16, home_team: 'KC', away_team: 'BUF', home_score: 24, away_score: 13 };
const name = (value) => ({ name: value, color: 'Sky' });
const run = (fn) => { let result; act(() => { result = fn(); }); return result; };

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  localStorage.clear();
  sessionStorage.clear();
});

it('keeps two profiles isolated through switching, a late forecast, editing, reload and sign out', () => {
  const { result: session, unmount } = renderHook(useAuthSession);
  const a = run(() => session.current.addProfile(name(' Fan   One '))).profile;
  expect(a.name).toBe('Fan One');
  expect(run(() => session.current.addProfile(name('fan one'))).ok).toBe(false);
  run(() => session.current.saveWeek(2026, 16));
  run(() => session.current.saveForecast({ ...game, api_payload: 'do not store' }));
  const saveLate = session.current.saveForecast;
  expect(localStorage.getItem(PROFILE_PREFIX + a.id)).not.toContain('do not store');
  const b = run(() => session.current.addProfile(name('Two'))).profile;
  expect(a.id).not.toBe(b.id);
  expect(run(() => saveLate(game)).ok).toBe(false);
  expect(session.current.user.history).toEqual([]);
  run(() => session.current.saveForecast({ ...game, home_score: 30 }));
  run(() => session.current.editProfile({ name: 'Blue', color: 'Mint' }));
  expect(session.current.user.id).toBe(b.id);
  expect(readProfile(b.id).history[0].home_score).toBe(30);
  expect(readProfile(a.id).history).toHaveLength(1);
  run(() => session.current.openProfile(a.id));
  expect(profileDestination(session.current.user)).toBe('/app?season=2026&week=16');
  expect(session.current.user.history[0].home_score).toBe(24);
  unmount();
  const next = renderHook(useAuthSession).result;
  expect(next.current.user.id).toBe(a.id);
  run(() => next.current.signOut());
  expect(sessionStorage.getItem(ACTIVE_PROFILE)).toBeNull();
  expect(next.current.user).toBeNull();
  expect(next.current.profiles).toHaveLength(2);
});

it('only updates matching public scores and clears or removes the selected profile', () => {
  const { result: session } = renderHook(useAuthSession);
  const a = run(() => session.current.addProfile(name('One'))).profile;
  run(() => session.current.saveForecast(game));
  const b = run(() => session.current.addProfile(name('Two'))).profile;
  run(() => session.current.saveForecast(game));
  run(() => session.current.applyResults([{ ...game, week: 15, home_score: 10 }]));
  expect(session.current.user.history[0].final_home_score).toBeUndefined();
  run(() => session.current.applyResults([{ ...game, home_score: 0, away_score: 10 }]));
  expect(session.current.user.history[0].final_home_score).toBe(0);
  expect(readProfile(a.id).history[0].final_home_score).toBeUndefined();
  run(() => session.current.clearHistory());
  expect(readProfile(b.id).history).toEqual([]);
  run(() => session.current.removeProfile());
  expect(readProfile(b.id)).toBeNull();
  expect(readProfile(a.id).history).toHaveLength(1);
  expect(session.current.isAuthenticated).toBe(false);
});

it('migrates a v1 session from the matching local history only and preserves the original copy', () => {
  localStorage.setItem(OLD_SESSION, JSON.stringify({ email: 'fan@example.invalid', name: 'Fan' }));
  localStorage.setItem('prediction_history:fan@example.invalid', JSON.stringify([game]));
  localStorage.setItem('prediction_history', JSON.stringify([{ ...game, week: 14 }]));
  const { result } = renderHook(useAuthSession);
  expect(result.current.user.history.map((r) => r.week)).toEqual([16]);
  expect(JSON.stringify(result.current.user)).not.toContain('@');
  expect(localStorage.getItem(OLD_SESSION)).toBeNull();
  expect(localStorage.getItem('prediction_history:fan@example.invalid')).toBeTruthy();
});

it('recovers a signed-out browser copy only after specifying its previous email', () => {
  localStorage.setItem('prediction_history:older@example.invalid', JSON.stringify([game]));
  const { result } = renderHook(useAuthSession);
  expect(result.current.profiles).toHaveLength(0);
  expect(result.current.hasLegacy).toBe(true);
  expect(run(() => result.current.addProfile(name('Fan'), 'missing@example.invalid')).ok).toBe(false);
  const imported = run(() => result.current.addProfile(name('Fan'), 'Older@example.invalid'));
  expect(imported.profile.history[0].week).toBe(16);
});

it('handles damaged records, quota errors and removal from another tab without overwriting data', () => {
  localStorage.setItem(PROFILE_PREFIX + 'bad', '{');
  const { result } = renderHook(useAuthSession);
  expect(result.current.warning).toContain('could not be read');
  const a = run(() => result.current.addProfile(name('One'))).profile;
  vi.spyOn(Storage.prototype, 'setItem').mockImplementationOnce(() => {
    throw new DOMException('limit', 'QuotaExceededError');
  });
  expect(run(() => result.current.saveForecast(game)).message).toMatch(/storage is full/);
  expect(readProfile(a.id).history).toHaveLength(0);
  expect(localStorage.getItem(PROFILE_PREFIX + 'bad')).toBe('{');
  localStorage.removeItem(PROFILE_PREFIX + a.id);
  act(() => window.dispatchEvent(new StorageEvent('storage', { key: PROFILE_PREFIX + a.id })));
  expect(result.current.isAuthenticated).toBe(false);
});

it('stores only the selected club and public profile fields on this browser', () => {
  const { result } = renderHook(useAuthSession);
  const fan = { ...name('Vegas'), team: 'LV', realName: 'Private Person' };
  const { profile } = run(() => result.current.addProfile(fan));
  expect(readProfile(profile.id).team).toBe('LV');
  expect(JSON.stringify(localStorage)).not.toContain(fan.realName);
  expect(run(() => result.current.editProfile({ ...fan, name: 'White Power' })).ok).toBe(false);
  expect(run(() => result.current.editProfile({ ...fan, team: null })).ok).toBe(true);
  expect(readProfile(profile.id).team).toBeNull();
});
