import { act, cleanup, renderHook, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useAccounts } from './useAccounts';
import { buildHistorySummaryFromEntries } from '../api/client';


const neon = {
  verify: vi.fn(async email => email.split('@')[0]),
  loadAccount: vi.fn(async id => ({ id, generation: id + '-1', history: [], name: 'NFL Fan' })),
  save: vi.fn(async (_, row, kind) => ({ ...row, kind })),
  change: vi.fn(), logout: vi.fn(), send: vi.fn(),
};
const mockService = async () => neon;
const useTestSession = () => useAccounts(mockService);
const game = { season: 2026, week: 16, home_team: 'KC', away_team: 'BUF', home_score: 24, away_score: 13 };
const enter = (session, id) => act(async () => {
  await session.current.cloudAccess.enter(id + '@example.test', '123456');
});
afterEach(() => { cleanup(); sessionStorage.clear(); localStorage.clear(); vi.clearAllMocks(); });

it('restores only the verified account and drops stale saves on switch', async () => {
  const { result, unmount } = renderHook(useTestSession);
  await enter(result, 'one');
  const staleSave = result.current.saveForecast;
  await act(async () => { await Promise.all([staleSave(game, 'pregame'), staleSave(game, 'pregame')]); });
  expect(result.current.user.history).toHaveLength(1);
  expect(localStorage.length).toBe(0);
  unmount();
  const { result: session } = renderHook(useTestSession);
  await waitFor(() => expect(session.current.user?.id).toBe('one'));
  act(() => session.current.signOut());
  expect(sessionStorage.getItem('nfl.cloud.owner')).toBeNull();
  await enter(session, 'two');
  await act(async () => { await staleSave(game, 'pregame'); });
  expect(session.current.user.history).toEqual([]);
  expect(neon.save).toHaveBeenLastCalledWith({ id: 'one', generation: 'one-1' }, game, 'pregame');
});

it('clears only after confirmation from the database and ignores saves from the old generation', async () => {
  const { result } = renderHook(useTestSession);
  await enter(result, 'one');
  const save = result.current.saveForecast;
  await act(async () => { await save(game, 'pregame'); });
  neon.change.mockRejectedValueOnce(new Error('offline'));
  await act(async () => { expect((await result.current.clearHistory()).ok).toBe(false); });
  expect(result.current.user.history).toHaveLength(1);
  await act(async () => { await result.current.clearHistory(); });
  await act(async () => { await save(game, 'pregame'); });
  expect(result.current.user.history).toEqual([]);
});

it('does not grade replays or ties as wins', () => {
  const row = { ...game, final_home_score: 24, final_away_score: 13 };
  expect(buildHistorySummaryFromEntries([{ ...row, kind: 'replay' }, { ...row, final_home_score: 13 },
    { ...row, kind: 'pregame', final_home_score: 10 }]).win_rate).toBe(0);
});

it('syncs a personal score separately, survives a failed edit and ignores late updates after clearing', async () => {
  const pair = { pick_home: 0, pick_away: 17 };
  neon.savePick = vi.fn().mockResolvedValueOnce(pair).mockRejectedValueOnce(Error('offline'));
  const { result } = renderHook(useTestSession);
  await enter(result, 'one');
  let row;
  await act(async () => { row = (await result.current.saveForecast(game, 'pregame')).saved; });
  await act(async () => { expect((await result.current.savePick(row, pair)).ok).toBe(true); });
  expect(neon.savePick).toHaveBeenCalledWith({ id: 'one', generation: 'one-1' }, row, pair);
  expect(result.current.user.history[0]).toEqual({ ...row, ...pair });
  await act(async () => {
    expect((await result.current.savePick(row, { ...pair, pick_home: 21 })).ok).toBe(false);
  });
  expect(result.current.user.history[0].pick_home).toBe(0);
  const late = result.current.savePick;
  await act(async () => { await result.current.clearHistory(); });
  neon.savePick.mockResolvedValueOnce(pair);
  await act(async () => { await late(row, pair); });
  expect(result.current.user.history).toEqual([]);
  expect(localStorage.length).toBe(0);
});

it('opens the app only after successful registration and invalidates canceled requests', async () => {
  const { result } = renderHook(useTestSession);
  const fields = { name: 'Red Zone', realName: 'Test Person', team: 'LV' };
  neon.loadAccount.mockResolvedValueOnce(null);
  await enter(result, 'one');
  expect(sessionStorage.getItem('nfl.cloud.owner')).toBeNull();
  const stale = result.current.cloudAccess;
  await act(async () => { await stale.cancelSignup(); });
  await expect(stale.register(fields)).rejects.toThrow();
  expect(neon.logout).toHaveBeenCalledOnce();
  neon.loadAccount.mockResolvedValueOnce(null);
  await enter(result, 'two');
  neon.loadAccount.mockResolvedValueOnce({ id: 'two', name: 'Red Zone', team: 'LV', history: [], generation: '2' });
  await act(async () => { await result.current.cloudAccess.register(fields); });
  expect(neon.loadAccount).toHaveBeenLastCalledWith('two', fields);
  expect(sessionStorage.getItem('nfl.cloud.owner')).toBe('two');
  expect(localStorage.length).toBe(0);
  expect(JSON.stringify(sessionStorage)).not.toContain(fields.realName);
  expect(result.current.user.team).toBe('LV');
});
