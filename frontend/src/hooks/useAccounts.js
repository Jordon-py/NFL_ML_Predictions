import { useCallback, useEffect, useRef, useState } from 'react';
import { sameForecast } from '../utils/personalScores';
import { useAuthSession } from './useAuthSession';
import { displayError, respectful } from '../utils/identity';
import { isTeam } from '../utils/teams';
import { cleanName, COLORS, withResults } from '../utils/localProfiles';
import { buildMatchupKey } from '../utils/gameUtils';

const loadNeon = () => import('../api/neonAccounts');
const key = 'nfl.cloud.owner';
function owner() {
  try { return sessionStorage.getItem(key); } catch { return null; }
}

export function useAccounts(api = loadNeon) {
  const device = useAuthSession();
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(() => !!owner());
  const [warning, warn] = useState('');
  const revision = useRef(0);
  const channel = useRef(null);
  const pendingOwner = useRef(null);
  const id = user?.id;
  const generation = user?.generation;
  const same = useCallback(p => !!p && p.id === id && p.generation === generation, [id, generation]);

  const leave = useCallback(() => {
    revision.current++;
    pendingOwner.current = null;
    try { sessionStorage.removeItem(key); } catch { /* UI still signs out. */ }
    setUser(null);
    setLoading(false);
    warn('');
  }, []);

  const refresh = useCallback(async () => {
    const expected = owner();
    if (!expected) return;
    const request = ++revision.current;
    try {
      const next = await (await api()).loadAccount(expected);
      if (request !== revision.current) return;
      if (!next) { leave(); return; }
      setUser(next);
      warn('');
    } catch {
      if (request !== revision.current) return;
      leave();
      warn('Could not restore your account. Check your connection and sign in again.');
    } finally {
      if (request === revision.current) setLoading(false);
    }
  }, [leave, api]);

  useEffect(() => {
    refresh();
    if (typeof BroadcastChannel !== 'undefined') {
      channel.current = new BroadcastChannel(key);
      channel.current.onmessage = () => { if (owner() || pendingOwner.current) leave(); };
    }
    return () => { revision.current++; channel.current?.close(); };
  }, [refresh, leave]);

  async function openVerified(registration) {
    const verified = pendingOwner.current;
    if (!verified) throw Error('Sign in again');
    const profile = await (await api()).loadAccount(verified, registration);
    if (pendingOwner.current !== verified) throw Error('Session changed');
    if (!profile) return { needsProfile: true };
    sessionStorage.setItem(key, verified);
    pendingOwner.current = null;
    device.signOut();
    setUser(profile);
    warn('');
    return profile;
  }

  async function enter(email, code, passwordLogin = false) {
    const service = await api();
    pendingOwner.current = passwordLogin ? await service.verifyPassword(email, code) : await service.verify(email, code);
    channel.current?.postMessage('session changed');
    return openVerified();
  }

  async function cancelSignup() {
    if (!pendingOwner.current) return;
    await (await api()).logout();
    pendingOwner.current = null;
  }

  const update = useCallback(async (patch, changes) => {
    try {
      await (await api()).change({ id, generation }, patch);
      revision.current++;
      setUser(p => same(p) ? { ...p, ...changes } : p);
      warn('');
      return { ok: true };
    } catch (error) {
      if (error?.code === '23514' && patch.name) return { ok: false, message: respectful };
      return { ok: false, message: 'Changes could not sync. Reload before trying again.' };
    }
  }, [id, generation, same, api]);

  const saveWeek = useCallback(async (season, week) => {
    if (season === user?.slate?.season && week === user?.slate?.week) return;
    const result = await update({ season, week }, { slate: { season, week } });
    if (!result.ok) warn(result.message);
  }, [update, user?.slate?.season, user?.slate?.week]);

  async function saveForecast(forecast, kind) {
    try {
      const saved = await (await api()).save({ id, generation }, forecast, kind);
      revision.current++;
      setUser(p => same(p) ? { ...p, history: [saved, ...p.history.filter(row =>
        row.kind !== kind || buildMatchupKey(row) !== buildMatchupKey(saved))] } : p);
      return { ok: true, saved };
    } catch {
      return { ok: false, message: 'Save failed. Retry or reload your account.' };
    }
  }

  async function savePick(game, scores) {
    try {
      const pair = await (await api()).savePick({ id, generation }, game, scores);
      revision.current++;
      setUser(p => same(p) ? { ...p, history: p.history.map(row =>
        sameForecast(row, game) ? { ...row, ...pair } : row) } : p);
      return { ok: true };
    } catch {
      return { ok: false, message: 'Couldn’t sync this pick. Check your connection and retry before kickoff.' };
    }
  }

  const applyResults = useCallback(scores => {
    setUser(p => same(p) ? withResults(p, scores) : p);
    return { ok: true };
  }, [same]);

  if (!user) return { ...device, loading, warning: warning || device.warning,
    cloudAccess: device.user ? null : { requestCode: async email => (await api()).send(email), enter,
      passwordLogin: (email, password) => enter(email, password, true),
      sendResetCode: async email => (await api()).sendResetCode(email),
      resetPassword: async (email, otp, password) => (await api()).resetPassword(email, otp, password),
      register: openVerified, cancelSignup } };

  return { cloud: true, user, userId: 'neon:' + id, isAuthenticated: true, warning, refresh,
    saveWeek, saveForecast, savePick, applyResults,
    signOut() {
      leave();
      channel.current?.postMessage('signed out');
      api().then(service => service.logout()).catch(() => warn('Signed out here. Server sign-out failed. Close this browser on shared devices.'));
    },
    editProfile({ name, color, team = user.team ?? null }) {
      name = cleanName(name);
      const error = displayError(name);
      if (error) return { ok: false, message: error };
      if (team !== null && !isTeam(team)) return { ok: false, message: 'Choose an NFL team.' };
      if (!Object.hasOwn(COLORS, color)) {
        return { ok: false, message: 'Choose a display name and profile color.' };
      }
      return update({ name, color, favorite_team: team }, { name, color, team });
    },
    clearHistory() {
      const generation = crypto.randomUUID();
      return update({ generation }, { generation, history: [] });
    },
  };
}
