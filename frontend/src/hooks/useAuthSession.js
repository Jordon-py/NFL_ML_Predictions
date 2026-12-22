import { useCallback, useEffect, useState } from 'react';
import { forgetGameStars } from './useGameStars';
import { canPick, hasPick, sameForecast } from '../utils/personalScores';
import { buildMatchupKey } from '../utils/gameUtils';
import { PREDICTION_HISTORY_KEY } from '../utils/predictionContextUtils';
import {
  ACTIVE_PROFILE, OLD_SESSION, PROFILE_PREFIX, createProfile, readDirectory, readProfile,
  savedForecast, limitHistory, validateProfile, withResults, writeProfile,
} from '../utils/localProfiles';

function failure(error) {
  if (error?.name === 'QuotaExceededError') return 'Browser storage is full. Free up space and try again.';
  if (error?.name === 'Error') return error.message;
  return 'Could not access saved profiles. Check that this browser allows site data.';
}

function initialId() {
  try { return sessionStorage.getItem(ACTIVE_PROFILE); } catch { return null; }
}

export function useAuthSession() {
  const [directory, setDirectory] = useState(readDirectory);
  const [active, setActive] = useState(initialId);
  const [notice, setNotice] = useState('');
  const user = directory.profiles.find((p) => p.id === active) || null;

  const refresh = useCallback(() => {
    const next = readDirectory();
    setDirectory(next);
    setActive((id) => next.profiles.some((p) => p.id === id) ? id : null);
  }, []);

  const openProfile = useCallback((id) => {
    try {
      const profile = readProfile(id);
      if (!profile) throw new Error('This profile is no longer available.');
      writeProfile({ ...profile, lastUsed: Date.now() });
      sessionStorage.setItem(ACTIVE_PROFILE, id);
      setActive(id);
      setNotice('');
      refresh();
      return { ok: true, profile };
    } catch (error) {
      refresh();
      return { ok: false, message: failure(error) };
    }
  }, [refresh]);

  useEffect(() => {
    function sync(event) {
      if (!event.key || event.key.startsWith(PROFILE_PREFIX)) refresh();
    }
    window.addEventListener('storage', sync);
    // Migrate an already open v1 session once. Keep its old history intact for rollback.
    try {
      const raw = localStorage.getItem(OLD_SESSION);
      if (raw && !initialId()) {
        const old = JSON.parse(raw);
        if (typeof old?.email === 'string' && old.email.includes('@') && old.name) {
          const email = old.email.trim().toLowerCase();
          const saved = JSON.parse(localStorage.getItem(PREDICTION_HISTORY_KEY + ':' + email) || '[]');
          const profile = createProfile({ name: String(old.name).slice(0, 28), color: 'Sky' },
            Array.isArray(saved) && saved.length ? email : '');
          if (openProfile(profile.id).ok) localStorage.removeItem(OLD_SESSION);
        }
      }
    } catch {
      setNotice('Your earlier data was left in place. Choose a profile or create a new one.');
    }
    return () => window.removeEventListener('storage', sync);
  }, [openProfile, refresh]);

  function signOut() {
    try { sessionStorage.removeItem(ACTIVE_PROFILE); } catch { /* Always leave the current profile. */ }
    setActive(null);
    setNotice('');
  }

  function addProfile(fields, email) {
    try {
      const profile = createProfile(fields, email);
      const result = openProfile(profile.id);
      if (!result.ok) {
        localStorage.removeItem(PROFILE_PREFIX + profile.id);
        refresh();
      }
      return result;
    } catch (error) { return { ok: false, message: failure(error) }; }
  }

  // Read the latest record for each change. Late requests can never write to a different profile.
  const update = useCallback((change) => {
    try {
      if (!active || initialId() !== active) throw new Error('The active profile changed.');
      const current = readProfile(active);
      if (!current) throw new Error('This profile is no longer available.');
      const next = change(current);
      if (next !== current) {
        writeProfile(next);
        refresh();
      }
      return { ok: true, profile: next };
    } catch (error) { return { ok: false, message: failure(error) }; }
  }, [active, refresh]);

  const saveWeek = useCallback((season, week) => {
    const result = update((p) => p.slate?.season === season && p.slate?.week === week
      ? p : { ...p, slate: { season, week } });
    if (!result.ok) setNotice(result.message);
  }, [update]);

  const saveForecast = useCallback((entry) => {
    const row = savedForecast(entry);
    if (!row) return { ok: false, message: 'The forecast could not be saved.' };
    let saved;
    const result = update(p => {
      // Match the account's first forecast per game. Resetting a card keeps its pick.
      saved = p.history.find(item => (item.kind === row.kind || (!item.kind && row.kind === 'pregame'))
        && buildMatchupKey(item) === buildMatchupKey(row));
      if (saved) return p;
      saved = { ...row, ts: new Date().toISOString() };
      return { ...p, history: limitHistory([saved, ...p.history]) };
    });
    return result.ok ? { ...result, saved } : result;
  }, [update]);

  const savePick = useCallback((game, scores) => update(profile => {
    const item = profile.history.find(row => sameForecast(row, game));
    if (!item || !hasPick(scores) || !canPick({ ...item, kickoff: item.kickoff ?? game.kickoff })) {
      throw Error('Pick unavailable. Check kickoff and refresh History.');
    }
    const history = profile.history.map(row => row === item
      ? { ...row, pick_away: scores.pick_away, pick_home: scores.pick_home } : row);
    return { ...profile, history };
  }), [update]);
  const applyResults = useCallback((rows) => update((p) => withResults(p, rows)), [update]);

  function removeProfile() {
    if (!user) return { ok: false, message: 'Choose a profile to remove.' };
    try {
      forgetGameStars(user.id);
      localStorage.removeItem(PROFILE_PREFIX + user.id);
      signOut();
      refresh();
      return { ok: true };
    } catch (error) { return { ok: false, message: failure(error) }; }
  }

  return {
    ...directory, user, userId: user?.id ?? null, isAuthenticated: !!user, local: true,
    warning: notice || directory.warning, signOut, addProfile, openProfile, removeProfile,
    saveWeek, saveForecast, savePick, applyResults,
    editProfile: (fields) => update((p) => ({ ...p, ...validateProfile(fields, p.id) })),
    clearHistory: () => update((p) => ({ ...p, history: [] })),
  };
}
