import { useEffect, useState } from 'react';

// Store only canonical matchup keys. This preference never touches saved forecasts.
const storageKey = (owner) => 'nfl.predict.stars.v1:' + owner;
const isMatchup = (key) => typeof key === 'string' && /^\d{4}-\d{1,2}-[A-Z0-9]{2,4}-[A-Z0-9]{2,4}$/.test(key);
const storageIssue = 'Could not update starred games. Check that this browser allows site storage.';

function read(key) {
  if (!key) return new Set();
  const raw = localStorage.getItem(key);
  if (!raw) return new Set();
  const parsed = JSON.parse(raw);
  if (!Array.isArray(parsed)) throw Error('Invalid watchlist');
  return new Set(parsed.filter(isMatchup));
}

function load(key) {
  try {
    return { key, games: read(key), error: '' };
  } catch {
    return { key, games: new Set(), error: 'Starred games could not be read in this browser.' };
  }
}

export function forgetGameStars(owner) {
  localStorage.removeItem(storageKey(owner));
}

export function useGameStars(owner) {
  const key = owner ? storageKey(owner) : null;
  const [snapshot, setSnapshot] = useState(() => load(key));
  const { games, error } = snapshot.key === key ? snapshot : load(key);

  useEffect(() => {
    if (!key) return;
    const sync = (event) => {
      if (event.key === key || event.key === null) setSnapshot(load(key));
    };
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, [key]);

  function toggle(id) {
    if (!key || !isMatchup(id)) return false;
    try {
      // Apply the intent seen on screen to the latest copy, including other tabs' changes.
      const next = read(key);
      if (games.has(id)) next.delete(id);
      else next.add(id);
      if (next.size) localStorage.setItem(key, JSON.stringify([...next]));
      else localStorage.removeItem(key);
      setSnapshot({ key, games: next, error: '' });
      return true;
    } catch {
      setSnapshot({ key, games, error: storageIssue });
      return false;
    }
  }

  return { games, error, toggle, canStar: (id) => !!key && isMatchup(id) };
}
