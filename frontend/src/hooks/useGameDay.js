import { useEffect, useState } from 'react';
import { getGameDay } from '../api/client.js';
import { buildMatchupKey } from '../utils/gameUtils.js';

const minute = 60_000;
export const isLive = game => !game?.stale && ['live', 'halftime'].includes(game?.state);
const active = game => ['live', 'halftime', 'delayed', 'suspended'].includes(game?.state);

export function refreshAfter(feed, rows, now) {
  if (feed === 'weather') return 30 * minute;
  if (rows.length && rows.every(row => row.state === 'final' && Number.isInteger(row.home_score))) return 0;
  if (rows.some(active)) return 20_000;
  const starts = rows.filter(row => row.state === 'scheduled')
    .map(row => Date.parse(row.kickoff) - now).filter(Number.isFinite);
  // Wake up at kickoff, even if the preceding response arrived several minutes early.
  return Math.max(20_000, Math.min(5 * minute, ...starts));
}

const empty = { games: {}, loading: true, failed: false };

function markStale(data) {
  return Object.fromEntries(Object.entries(data).map(([key, row]) => [
    key, row.state === 'final' ? row : { ...row, stale: true },
  ]));
}

// One request per week and feed. A slow weather response never holds up the game clock.
function useFeed(feed, season, week) {
  const id = season && week ? `${season}-${week}` : null;
  const [view, setView] = useState(empty);
  useEffect(() => {
    if (!id) return;
    let timer;
    let controller;
    let previous = {};
    let disposed = false;
    const stale = () => {
      previous = markStale(previous);
      setView({ id, games: previous, loading: false, failed: true });
    };

    async function refresh() {
      clearTimeout(timer);
      controller?.abort();
      if (disposed || document.hidden) return;
      if (navigator.onLine === false) return stale();
      const request = new AbortController();
      controller = request;
      let delay = feed === 'weather' ? 120_000 : 30_000;
      try {
        const response = await getGameDay(feed, season, week, request.signal);
        if (disposed || request.signal.aborted) return;
        if (response?.season !== season || response?.week !== week || !Array.isArray(response.games)) {
          throw Error('Unexpected week');
        }
        const rows = response.games.filter(row => row?.season === season && row?.week === week
          && row.away_team && row.home_team);
        if (!rows.length) throw Error('No game updates');
        const next = markStale(previous);
        for (const row of rows) {
          const key = buildMatchupKey(row);
          const old = previous[key];
          // Protect confirmed finals and the last known score during partial provider updates.
          if (old?.state === 'final' && row.state !== 'final') continue;
          if (active(old) && (row.state === 'scheduled'
            || ((active(row) || row.state === 'final') && old.home_score != null && row.home_score == null))) continue;
          next[key] = { ...row, updatedAt: response.updated_at, stale: !!response.stale && row.state !== 'final' };
        }
        previous = next;
        setView({ id, games: previous, loading: false, failed: !!response.stale });
        if (!response.stale) delay = refreshAfter(feed, Object.values(next), Date.now());
      } catch {
        if (disposed || request.signal.aborted) return;
        stale();
      }
      if (!disposed && delay && !document.hidden) timer = window.setTimeout(refresh, delay);
    }

    const resume = () => {
      if (!document.hidden && Object.values(previous).some(active)) stale();
      void refresh();
    };
    void refresh();
    document.addEventListener('visibilitychange', resume);
    window.addEventListener('online', resume);
    window.addEventListener('offline', resume);
    return () => {
      disposed = true;
      clearTimeout(timer);
      controller?.abort();
      document.removeEventListener('visibilitychange', resume);
      window.removeEventListener('online', resume);
      window.removeEventListener('offline', resume);
    };
  }, [feed, id, season, week]);
  return id && view.id === id ? view : empty;
}

export function useGameDay(season, week) {
  const scores = useFeed('scoreboard', season, week);
  const conditions = useFeed('weather', season, week);
  return { scores, conditions };
}
