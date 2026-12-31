import { buildMatchupKey } from './gameUtils';

const finalStates = new Set(['final', 'completed', 'final/ot', 'closed', 'post', 'status_final']);
const point = n => Number.isInteger(n) && n >= 0 && n <= 999;

// One request per season, plus weekly schedule lookups only for legacy saves.
export async function resolveScores(games, results, schedule) {
  const keys = Object.keys(games);
  const seasons = new Set(keys.map(key => Number(key.split('-')[0])));
  const weeks = new Set(keys.filter(key => games[key]).map(key => key.split('-').slice(0, 2).join('-')));
  const scores = {};
  const ambiguous = new Set();
  let partial = false;
  async function rows(load) {
    try {
      const value = await load();
      if (Array.isArray(value)) return value;
    } catch { /* Still report profiles when a feed is down. */ }
    partial = true;
    return [];
  }
  const kickoffs = new Map();
  await Promise.all([
    ...Array.from(seasons, async season => {
      for (const row of await rows(() => results(season))) {
        if (!row || Number(row.season) !== season || !finalStates.has(String(row.status).toLowerCase())
          || !point(row.home_score) || !point(row.away_score)) continue;
        const key = buildMatchupKey(row);
        if (!Object.hasOwn(games, key)) continue;
        const prior = scores[key];
        if (prior && (prior.home !== row.home_score || prior.away !== row.away_score)) ambiguous.add(key);
        scores[key] = { home: row.home_score, away: row.away_score };
      }
    }),
    ...Array.from(weeks, async week => {
      for (const row of await rows(() => schedule(...week.split('-').map(Number)))) {
        if (row?.kickoff && /(?:Z|[+-]\d\d:\d\d)$/.test(row.kickoff) && Number.isFinite(Date.parse(row.kickoff))) {
          kickoffs.set(buildMatchupKey(row), row.kickoff);
        }
      }
    }),
  ]);
  for (const key of ambiguous) delete scores[key];
  for (const [key, kickoff] of kickoffs) if (scores[key]) scores[key].kickoff = kickoff;
  return { scores, partial: partial || ambiguous.size > 0 };
}
