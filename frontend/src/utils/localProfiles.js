import { cleanName, displayError, NAME_LIMIT } from './identity';
import { isTeam } from './teams';
export { cleanName, NAME_LIMIT } from './identity';
import { hasPick } from './personalScores';
import { kickoffTime } from './matchupDisplay';
import { buildMatchupKey } from './gameUtils';
import { MAX_HISTORY_ENTRIES, PREDICTION_HISTORY_KEY } from './predictionContextUtils';
import { MAX_WEEK, slatePath } from './slateLinks';
import { evidence } from '../intelligence/insights.js';

export const PROFILE_PREFIX = 'nfl_predict_profile_v2:';
export const ACTIVE_PROFILE = 'nfl_predict_tab_v2';
export const OLD_SESSION = 'nfl_predict_local_session_v1';
export const COLORS = {
  Sky: '#83d6ff', Mint: '#62edc2', Gold: '#ffce76', Coral: '#ff9186', Lilac: '#c7afff',
};

function checkWeek(value) {
  return Number.isInteger(value?.season) && value.season >= 1990 && value.season <= 2100
    && Number.isInteger(value.week) && value.week >= 1 && value.week <= MAX_WEEK;
}

export function profileDestination(profile, from) {
  if (from) return from;
  return checkWeek(profile?.slate) ? slatePath(profile.slate.season, profile.slate.week) : '/app';
}

// Persist only the fields used to resume a matchup or calculate history.
export function savedForecast(entry) {
  if (!checkWeek(entry) || !['away_team', 'home_team'].every((field) =>
    typeof entry[field] === 'string' && /^[a-z0-9]{2,4}$/i.test(entry[field]))) return null;
  const saved = {
    season: entry.season, week: entry.week, home_team: entry.home_team, away_team: entry.away_team,
    ts: [entry.ts, entry.generated_at, entry.timestamp].find((v) =>
      typeof v === 'string' && Number.isFinite(Date.parse(v))) || null,
  };
  for (const key of ['home_score', 'away_score', 'home_win_probability', 'away_win_probability',
    'point_diff', 'final_home_score', 'final_away_score']) {
    if (Number.isFinite(entry[key])) saved[key] = entry[key];
  }
  if (['pregame', 'replay'].includes(entry.kind)) saved.kind = entry.kind;
  if (entry.explanation_fields || entry.insight || entry.expert_context?.recent_form) {
    saved.insight = evidence(entry);
  }
  const start = kickoffTime(entry.kickoff);
  if (start != null) saved.kickoff = new Date(start).toISOString();
  if (hasPick(entry)) {
    saved.pick_away = entry.pick_away;
    saved.pick_home = entry.pick_home;
  }
  if (typeof entry.expert_reasoning === 'string') saved.expert_reasoning = entry.expert_reasoning.slice(0, 1500);
  if (typeof entry.score_updated_at === 'string') saved.score_updated_at = entry.score_updated_at;
  return saved;
}

// Keep personal scorelines even after the rolling forecast cache fills.
export function limitHistory(rows) {
  return rows.filter((entry, i) => i < MAX_HISTORY_ENTRIES || hasPick(entry));
}

function savedRows(rows) {
  return limitHistory(rows.map(savedForecast).filter(Boolean));
}

export function readProfile(id) {
  const raw = localStorage.getItem(PROFILE_PREFIX + id);
  if (!raw) return null;
  const data = JSON.parse(raw);
  const name = cleanName(data?.name);
  if (!name || name.length > NAME_LIMIT || data.id !== id || !Array.isArray(data.history)
      || !Object.hasOwn(COLORS, data.color)) throw new Error('Unreadable profile');
  return { id, name, color: data.color, team: isTeam(data.team) ? data.team : null, history: savedRows(data.history),
    slate: checkWeek(data.slate) ? data.slate : null,
    lastUsed: Number.isFinite(data.lastUsed) ? data.lastUsed : 0 };
}

export function readDirectory() {
  const profiles = [];
  let warning = '';
  let hasLegacy = false;
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key?.startsWith(PREDICTION_HISTORY_KEY + ':') && key.includes('@')
          && localStorage.getItem(key)?.length > 2) hasLegacy = true;
      if (!key?.startsWith(PROFILE_PREFIX)) continue;
      try {
        const data = readProfile(key.slice(PROFILE_PREFIX.length));
        if (data) profiles.push(data);
      } catch {
        warning = 'One saved profile could not be read. Its data has been left in place.';
      }
    }
  } catch {
    warning = 'Storage is blocked. Allow site data in this browser to save profiles.';
  }
  profiles.sort((a, b) => b.lastUsed - a.lastUsed);
  return { profiles, warning, hasLegacy };
}

export function validateProfile({ name, color, team = null }, id) {
  const value = cleanName(name);
  const error = displayError(value);
  if (error) throw Error(error);
  if (team !== null && !isTeam(team)) throw Error('Choose an NFL team.');
  if (!Object.hasOwn(COLORS, color)) throw new Error('Choose a profile color.');
  if (readDirectory().profiles.some((p) => p.id !== id && p.name.toLowerCase() === value.toLowerCase())) {
    throw new Error('That name is already in use. Open the saved profile or choose a different name.');
  }
  return { name: value, color, team };
}

export function writeProfile(profile) {
  localStorage.setItem(PROFILE_PREFIX + profile.id, JSON.stringify(profile));
  return profile;
}

export function createProfile(fields, legacyEmail = '') {
  const details = validateProfile(fields);
  let history = [];
  if (legacyEmail) {
    const key = PREDICTION_HISTORY_KEY + ':' + legacyEmail.trim().toLowerCase();
    const records = JSON.parse(localStorage.getItem(key) || '[]');
    if (Array.isArray(records)) history = savedRows(records);
    if (!history.length) throw new Error('No earlier forecasts found for that email in this browser.');
  }
  return writeProfile({ ...details, history, id: crypto.randomUUID(), lastUsed: Date.now(), slate: null });
}

export function withResults(profile, scores) {
  const byGame = new Map(scores.map((score) => [buildMatchupKey(score), score]));
  let changed = false;
  const history = profile.history.map((item) => {
    const score = byGame.get(buildMatchupKey(item));
    if (!score || !Number.isFinite(score.home_score) || !Number.isFinite(score.away_score)
      || (score.home_score === item.final_home_score && score.away_score === item.final_away_score)) return item;
    changed = true;
    return { ...item, final_home_score: score.home_score, final_away_score: score.away_score,
      score_updated_at: score.updated_at };
  });
  return changed ? { ...profile, history } : profile;
}
