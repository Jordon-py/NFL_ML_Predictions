import { normalizeTeamCode } from './gameUtils.js';

// Only round for display. Accuracy metrics use the original projection.
export const showScore = (value) => Number.isFinite(value) ? Math.round(value) : '—';

const NFL_TEAMS_MAP = {
  ARI: 'Arizona Cardinals',
  ATL: 'Atlanta Falcons',
  BAL: 'Baltimore Ravens',
  BUF: 'Buffalo Bills',
  CAR: 'Carolina Panthers',
  CHI: 'Chicago Bears',
  CIN: 'Cincinnati Bengals',
  CLE: 'Cleveland Browns',
  DAL: 'Dallas Cowboys',
  DEN: 'Denver Broncos',
  DET: 'Detroit Lions',
  GB: 'Green Bay Packers',
  HOU: 'Houston Texans',
  IND: 'Indianapolis Colts',
  JAX: 'Jacksonville Jaguars',
  KC: 'Kansas City Chiefs',
  LA: 'Los Angeles Rams',
  LV: 'Las Vegas Raiders',
  LAC: 'Los Angeles Chargers',
  LAR: 'Los Angeles Rams',
  MIA: 'Miami Dolphins',
  MIN: 'Minnesota Vikings',
  NE: 'New England Patriots',
  NO: 'New Orleans Saints',
  NYG: 'New York Giants',
  NYJ: 'New York Jets',
  PHI: 'Philadelphia Eagles',
  PIT: 'Pittsburgh Steelers',
  SD: 'Los Angeles Chargers',
  SF: 'San Francisco 49ers',
  SEA: 'Seattle Seahawks',
  STL: 'Los Angeles Rams',
  TB: 'Tampa Bay Buccaneers',
  TEN: 'Tennessee Titans',
  WAS: 'Washington Commanders',
  WSH: 'Washington Commanders',
};

export function teamName(code, name) {
  return name?.trim() || NFL_TEAMS_MAP[normalizeTeamCode(code)] || code;
}

export function gameMatchesSearch(game, query) {
  const terms = query.trim().toLowerCase().split(/[\s@,–—-]+/)
    .filter((term) => term && term !== 'vs' && term !== 'vs.' && term !== 'at');
  if (!terms.length) return true;

  const codes = [game.away_abbr || game.away_team, game.home_abbr || game.home_team].map(normalizeTeamCode);
  const names = [
    teamName(codes[0], game.away_name), teamName(codes[1], game.home_name),
    NFL_TEAMS_MAP[codes[0]], NFL_TEAMS_MAP[codes[1]], game.stadium,
  ].filter(Boolean).join(' ').toLowerCase();
  return terms.every((term) => {
    const code = normalizeTeamCode(term);
    // An exact team code like NE must not also match New York.
    if (Object.hasOwn(NFL_TEAMS_MAP, code)) return codes.includes(code);
    return names.includes(term) || codes.some((value) => value.startsWith(code));
  });
}

export function kickoffTime(value) {
  if (value == null || value === '') return null;
  const time = new Date(value).getTime();
  return Number.isFinite(time) ? time : null;
}

export function kickoffStatus(value, now) {
  const time = kickoffTime(value);
  if (time == null) return 'unknown';
  return time > now ? 'upcoming' : 'past';
}
