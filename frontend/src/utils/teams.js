import { teamName } from './matchupDisplay';

// One current team per code. Old schedule aliases stay in gameUtils.
const accents = {
  ARI: '#97233f',
  ATL: '#a71930',
  BAL: '#735ad6',
  BUF: '#2768ec',
  CAR: '#0085ca',
  CHI: '#e64100',
  CIN: '#fb4f14',
  CLE: '#ff3c00',
  DAL: '#91b9df',
  DEN: '#fb4f14',
  DET: '#0076b6',
  GB: '#ffb612',
  HOU: '#cc203f',
  IND: '#418ae5',
  JAX: '#00a6b8',
  KC: '#e31837',
  LAC: '#009dea',
  LAR: '#3864f0',
  LV: '#a5acaf',
  MIA: '#00bcb0',
  MIN: '#9965de',
  NE: '#e23345',
  NO: '#d3bc8d',
  NYG: '#3363bc',
  NYJ: '#009478',
  PHI: '#00a5ab',
  PIT: '#ffb612',
  SEA: '#69be28',
  SF: '#dd282c',
  TB: '#d82c2b',
  TEN: '#4b92db',
  WAS: '#ffb612',
};

export const teams = Object.keys(accents);
export const isTeam = code => typeof code === 'string' && Object.hasOwn(accents, code);
export const teamAccent = code => isTeam(code) ? accents[code] : '#52e9ca';

export function teamInfo(code) {
  if (!isTeam(code)) return null;
  const espn = code === 'WAS' ? 'wsh' : code.toLowerCase();
  const variant = code === 'CAR' ? '500-dark' : '500';
  return {
    name: teamName(code),
    logo: 'https://a.espncdn.com/i/teamlogos/nfl/' + variant + '/' + espn + '.png',
    fallback: 'https://raw.githubusercontent.com/nflverse/nflverse-pbp/master/squared_logos/' + code + '.png',
  };
}
