import { teamName } from './matchupDisplay';

// Current clubs only. Base and trim come from backend/data/team_logos.csv.
// Badge, base, trim, ink on white glass, ink on black glass. The last two
// keep text legible even when the jersey color is close to the background.
const colors = {
  ARI: ['#97233f', '#97233f', '#000000', '#8d1731', '#ff9fae'],
  ATL: ['#a71930', '#a71930', '#000000', '#97172b', '#ff95a3'],
  BAL: ['#735ad6', '#241773', '#9e7c0c', '#49208a', '#bfa4ff'],
  BUF: ['#2768ec', '#00338d', '#c60c30', '#103e9e', '#91baff'],
  CAR: ['#0085ca', '#0085ca', '#000000', '#005c91', '#72d2ff'],
  CHI: ['#e64100', '#0b162a', '#e64100', '#993600', '#ffaf77'],
  CIN: ['#fb4f14', '#fb4f14', '#000000', '#9f3106', '#ffa376'],
  CLE: ['#ff3c00', '#ff3c00', '#311d00', '#97360f', '#ffab7c'],
  DAL: ['#91b9df', '#002244', '#b0b7bc', '#173859', '#b6d3f3'],
  DEN: ['#fb4f14', '#002244', '#fb4f14', '#9c3309', '#ffaa70'],
  DET: ['#0076b6', '#0076b6', '#b0b7bc', '#005792', '#7fcfff'],
  GB: ['#ffb612', '#203731', '#ffb612', '#104832', '#ffcc53'],
  HOU: ['#cc203f', '#03202f', '#a71930', '#9d1232', '#ff94ab'],
  IND: ['#418ae5', '#002c5f', '#a5acaf', '#0b3c78', '#93bfff'],
  JAX: ['#00a6b8', '#006778', '#000000', '#00555d', '#62e1e0'],
  KC: ['#e31837', '#e31837', '#ffb612', '#a7092b', '#ff9caa'],
  LAC: ['#009dea', '#007bc7', '#ffc20e', '#005786', '#77d0ff'],
  LAR: ['#3864f0', '#003594', '#ffd100', '#093d98', '#91bdff'],
  LV: ['#a5acaf', '#000000', '#a5acaf', '#29343e', '#dce4ec'],
  MIA: ['#00bcb0', '#008e97', '#f58220', '#005858', '#5de4d8'],
  MIN: ['#9965de', '#4f2683', '#ffc62f', '#57248b', '#c3a4ff'],
  NE: ['#e23345', '#002244', '#c60c30', '#941435', '#ff99a8'],
  NO: ['#d3bc8d', '#d3bc8d', '#000000', '#674d1e', '#e7cb94'],
  NYG: ['#3363bc', '#0b2265', '#a71930', '#1a3986', '#9abaff'],
  NYJ: ['#009478', '#003f2d', '#000000', '#00553a', '#67e0bc'],
  PHI: ['#00a5ab', '#004c54', '#a5acaf', '#005354', '#69dfe0'],
  PIT: ['#ffb612', '#000000', '#ffb612', '#674600', '#ffc533'],
  SEA: ['#69be28', '#002244', '#69be28', '#235211', '#a1e564'],
  SF: ['#dd282c', '#aa0000', '#b3995d', '#9f121d', '#ff9896'],
  TB: ['#d82c2b', '#a71930', '#322f2b', '#96171c', '#ff9d92'],
  TEN: ['#4b92db', '#002244', '#4b92db', '#0d4589', '#93caff'],
  WAS: ['#ffb612', '#5a1414', '#ffb612', '#71172c', '#ffd164'],
};

export const teams = Object.keys(colors);
export const isTeam = code => typeof code === 'string' && Object.hasOwn(colors, code);
export const teamAccent = code => isTeam(code) ? colors[code][0] : '#52e9ca';

export function fanPalette(code) {
  if (!isTeam(code)) return null;
  const [badge, base, trim, light, dark] = colors[code];
  return { badge, base, trim, light, dark };
}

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
