import { weekReport } from '../server/weekReport.js';

const league = 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/';

async function read(path) {
  const response = await fetch(league + path, { signal: AbortSignal.timeout(6500) });
  if (!response.ok) throw Error('NFL feed unavailable');
  return response.json();
}

async function upcoming() {
  const board = await read('scoreboard');
  if (weekReport(board, null).games.length) return board;
  // ESPN may still be showing the previous week on Monday night.
  const { year, type } = board.season ?? {};
  const week = board.week?.number;
  if (!Number.isInteger(year) || !Number.isInteger(week) || ![2, 3].includes(type)) return board;
  const playoffs = type === 2 && week === 18;
  return read('scoreboard?dates=' + year + '&seasontype=' + (playoffs ? 3 : type)
    + '&week=' + (playoffs ? 1 : week + 1));
}

// Every visitor gets the same compact response. No fan identifiers or model data.
export default async function weekPreview(req, res) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    res.statusCode = 405;
    return res.end('{}');
  }
  try {
    const [board, report] = await Promise.all([upcoming(), read('injuries').catch(() => null)]);
    const data = weekReport(board, report);
    res.setHeader('Cache-Control', 'public, max-age=60, s-maxage=600, stale-while-revalidate=120');
    res.end(JSON.stringify(data));
  } catch {
    res.statusCode = 503;
    res.setHeader('Cache-Control', 'no-store');
    res.end(JSON.stringify({ error: 'Matchup feed unavailable' }));
  }
}
