import { afterEach, expect, it, vi } from 'vitest';
import { weekReport } from './weekReport.js';
import weekPreview from '../api/week-preview.js';

const now = Date.parse('2026-12-31T16:00:00Z');
const day = 86400000;
const at = days => new Date(now + days * day).toISOString();
const season = { year: 2026, type: 2 };
const week = { number: 17 };
const event = {
  date: at(1), season, week, status: { type: { state: 'pre', name: 'STATUS_SCHEDULED' } },
  competitions: [{ competitors: [
    { homeAway: 'home', team: { id: '1', abbreviation: 'JAX' }, records: [{ type: 'home', summary: '4-2' }] },
    { homeAway: 'away', team: { id: '2', abbreviation: 'WSH' }, records: [{ type: 'total', summary: '7-7-1' }] },
  ] }],
};
const board = { week, season, events: [event] };
const report = { season, timestamp: at(0), status: 'success', injuries: [{ id: 1, injuries: [] }] };
const player = (displayName, status, days, position = 'WR') => ({
  athlete: { displayName, position: { abbreviation: position } }, status, date: at(days),
  details: { type: 'Knee' }, longComment: 'Not needed in the response',
});

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

it('only shows upcoming games in this slate, normalizing codes, records and duplicates', () => {
  const events = [event, event, { ...event, date: at(-1) }, { ...event, week: { number: 16 } },
    { ...event, status: { type: { state: 'post' } } },
    { ...event, status: { type: { state: 'pre', name: 'STATUS_POSTPONED' } } }];
  const { games } = weekReport({ ...board, events }, report, now);
  expect(games).toHaveLength(1);
  expect(games[0]).toMatchObject({ id: 'WAS-JAX', away: { record: '7-7-1', injuries: null },
    home: { record: null, injuries: [] } });
  expect(weekReport({ ...board, events: events.slice(2) }, null, now).games).toEqual([]);
  expect(weekReport({ events: [] }, null, now).games).toEqual([]);
});

it('prioritizes current statuses, removes resolved injuries, and discards old reports and notes', () => {
  const injuries = [player('Returning', 'Active', 0), player('Returning', 'Out', -2),
    player('Old', 'Out', -8), player('Receiver', 'Questionable', -1),
    player('Starter', 'Out', -1), player('Passer', 'Out', -2, 'QB')];
  const result = weekReport(board, { ...report, injuries: [{ id: 2, injuries }] }, now);
  expect(result.games[0].away.injuries.map(p => p.name)).toEqual(['Passer', 'Starter', 'Receiver']);
  expect(JSON.stringify(result)).not.toContain('Not needed');
});

it('does not interpret a stale, failed or missing report as a healthy team', () => {
  for (const data of [null, { ...report, timestamp: at(-2) }, { ...report, status: 'error' },
    { ...report, season: { ...season, year: 2025 } }]) {
    const result = weekReport(board, data, now);
    expect(result.games[0].home.injuries).toBeNull();
    expect(result.updated).toBeNull();
  }
});

it('rolls into the next week and caches the schedule even if the injury source is offline', async () => {
  vi.useFakeTimers();
  vi.setSystemTime(now);
  const next = { number: 18 };
  const fetch = vi.fn(async url => {
    if (url.endsWith('/injuries')) throw Error('offline');
    const data = url.includes('week=18') ? { ...board, week: next, events: [{ ...event, week: next }] }
      : { ...board, events: [{ ...event, date: at(-1) }] };
    return { ok: true, json: async () => data };
  });
  vi.stubGlobal('fetch', fetch);
  const res = { setHeader: vi.fn(), end: vi.fn() };
  await weekPreview({ method: 'GET' }, res);
  expect(res.setHeader).toHaveBeenCalledWith('Cache-Control', expect.stringContaining('s-maxage=600'));
  expect(JSON.parse(res.end.mock.calls[0][0])).toMatchObject({ round: 'Week 18', games: [{ home: { injuries: null } }] });
});

it('rejects writes without contacting any upstream source', async () => {
  const res = { setHeader: vi.fn(), end: vi.fn() };
  vi.stubGlobal('fetch', vi.fn());
  await weekPreview({ method: 'POST' }, res);
  expect(res.statusCode).toBe(405);
  expect(fetch).not.toHaveBeenCalled();
});
