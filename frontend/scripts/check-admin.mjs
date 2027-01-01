// Run from frontend/ with a local Chrome install. No real sessions or network data.
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const data = {
  asOf: '2026-12-31T19:02:00Z', profiles: 60, forecasters: 34, repeat: 18, picks: 35,
  matchups: [
    { game: '2026-16-DET-NYG', fans: 16, saves: 20 },
    { game: '2026-16-LV-DEN', fans: 13, saves: 15 },
    { game: '2026-16-PHI-HOU', fans: 8, saves: 10 },
    { game: '2026-16-GB-CHI', fans: 7, saves: 7 },
    { game: '2026-16-LAR-SEA', fans: 4, saves: 4 },
  ],
  started: '2026-12-26', reach: { predictions: 49, history: 27, overview: 21, account: 11, highlights: 19 },
};
function fixture(days) {
  const daily = Array.from({ length: days }, (_, i) => {
    const j = (days - i - 1) % 7;
    return { day: '2026-12-' + String(32 - days + i).padStart(2, '0'),
      fans: [2, 7, 14, 6, 20, 15, 7][j], pregame: [3, 12, 21, 8, 39, 25, 13][j],
      replays: [1, 2, 0, 3, 6, 8, 1][j] };
  });
  return { ...data, daily, pregame: daily.reduce((sum, d) => sum + d.pregame, 0),
    replays: daily.reduce((sum, d) => sum + d.replays, 0) };
}

const fixtures = ['ATL-TB','BAL-CLE','CHI-GB','DAL-JAX','DEN-BUF','DET-NYG','IND-CIN','KC-SF',
  'LV-TEN','MIA-LAC','MIN-WAS','NO-ARI','NYJ-NE','PHI-HOU','PIT-CAR','SEA-LAR'];
const modelRows = fixtures.map((pair,i) => ({
  game: '2026-16-' + pair, home: 24 + i % 4, away: 20, homeChance: .61, awayChance: .39,
}));
const results = fixtures.map((pair, i) => ({
  home_team: pair.split('-')[0], away_team: pair.split('-')[1], week: 16, season: 2026, status: 'final',
  home_score: 20 + [3,1,5,19,12,2,7,-14,4,31,-7,20,10,13,9,6][i], away_score: 20,
}));

const browser = await chromium.launch({ channel: 'chrome' });
const server = await createServer({ server: { host: '127.0.0.1', port: 0 } });
try {
  await server.listen();
  const origin = new URL(server.resolvedUrls.local[0]).origin;
  const page = await browser.newPage({ colorScheme: 'dark', viewport: { width: 1360, height: 1140 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.pathname === '/schedule/results') return route.fulfill({
      json: results, headers: { 'access-control-allow-origin': '*' },
    });
    if (url.origin !== origin) return route.abort();
    const js = body => route.fulfill({ contentType: 'text/javascript', body });
    if (url.pathname === '/src/hooks/useAccounts.js') return js(`
      export const useAccounts = () => ({ isAuthenticated: true, cloud: true, userId: 'test',
        user: { id: 'test', team: 'LV', name: 'Demo', history: [] }, signOut() {} });`);
    if (url.pathname === '/src/api/neonAccounts.js') return js(`
      export const loadModelForecasts = async () => (${JSON.stringify(modelRows)});
      export const loadCompetition = async scores => scores === null ? {} :
        ['TEN','LV','TEN','SF','LV','LAR',null,'TEN','NE'].map((team,i) => ({
          name: i === 0 ? 'Skyline' : 'Example fan ' + i, team, saves: 12, picks: 5,
          wins: i % 3, losses: 2, draws: i % 2, identical: i % 2
        }));
      export const isAdmin = async () => true;
      export const loadVisitors = async () => ({ guests: 6, accounts: 3 });
      export const pingVisitor = async () => { window.sentPresence = true; };
      const sample = { start: '2026-12-22', end: '2026-12-28', forecasters: 34, repeat: 12, saves: 142,
        pregame: 121, replays: 21, picks: 35, coverage: 'complete', reach: { predictions: 39, history: 12 },
        peak: { day: '2026-12-27', saves: 45 }, topGame: { game: '2026-16-DET-NYG', fans: 16 } };
      export const loadWeekly = async () => ({ latest: sample, prior: {
        ...sample, start: '2026-12-15', end: '2026-12-21', saves: 122, forecasters: 26, pregame: 101 } });
      export const recordFeature = async () => {};
      export async function loadActivity(days) {
        if (window.deny) throw { code: '42501' };
        return (${JSON.stringify({7: fixture(7), 30: fixture(30)})})[days];
      }`);
    return route.continue();
  });
  await mkdir('admin-check', { recursive: true });
  await page.goto(origin + '/admin');
  await page.getByRole('heading', { name: 'Personal pick rate' }).waitFor();
  await page.getByRole('heading', { name: 'Live visitors' }).waitFor();
  assert.equal(await page.locator('.visitor-strip strong').textContent(), '9');
  await page.getByRole('button', { name: /Titans/ }).click();
  await page.getByText('Skyline').waitFor();
  await page.getByRole('searchbox').fill('skyline');
  assert.equal(await page.locator('.roster tbody tr').count(), 1);
  await page.getByText('Reset', { exact: true }).click();
  assert.equal(await page.locator('.roster tbody tr').count(), 9);
  await page.getByText('Weekly report', { exact: true }).click();
  await page.getByText('Most popular matchup').waitFor();
  await page.evaluate(() => document.fonts.ready);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
  await page.screenshot({ path: 'admin-check/desktop.png', fullPage: true, animations: 'disabled' });
  await page.getByRole('img', { name: '87.5% correct' }).waitFor();
  await page.getByRole('button', { name: '2 Missed' }).click();
  assert.equal(await page.locator('.plot-field button').count(), 2);
  await page.getByRole('button', { name: 'Total', exact: true }).click();
  await page.getByText('Show all games').click();
  await page.locator('.plot-field button').first().press('End');
  assert.equal(await page.locator('.plot-field button').last().getAttribute('aria-pressed'), 'true');
  const slider = page.getByRole('slider');
  await page.getByRole('button', { name: /Peak/ }).click();
  assert.match(await slider.getAttribute('aria-valuetext'), /Dec 27/);
  await page.getByRole('button', { name: /Today/ }).click();
  assert.match(await slider.getAttribute('aria-valuetext'), /Dec 31/);
  await slider.press('Home');
  assert.match(await slider.getAttribute('aria-valuetext'), /Dec 25/);
  await page.getByText('30 days', { exact: true }).click();
  await page.waitForSelector('input[max="29"]');
  await page.getByRole('button', { name: 'Switch to light mode' }).click();
  await page.getByText('Weekly report', { exact: true }).click();
  await page.getByRole('button', { name: /Titans/ }).click();
  await page.getByText('Skyline').waitFor();
  await page.getByRole('img', { name: '87.5% correct' }).waitFor();
  for (const width of [1024, 861, 840, 540, 390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    const overflow = await page.locator('.activity, .activity-card, .model-report, .forecast-grid, .team-bars, .roster-scroll, .activity-actions, .activity-metrics, .week-body, .visitor-strip, .week-report').evaluateAll(
      items => items.some(el => el.scrollWidth > el.clientWidth + 2)
    );
    assert.equal(overflow, false, 'Horizontal overflow at ' + width);
    const columns = await page.locator('.activity-metrics').evaluate(el =>
      getComputedStyle(el).gridTemplateColumns.split(' ').length);
    assert.equal(columns, width <= 840 ? 2 : 4, 'Metric grid at ' + width);
    const dates = await page.locator('.activity-bar span:visible').evaluateAll(items =>
      items.map(el => ({ left: el.getBoundingClientRect().left, right: el.getBoundingClientRect().right })));
    assert.ok(dates.every((rect, i) => !i || rect.left >= dates[i-1].right + 3), 'Date spacing at ' + width);
    if (width === 390 || width === 320) {
      await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
      await page.screenshot({ path: 'admin-check/mobile-' + width + '.png', fullPage: true, animations: 'disabled' });
    }
  }
  assert.equal(await page.evaluate(() => !!window.sentPresence), false);
  await page.reload();
  await page.waitForSelector('input[max="29"]');
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export CSV' }).click();
  const csv = await readFile(await (await download).path(), 'utf-8');
  assert.match(csv, /2026-12-02/);
  assert.ok(csv.includes('Repeat rate (%),52.9'));
  assert.doesNotMatch(csv, /Demo|owner|email|Skyline/i);
  await page.evaluate(() => { window.deny = true; });
  await page.getByRole('button', { name: 'Refresh dashboard' }).click();
  await page.getByText(/Admin access required/).waitFor();
  assert.equal(await page.locator('.activity-metrics').count(), 0);
  assert.deepEqual(errors, []);
  console.log('Admin routing, charts, themes, responsive layout, CSV, saved range and revocation passed.');
} finally {
  await browser.close();
  await server.close();
}
