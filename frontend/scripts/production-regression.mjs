import assert from 'node:assert/strict';
import { chromium, webkit } from 'playwright';

const base = new URL(process.env.PRODUCTION_URL || 'https://new-nfl-predict.vercel.app');
const videoPath = process.env.VIDEO_TEST_PATH || '/app';
const jsMime = /^(?:text|application)\/(?:javascript|ecmascript|x-javascript)(?:;|$)/i;
const asset = url => url.origin === base.origin && /\.m?js$/.test(url.pathname);
const failures = [];
const check = async (name, fn) => {
  try { await fn(); console.log('PASS', name); }
  catch (error) { failures.push(name); console.error('FAIL', name, error.message); }
};
const request = url => fetch(url, { signal: AbortSignal.timeout(20000), redirect: 'manual' });

// A fresh Playwright context starts signed out. Use a disposable browser-only
// profile so rendering checks reach /app without credentials or persisted picks.
async function openDashboard(page) {
  await page.getByRole('button', { name: 'Use a browser-only profile' }).click();
  await page.getByLabel('Display name').fill('Release check');
  await page.getByRole('button', { name: /^Create profile/ }).click();
  await page.getByRole('main', { name: 'NFL Predict Dashboard' }).waitFor();
}

async function verifyPreview(page) {
  await page.getByRole('heading', { name: /Week [0-9]+ predictions/ }).waitFor();
  // Completed weeks and weeks without scheduled kickoffs have no pregame brief.
  if (!await page.getByRole('button', { name: /^Preview .* without saving$/ }).count()) return;
  const brief = page.getByRole('region', { name: 'Weekly brief' });
  await brief.getByRole('button', { name: /^Closest odds/ }).click({ timeout: 35000 });
  const preview = page.getByRole('dialog', { name: /Preview/ });
  await preview.getByRole('img', { name: /^Win probability/ }).waitFor();
  await preview.getByRole('region', { name: 'Matchup intelligence' }).waitFor();
  for (const panel of [brief, preview]) {
    assert.ok(await panel.evaluate(el => el.scrollWidth <= el.clientWidth + 1), 'Horizontal overflow at 390px');
  }
  await page.keyboard.press('Escape');
  await preview.waitFor({ state:'detached' });
}

await check('missing chunk returns 404 or 410, not SPA HTML with success', async () => {
  const response = await request(new URL('/assets/regression-missing-' + crypto.randomUUID() + '.js', base));
  assert.ok([404, 410].includes(response.status), 'Unexpected status ' + response.status);
});

for (const [name, engine] of [['chromium', chromium], ['webkit', webkit]]) {
  await check(name + ' production rendering and module MIME', async () => {
    const browser = await engine.launch();
    try {
      const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
      const errors = [];
      const modules = new Set();
      page.on('pageerror', error => errors.push(error.message));
      page.on('requestfailed', req => {
        if (asset(new URL(req.url()))) errors.push('Failed module: ' + req.url());
      });
      page.on('response', res => {
        if (!asset(new URL(res.url()))) return;
        // A 304 has no body. Trust it only for a module already verified in this context.
        if (res.status() === 304 && modules.has(res.url())) return;
        if (!res.ok() || !jsMime.test(res.headers()['content-type'] || '')) {
          errors.push('Invalid module response: ' + res.status() + ' ' + res.url());
        } else {
          modules.add(res.url());
        }
      });
      for (const path of ['/', '/app']) {
        await page.goto(new URL(path, base).href, { waitUntil: 'domcontentloaded' });
        await page.locator('#root').waitFor({ state: 'attached' });
        await page.waitForFunction(() => {
          const root = document.querySelector('#root');
          return root && root.innerText.trim() && !/^(Loading|Opening account)/i.test(root.innerText.trim());
        }, { }, { timeout: 30000 });
        if (path === '/app') {
          await openDashboard(page);
          await verifyPreview(page);
        }
        assert.equal(await page.locator('.error-boundary-container').count(), 0, 'React error boundary rendered');
      }
      assert.ok(modules.size > 0, 'No JavaScript modules observed');
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });
}

await check('production video playback (requires accessible matchup fixture)', async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext(process.env.VIDEO_STORAGE_STATE ? { storageState: process.env.VIDEO_STORAGE_STATE } : {});
    const page = await context.newPage();
    await page.goto(new URL(videoPath, base).href);
    if (!process.env.VIDEO_STORAGE_STATE && new URL(videoPath, base).pathname === '/app') {
      await openDashboard(page);
    }
    if (process.env.VIDEO_OPEN_SELECTOR) await page.locator(process.env.VIDEO_OPEN_SELECTOR).first().click({ timeout: 20000 });
    else await page.getByRole('button', { name: /^Play / }).first().click({ timeout: 30000 });
    const player = page.locator('iframe[src*="youtube.com/embed/"], iframe[src*="youtube-nocookie.com/embed/"]').first();
    await player.waitFor({ timeout: 30000 });
    const src = new URL(await player.getAttribute('src'), base);
    assert.ok(['www.youtube.com', 'www.youtube-nocookie.com', 'youtube.com'].includes(src.hostname));
    assert.match(src.pathname, /^\/embed\/[\w-]{11}$/);
    const frame = player.contentFrame();
    const play = frame.locator('.ytp-large-play-button, .ytp-play-button').first();
    await play.click({ timeout: 20000 });
    await frame.locator('video').first().waitFor({ state: 'attached', timeout: 20000 });
    const video = frame.locator('video').first();
    const start = await video.evaluate(v => v.currentTime);
    await video.evaluate((v, start) => new Promise((resolve, reject) => {
      const timer = setInterval(() => {
        if (!v.paused && v.currentTime > start + 0.5) { clearInterval(timer); clearTimeout(deadline); resolve(); }
      }, 250);
      const deadline = setTimeout(() => { clearInterval(timer); reject(new Error('Playback did not advance')); }, 20000);
    }), start);
  } finally { await browser.close(); }
});
if (failures.length) { console.error('Failed checks:', failures.join(', ')); process.exitCode = 1; }
