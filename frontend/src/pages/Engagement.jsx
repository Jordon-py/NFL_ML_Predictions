import { useEffect, useState } from 'react';
import { loadVisitors, loadWeekly } from '../api/neonAccounts';
import { features } from '../utils/activityCsv';
import './Engagement.css';

const count = n => n.toLocaleString('en-US');
const date = day => new Date(day).toLocaleDateString('en-US', {
  month: 'short', day: 'numeric', timeZone: 'UTC',
});
const range = week => date(week.start) + ' – ' + date(week.end);
const delta = n => n > 0 ? '+' + count(n) : count(n);
const rate = week => week.pregame ? (100 * week.picks / week.pregame).toFixed(1) + '%' : '—';

export function LiveVisitors({ onDenied }) {
  const [live, setLive] = useState(null);
  useEffect(() => {
    let request = 0;
    async function update() {
      const version = ++request;
      if (document.hidden) {
        setLive(null);
        return;
      }
      const timeout = setTimeout(() => {
        if (version === request) setLive(false);
      }, 12000);
      try {
        const sample = await loadVisitors();
        if (version === request) setLive(sample || false);
      } catch (error) {
        if (version !== request) return;
        if (error?.code === '42501') onDenied();
        else setLive(false);
      } finally { clearTimeout(timeout); }
    }
    update();
    const timer = setInterval(update, 30000);
    document.addEventListener('visibilitychange', update);
    return () => {
      request++;
      clearInterval(timer);
      document.removeEventListener('visibilitychange', update);
    };
  }, [onDenied]);

  return <section className="visitor-strip" aria-label="Live visitors">
    <h2><span className={live ? 'visitor-on' : ''} />Live visitors</h2>
    {live ? <>
      <strong>{count(live.guests + live.accounts)}</strong>
      <div className="visitor-split">
        <span><b>{count(live.guests)}</b> {live.guests === 1 ? 'guest' : 'guests'}</span>
        <span><b>{count(live.accounts)}</b> signed in</span>
      </div>
      <small>Last 2 min · Updates every 30s</small>
    </> : <p role="status">{live === null ? 'Checking…' : 'Count unavailable. Retrying automatically.'}</p>}
  </section>;
}

function Comparison({ latest, prior }) {
  const rows = [
    ['Forecasters', latest.forecasters, prior.forecasters],
    ['Saved on 2+ days', latest.repeat, prior.repeat],
    ['Forecasts saved', latest.saves, prior.saves],
    ['Pregame saves', latest.pregame, prior.pregame],
    ['Replay saves', latest.replays, prior.replays],
    ['Personal picks', latest.picks, prior.picks],
  ];
  const game = latest.topGame;
  const [, week, home, away] = game ? game.game.split('-') : [];
  return <div className="week-body">
    <div>
      <p>Completed weeks · Compared with {range(prior)} · Pacific time</p>
      <table aria-label="Weekly forecast activity">
        <thead><tr><th>Activity</th><th>Latest</th><th>Prior</th><th>Change</th></tr></thead>
        <tbody>{rows.map(([label, value, previous]) => <tr key={label}>
          <th scope="row">{label}</th><td>{count(value)}</td><td>{count(previous)}</td>
          <td>{delta(value - previous)}</td>
        </tr>)}</tbody>
      </table>
      <p>Personal pick rate <b>{rate(latest)}</b> · Prior week {rate(prior)}</p>
    </div>
    <div className="week-highlights">
      {game && <p>Most popular matchup<br /><b>{away} at {home} · Week {week} · {count(game.fans)} {game.fans === 1 ? 'fan' : 'fans'}</b></p>}
      {latest.peak && <p>Busiest day<br /><b>{date(latest.peak.day)} · {count(latest.peak.saves)} {latest.peak.saves === 1 ? 'save' : 'saves'}</b></p>}
      <p>Signed-in feature reach</p>
      {latest.coverage === 'none' ? <p>Feature tracking began after this week.</p> : <>
        {latest.coverage === 'partial' && <p>Partial week of tracking</p>}
        <ul>{features.map(([key, text]) => <li key={key}><span>{text}</span><b>{count(latest.reach[key] ?? 0)}</b></li>)}</ul>
      </>}
    </div>
  </div>;
}

export function WeeklyReport({ onDenied }) {
  const [report, setReport] = useState(null);
  useEffect(() => {
    let current = true;
    loadWeekly().then(data => { if (current) setReport(data || false); }).catch(error => {
      if (!current) return;
      if (error?.code === '42501') onDenied();
      else setReport(false);
    });
    return () => { current = false; };
  }, [onDenied]);
  if (!report) return <p className="week-status" role="status">{report === null
    ? 'Loading weekly report…' : 'Weekly report unavailable. Refresh to retry.'}</p>;
  const { latest, prior } = report;
  const change = latest.saves - prior.saves;
  return <details className="week-report">
    <summary>
      <b>Weekly report</b>
      <span>{range(latest)} · Tue–Mon PT</span>
      <strong className={change < 0 ? 'week-down' : undefined}>{change ? delta(change) + (Math.abs(change) === 1 ? ' save' : ' saves') : 'No change in saves'}</strong>
    </summary>
    <Comparison latest={latest} prior={prior} />
  </details>;
}
