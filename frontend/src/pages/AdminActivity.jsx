import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import NavBar from '../components/NavBar/NavBar';
import { loadActivity } from '../api/neonAccounts';
import { teamAccent, teamInfo } from '../utils/teams';
import { activitySummary, features, saveActivity } from '../utils/activityCsv';
import { LiveVisitors, WeeklyReport } from './Engagement';
import AdminCompetition from './AdminCompetition';
import AdminForecasts from './AdminForecasts';
import './AdminActivity.css';

const number = n => n.toLocaleString('en-US');
const date = day => new Date(day).toLocaleDateString('en-US', {
  month: 'short', day: 'numeric', timeZone: 'UTC',
});
const percent = value => value === null ? '—' : number(value) + '%';

function Metrics({ data }) {
  const { saves, repeatRate, perFan } = activitySummary(data);
  return <dl className="activity-metrics">
    {[
      ['Forecasts saved', number(saves), `${number(data.pregame)} pregame · ${number(data.replays)} ${data.replays === 1 ? 'replay' : 'replays'}`],
      ['Forecasters', number(data.forecasters), `of ${number(data.profiles)} cloud profiles`],
      ['Repeat rate', percent(repeatRate), `${number(data.repeat)} saved on 2+ days`],
      ['Saves per fan', perFan === null ? '—' : number(perFan), 'Per saving account'],
    ].map(([label, value, note]) => <div key={label}>
      <dt>{label}</dt><dd>{value}</dd><dd>{note}</dd>
    </div>)}
  </dl>;
}

function DailyChart({ daily }) {
  const totals = daily.map(d => d.pregame + d.replays);
  const peak = Math.max(...totals);
  const busiest = totals.lastIndexOf(peak);
  const today = daily.length - 1;
  const [index, select] = useState(() => totals[today] ? today : busiest);
  const selected = daily[index];
  const label = `${date(selected.day)} · ${selected.pregame} pregame · ${selected.replays} replays · ${selected.fans} forecasters`;
  const short = daily.length === 7;

  return <section className="activity-card">
    <div className="activity-heading">
      <h2>Daily saves</h2>
      <div className="activity-legend"><span>Pregame</span><span>Replay</span></div>
    </div>
    {peak === 0 ? <p className="activity-empty">No forecasts saved in this period.</p> : <>
      <div className={short ? "activity-plot" : "activity-plot month"} style={{ '--count': daily.length }}>
        {daily.map(({ day, pregame, replays }, i) => <div key={day} aria-hidden="true"
          className={i === index ? 'activity-bar selected' : 'activity-bar'}>
          {(short || i === index) && <b>{number(pregame + replays)}</b>}
          <i style={{ height: (replays / peak * 100) + '%' }} />
          <i className={replays ? undefined : "cap"} style={{ height: (pregame / peak * 100) + '%' }} />
          {(short || i % 7 === 0) &&
            <span>{short ? <><em>{date(day).split(' ')[0]} </em>{Number(day.slice(-2))}</> : date(day)}</span>}
        </div>)}
        <input type="range" aria-label="Inspect daily saves" aria-valuetext={label}
          min="0" max={daily.length - 1} value={index} onChange={e => select(Number(e.target.value))} />
      </div>
      <div className="activity-detail" aria-live="polite" aria-atomic="true">
        <b>{date(selected.day)}</b><span>{number(selected.pregame)} pregame</span>
        <span>{number(selected.replays)} {selected.replays === 1 ? 'replay' : 'replays'}</span>
        <span>{number(selected.fans)} {selected.fans === 1 ? 'fan' : 'fans'}</span>
      </div>
      <div className="activity-jump">
        <button onClick={() => select(busiest)} aria-pressed={index === busiest}>
          Peak · {date(daily[busiest].day)} · {number(peak)} {peak === 1 ? 'save' : 'saves'}
        </button>
        <button onClick={() => select(today)} aria-pressed={index === today}>Today · UTC</button>
      </div>
    </>}
  </section>;
}

function PersonalPicks({ pregame, picks }) {
  const share = pregame ? picks * 100 / pregame : null;
  return <section className="activity-card activity-picks">
    <h2>Personal pick rate</h2>
    <div className="activity-ring">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="60" cy="60" r="53" />
        <circle cx="60" cy="60" r="53" pathLength="100" strokeDasharray={`${share ?? 0} 100`} />
      </svg>
      <strong>{share === null ? '—' : number(Number(share.toFixed(1))) + '%'}</strong>
    </div>
    <p>{pregame ? <><b>{number(picks)} of {number(pregame)}</b> pregame saves<br />include a personal score.</>
      : 'No pregame forecasts saved yet.'}</p>
  </section>;
}

function Club({ code }) {
  return <span className="activity-club" title={teamInfo(code)?.name}
    style={{ '--club': teamAccent(code) }}>{code}</span>;
}

function Matchups({ games }) {
  return <section className="activity-card">
    <h2>Top matchups</h2>
    {games.length ? <table className="activity-table">
      <thead><tr><th>Matchup</th><th>Fans</th><th>Saves</th></tr></thead>
      <tbody>{games.map(({ game, fans, saves }) => {
        const [season, week, home, away] = game.split('-');
        return <tr key={game}>
          <th scope="row">
            <Club code={away} /> <span>at</span> <Club code={home} />
            <small>{season} · Week {week}</small>
          </th>
          <td>{number(fans)}</td><td>{number(saves)}</td>
        </tr>;
      })}</tbody>
    </table> : <p className="activity-empty">Saved games will appear here.</p>}
  </section>;
}

function Reach({ data }) {
  const ranked = features.map(([key, title]) => ({ key, title, count: data.reach[key] ?? 0 }))
    .sort((a, b) => b.count - a.count);
  return <section className="activity-card">
    <h2>Feature reach</h2>
    {data.started ? <>
      <p>Share of {number(data.profiles)} cloud profiles · since {date(data.started > data.daily[0].day ? data.started : data.daily[0].day)}</p>
      <ul className="activity-reach">
        {ranked.map(({ key, title, count }) => {
          const share = data.profiles ? 100 * count / data.profiles : null;
          return <li key={key}><span>{title}</span>
            <b>{number(count)} <small>{percent(share === null ? null : +share.toFixed(1))}</small></b>
            <div><i style={{ width: (share ?? 0) + '%' }} /></div>
          </li>;
        })}
      </ul>
    </> : <p className="activity-empty">Waiting for the first signed-in page or highlight open.</p>}
  </section>;
}

function Report({ data, onDenied }) {
  return <>
    <LiveVisitors onDenied={onDenied} />
    <Metrics data={data} />
    <AdminForecasts onDenied={onDenied} />
    <div className="activity-grid">
      <DailyChart daily={data.daily} />
      <PersonalPicks pregame={data.pregame} picks={data.picks} />
      <Matchups games={data.matchups} />
      <Reach data={data} />
    </div>
    <WeeklyReport onDenied={onDenied} />
    <AdminCompetition onDenied={onDenied} />
    <details className="activity-method">
      <summary>How to read these numbers</summary>
      <p>Live visitors combine guest browsers and signed-in accounts active in the past two minutes.
        Privacy preferences can reduce visitor and feature counts.</p>
      <p>The 7- and 30-day views include today’s partial UTC data. A fan is a cloud account that saved
        a forecast. Repeat rate is the share of those accounts saving on at least two distinct UTC days.
        Clearing history removes those saves from reports.</p>
      <p>Reach counts each account once per feature. Highlights count opens, even if playback never starts.
        The weekly report always compares the last two completed Tuesday–Monday weeks in Pacific time.</p>
    </details>
  </>;
}

export default function AdminActivity({ authSession, onSignOut }) {
  const key = 'nfl.admin.days.' + authSession.userId;
  const [days, setDays] = useState(() => {
    try { return localStorage.getItem(key) === '30' ? 30 : 7; }
    catch { return 7; }
  });
  const [revision, refresh] = useState(0);
  const [report, setReport] = useState(null);
  const cloud = authSession.cloud === true;
  useEffect(() => {
    if (!cloud) return;
    let active = true;
    loadActivity(days).then(data => {
      if (!active) return;
      setReport({ data, days, revision });
      // Only retain the range, never account statistics.
      if (data) {
        try { localStorage.setItem(key, String(days)); } catch { /* Tab-only preference. */ }
      }
    }).catch(error => {
      if (active) setReport({ denied: error?.code === '42501', days, revision });
    });
    return () => { active = false; };
  }, [cloud, days, revision, key]);

  const onDenied = useCallback(() => setReport({ denied: true, days, revision }), [days, revision]);
  const current = report?.days === days && report.revision === revision ? report : null;
  const data = current?.data;
  const reload = () => refresh(n => n + 1);
  const denied = !cloud || current?.denied;
  return <>
    <NavBar authSession={authSession} onSignOut={onSignOut} state={{ healthLabel: 'Admin' }} />
    <main className="activity">
      <header className="activity-toolbar">
        <div>
          <span className="activity-kicker">NFL Predict · Admin</span>
          <h1>Fan activity</h1>
          {data && <p>{date(data.daily[0].day)} – {date(data.asOf)} · {new Date(data.asOf).toISOString().slice(11, 16)} UTC · Partial day</p>}
        </div>
        {!denied && <div className="activity-actions">
          <div role="group" aria-label="Activity period">
            {[7, 30].map(n => <button key={n} aria-pressed={days === n}
              onClick={() => { if (days !== n) { setDays(n); reload(); } }}>{n} days</button>)}
          </div>
          {data && <button className="activity-export" onClick={() => saveActivity(data)}>
            <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none"
              stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4" />
            </svg>Export CSV
          </button>}
          <button aria-label="Refresh dashboard" title="Refresh dashboard" onClick={reload} disabled={!current}>
            <svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none"
              stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M21 4v6h-6M3 20v-6h6M4 9a8.5 8.5 0 0 1 15-3l2 4M3 14l2 4a8.5 8.5 0 0 0 15-3" />
            </svg>
          </button>
        </div>}
      </header>
      {denied ? <p role="alert">Admin access required. <Link to="/settings">Back to account</Link></p>
        : !current ? <p role="status">Loading activity…</p>
        : !data ? <p role="alert">Unable to load activity. <button onClick={reload}>Try again</button></p>
        : <Report key={days} data={data} onDenied={onDenied} />}
    </main>
  </>;
}
