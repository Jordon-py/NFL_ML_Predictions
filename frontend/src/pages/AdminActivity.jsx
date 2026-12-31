import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import NavBar from '../components/NavBar/NavBar';
import { loadActivity } from '../api/neonAccounts';
import { teamAccent, teamInfo } from '../utils/teams';
import './AdminActivity.css';

const number = n => n.toLocaleString('en-US');
const date = day => new Date(day).toLocaleDateString('en-US', {
  month: 'short', day: 'numeric', timeZone: 'UTC',
});
const features = [
  ['predictions', 'Predictions'], ['history', 'History'], ['overview', 'Overview'],
  ['account', 'Account'], ['highlights', 'Highlights opened'],
];

function Metrics({ data }) {
  return <dl className="activity-metrics">
    {[
      ['Cloud profiles', data.profiles, 'All accounts'],
      ['Forecasters', data.forecasters, 'Saved a forecast'],
      ['Repeat forecasters', data.repeat, 'Saved on 2+ days'],
      ['Forecasts saved', data.pregame + data.replays, `${number(data.replays)} replays`],
    ].map(([label, value, note]) => <div key={label}>
      <dt>{label}</dt><dd>{number(value)}</dd><dd>{note}</dd>
    </div>)}
  </dl>;
}

function DailyChart({ daily }) {
  const [index, select] = useState(daily.length - 1);
  const peak = Math.max(...daily.map(d => d.pregame + d.replays));
  const selected = daily[index];
  const label = `${date(selected.day)} · ${selected.pregame} pregame · ${selected.replays} replays · ${selected.fans} forecasters`;

  return <section className="activity-card">
    <div className="activity-heading">
      <h2>Daily saves</h2>
      <div className="activity-legend"><span>Pregame</span><span>Replay</span></div>
    </div>
    {peak === 0 ? <p className="activity-empty">No forecasts saved in this period.</p> : <>
      <div className="activity-plot" style={{ '--count': daily.length }}>
        {daily.map(({ day, pregame, replays }, i) => <div key={day} aria-hidden="true"
          className={i === index ? 'activity-bar selected' : 'activity-bar'}>
          {daily.length === 7 && <b>{number(pregame + replays)}</b>}
          <i style={{ height: (replays / peak * 100) + '%' }} />
          <i className={replays ? undefined : "cap"} style={{ height: (pregame / peak * 100) + '%' }} />
          {(daily.length === 7 || i % 7 === 0) &&
            <span>{daily.length === 7 ? date(day) : day.slice(5).replace('-', '/')}</span>}
        </div>)}
        <input type="range" aria-label="Inspect daily saves" aria-valuetext={label}
          min="0" max={daily.length - 1} value={index} onChange={e => select(Number(e.target.value))} />
      </div>
      <p className="activity-detail">{label}</p>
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
  return <section className="activity-card">
    <h2>Feature reach</h2>
    {data.started ? <>
      <p>Unique accounts · since {date(data.started > data.daily[0].day ? data.started : data.daily[0].day)}</p>
      <ul className="activity-reach">
        {features.map(([key, title]) => {
          const count = data.reach[key] ?? 0;
          return <li key={key}><span>{title}</span><b>{number(count)}</b>
            <div><i style={{ width: (count / (data.profiles || 1) * 100) + '%' }} /></div>
          </li>;
        })}
      </ul>
    </> : <p className="activity-empty">Waiting for the first signed-in page or highlight open.</p>}
  </section>;
}

function Report({ data }) {
  return <>
    <Metrics data={data} />
    <div className="activity-grid">
      <DailyChart daily={data.daily} />
      <PersonalPicks pregame={data.pregame} picks={data.picks} />
      <Matchups games={data.matchups} />
      <Reach data={data} />
    </div>
    <p className="activity-note">Cloud accounts only. Clearing history removes saved forecasts from these totals.
      Highlight opens count clicks, not completed views.</p>
  </>;
}

export default function AdminActivity({ authSession, onSignOut }) {
  const [days, setDays] = useState(7);
  const [revision, refresh] = useState(0);
  const [report, setReport] = useState(null);
  const cloud = authSession.cloud === true;
  useEffect(() => {
    if (!cloud) return;
    let active = true;
    loadActivity(days).then(data => {
      if (active) setReport({ data, days, revision });
    }).catch(error => {
      if (active) setReport({ denied: error?.code === '42501', days, revision });
    });
    return () => { active = false; };
  }, [cloud, days, revision]);

  const current = report?.days === days && report.revision === revision ? report : null;
  const data = current?.data;
  const reload = () => refresh(n => n + 1);
  const denied = !cloud || current?.denied;
  return <>
    <NavBar authSession={authSession} onSignOut={onSignOut} state={{ healthLabel: 'Admin' }} />
    <main className="activity">
      <header className="activity-toolbar">
        <div>
          <span className="activity-kicker">Admin dashboard</span>
          <h1>Fan activity</h1>
          {data && <p>{date(data.daily[0].day)} – {date(data.asOf)} · Updated {new Date(data.asOf).toISOString().slice(11, 16)} UTC</p>}
        </div>
        {!denied && <div className="activity-actions">
          <div role="group" aria-label="Activity period">
            {[7, 30].map(n => <button key={n} aria-pressed={days === n}
              onClick={() => setDays(n)}>{n} days</button>)}
          </div>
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
        : <Report key={days} data={data} />}
    </main>
  </>;
}
