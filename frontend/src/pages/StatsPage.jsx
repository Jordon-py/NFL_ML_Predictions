import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import NavBar from '../components/NavBar/NavBar.jsx';
import { getHealthStatus, getModelStatus, getNextWeekSchedule } from '../api/client.js';
import { buildMatchupKey, getGameWeek } from '../utils/gameUtils.js';
import { getDashboardDestination } from '../utils/slateLinks.js';
import styles from './StatsPage.module.css';

const kickoffFormat = new Intl.DateTimeFormat(undefined, {
  weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  timeZoneName: 'short',
});

function kickoffTime(game) {
  const time = Date.parse(game.kickoff ?? '');
  return Number.isFinite(time) ? time : null;
}

export default function StatsPage({ authSession, onSignOut, history = [], summary, historyStatus, refreshHistory }) {
  const [request, setRequest] = useState(0);
  const [health, setHealth] = useState(null);
  const [model, setModel] = useState(null);
  const [schedule, setSchedule] = useState({ status: 'loading', games: [] });

  useEffect(() => {
    let active = true;
    getHealthStatus().then(
      (result) => { if (active) setHealth(result ?? { status: 'unknown' }); },
      () => { if (active) setHealth({ status: 'unknown' }); },
    );
    getModelStatus().then(
      (result) => { if (active) setModel(result?.provenance || {}); },
      () => { if (active) setModel({}); },
    );
    getNextWeekSchedule().then(
      (games) => { if (active) setSchedule({ status: 'ready', games }); },
      () => { if (active) setSchedule({ status: 'error', games: [] }); },
    );
    return () => { active = false; };
  }, [request]);

  const refresh = () => {
    refreshHistory?.();
    setHealth(null);
    setModel(null);
    setSchedule({ status: 'loading', games: [] });
    setRequest((value) => value + 1);
  };

  const serviceLabel = !health ? 'Checking…' : health.status === 'healthy' ? 'Ready'
    : health.status === 'unhealthy' ? 'Unavailable' : 'Could not verify';
  const trainedAt = model?.trained_at ? Date.parse(model.trained_at) : NaN;
  const trainedLabel = Number.isFinite(trainedAt)
    ? new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeZone: 'UTC' }).format(trainedAt)
    : null;
  const upcoming = [...schedule.games].sort((a, b) =>
    (kickoffTime(a) ?? Number.MAX_SAFE_INTEGER) - (kickoffTime(b) ?? Number.MAX_SAFE_INTEGER),
  ).slice(0, 5);
  const next = upcoming[0];
  const week = next && getGameWeek(next);
  const slate = next && getDashboardDestination(`/app?season=${next.season}&week=${week}`);

  return (
    <>
      <NavBar authSession={authSession} onSignOut={onSignOut}
        state={{ health, healthLabel: `Service: ${serviceLabel}` }} />
      <main className={styles.overview}>
        <header className={styles.header}>
          <div>
            <h1>Overview</h1>
            <p>Check forecast availability and see what’s coming up.</p>
          </div>
          <button type="button" className={styles.action} onClick={refresh}
            disabled={!health && schedule.status === 'loading'}>Refresh overview</button>
        </header>
        <section className={`${styles.panel} ${styles.personal}`} aria-label="Your season">
          <h2>Your forecasts</h2>
          {historyStatus === 'error' ? <p role="alert">History unavailable. Refresh to try again.</p>
            : !summary || historyStatus === 'loading' ? <p>Loading history…</p> : <>
              <dl className={styles.totals}>
                <div><dt>Saved</dt><dd>{summary.total_predictions}</dd></div>
                <div><dt>Pending</dt><dd>{summary.pending}</dd></div>
                <div><dt>Win rate</dt><dd>{summary.win_rate == null ? '—' : Math.round(100 * summary.win_rate) + '%'}</dd></div>
              </dl>
              <p>{summary.graded ?? 0} graded pregame picks · {summary.ties ?? 0} ties. Ties and replays don’t count toward win rate.</p>
              {history.length ? <ul className={styles.games}>
                {history.slice(0,3).map(row => <li key={row.game_id + row.kind}>
                  <Link to={`/app?season=${row.season}&week=${row.week}`}>{row.away_team} @ {row.home_team} · Week {row.week}</Link>
                  <span>{row.kind === 'replay' ? 'Replay' : 'Pregame'} · {row.away_score} – {row.home_score}</span>
                </li>)}
              </ul> : <p>Generate your first prediction to start tracking results.</p>}
            </>}
          <Link to="/history">Review saved predictions →</Link>
        </section>
        <section className={styles.panel} aria-labelledby="service-status-heading">
          <h2 id="service-status-heading">Forecast service</h2>
          <p role="status">{serviceLabel}</p>
          {model === null ? <p>Checking model details…</p> :
            <p>{model.bundle_version ? `Model ${model.bundle_version}` : 'Model version unavailable'}
              {trainedLabel ? ` · Trained ${trainedLabel} (UTC)` : ' · Training date unavailable'}</p>}
          <p>Ready means forecasts can run. It does not measure prediction accuracy.</p>
        </section>
        <section className={styles.panel} aria-labelledby="upcoming-games-heading" aria-busy={schedule.status === 'loading'}>
          <h2 id="upcoming-games-heading">Upcoming games</h2>
          {schedule.status === 'loading' ? <p role="status">Loading schedule…</p>
            : schedule.status === 'error' ? <p role="status">Couldn’t load the schedule. Select Refresh overview to try again.</p>
              : !upcoming.length ? <p>No upcoming games are listed yet.</p> : (
                <ul className={styles.games}>
                  {upcoming.map((game) => {
                    const kickoff = kickoffTime(game);
                    return (
                      <li key={buildMatchupKey(game)}>
                        <strong>{game.away_abbr || game.away_team} @ {game.home_abbr || game.home_team}</strong>
                        <span>{kickoff != null ? kickoffFormat.format(kickoff) : 'Kickoff TBD'}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
          <Link to={slate || '/app'}>Open {slate && slate !== '/app' ? `Week ${week}` : 'predictions'}</Link>
        </section>

      </main>
    </>
  );
}
