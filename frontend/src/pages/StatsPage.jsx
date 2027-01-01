import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import IntelligenceLink from '../components/IntelligenceLink.jsx';
import NavBar from '../components/NavBar/NavBar.jsx';
import { buildHistorySummaryFromEntries, getCompletedScores, getHealthStatus, getModelStatus, getNextWeekSchedule } from '../api/client.js';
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

export default function StatsPage({ authSession, onSignOut }) {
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

  const picks = authSession?.user?.history;
  const seasons = [...new Set(picks?.map(p => p.season))].sort().join(',');
  const applyResults = authSession?.applyResults;
  const [scoreIssue, setScoreIssue] = useState(false);
  useEffect(() => {
    if (!seasons || !applyResults) return;
    let current = true;
    Promise.allSettled(seasons.split(',').map(getCompletedScores)).then(results => {
      if (!current) return;
      const reply = applyResults(results.flatMap(r => Array.isArray(r.value) ? r.value : []));
      setScoreIssue(!reply.ok || results.some(r => !Array.isArray(r.value)));
    });
    return () => { current = false; };
  }, [seasons, applyResults, request]);
  const personal = Array.isArray(picks) ? buildHistorySummaryFromEntries(picks) : null;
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
        <section className={styles.panel} aria-labelledby="service-status-heading">
          <h2 id="service-status-heading">Forecast service</h2>
          <p role="status">{serviceLabel}</p>
          {model === null ? <p>Checking model details…</p> :
            <p>{model.bundle_version ? `Model ${model.bundle_version}` : 'Model version unavailable'}
              {trainedLabel ? ` · Trained ${trainedLabel} (UTC)` : ' · Training date unavailable'}</p>}
          <p>Ready means forecasts can run. It does not measure prediction accuracy.</p>
          <IntelligenceLink />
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
        {personal && <section className={styles.personal}>
          <h2>Your forecasts</h2>
          {scoreIssue && <p role="status">Some final scores could not refresh.</p>}
          <p>{picks.length} saved · {picks.length - personal.resolved_games} awaiting results</p>
          <p>{personal.win_rate == null ? 'No graded results yet' :
            Math.round(personal.win_rate * 100) + '% winner accuracy'}</p>
        </section>}
        <Link to="/history">Review saved predictions</Link>
      </main>
    </>
  );
}
