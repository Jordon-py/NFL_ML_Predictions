import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { normalizeMatchup } from '../../utils/gameUtils';
import { isTeam, teamInfo, teamAccent } from '../../utils/teams';
import { TeamLogo } from '../TeamPicker';
import './WeekCarousel.css';

const interval = 7000;
const date = new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric' });
const clock = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit', timeZoneName: 'short' });

function kickoff(game) {
  return date.format(game.kickoff) + ' · ' + (game.timeTbd ? 'Time TBD' : clock.format(game.kickoff));
}

// Show the existing upcoming schedule while records load, even if the report service is offline.
function schedulePreview(schedule, now) {
  const games = [];
  const team = code => ({ code, record: null, injuries: null });
  for (const entry of schedule) {
    const { away_team: away, home_team: home } = normalizeMatchup(entry);
    const start = Date.parse(entry.kickoff);
    if (isTeam(away) && isTeam(home) && start > now && start - now < 7 * 86400000) {
      games.push({ id: away + '-' + home, away: team(away), home: team(home), kickoff: start });
    }
  }
  return { season: schedule[0]?.season, round: 'Week ' + schedule[0]?.week,
    games: games.sort((a, b) => a.kickoff - b.kickoff) };
}

function usePreview() {
  const [data, setData] = useState();
  const [visible, setVisible] = useState(!document.hidden);
  useEffect(() => {
    let controller;
    let timer;
    async function refresh() {
      controller?.abort();
      clearTimeout(timer);
      setVisible(!document.hidden);
      if (document.hidden) return;
      const request = new AbortController();
      controller = request;
      const { signal } = request;
      const timeout = setTimeout(() => request.abort(), 15000);
      try {
        const response = await fetch('/api/week-preview', { signal });
        if (!response.ok) throw Error('Preview unavailable');
        const next = await response.json();
        if (!Array.isArray(next.games)) throw Error('Invalid preview');
        if (!signal.aborted) setData(next);
      } catch {
        if (controller === request && !document.hidden) setData(null);
      } finally {
        clearTimeout(timeout);
        if (controller === request && !document.hidden) {
          timer = setTimeout(refresh, 10 * 60000);
        }
      }
    }
    refresh();
    document.addEventListener('visibilitychange', refresh);
    window.addEventListener('online', refresh);
    return () => {
      controller?.abort();
      controller = null;
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', refresh);
      window.removeEventListener('online', refresh);
    };
  }, []);
  return [data, visible];
}

function Status({ player }) {
  return <span className="week-status-pill" data-status={player.status}>
    {player.status === 'Injured Reserve' ? 'IR' : player.status}
  </span>;
}

function teamLabel({ code, record, injuries }) {
  const lead = injuries?.[0];
  const status = lead ? lead.name + ' ' + lead.status : injuries ? 'No recent flags' : 'Report unavailable';
  return [teamInfo(code).name, record, status].filter(Boolean).join(', ');
}

function Team({ team, side, loading }) {
  const { code, record, injuries } = team;
  const lead = injuries?.[0];
  return <span className={'week-side ' + side}>
    <span className="week-identity">
      <span className="week-lens" aria-hidden="true"><TeamLogo code={code} badge /></span>
      <span className="week-name">
        <strong>{teamInfo(code).name.split(' ').at(-1)}</strong>
        <span><b>{record?.replaceAll('-', '–') || '—'}</b> {side}</span>
      </span>
    </span>
    <span className="week-impact">
      {lead ? <>
        <span className="week-player">{lead.short}</span>
        <Status player={lead} />
        {injuries.length > 1 && <span className="week-more">+{injuries.length - 1}</span>}
      </> : <span>{loading ? 'Loading report…' : injuries ? 'No recent flags' : 'Report unavailable'}</span>}
    </span>
  </span>;
}

function Matchup({ game, loading }) {
  return <span className="week-matchup" style={{ '--away': teamAccent(game.away.code), '--home': teamAccent(game.home.code) }}>
    <span className="week-time"><span>{kickoff(game)}</span></span>
    <Team team={game.away} side="away" loading={loading} />
    <span className="week-at" aria-hidden="true">@</span>
    <Team team={game.home} side="home" loading={loading} />
    <span className="week-medical" aria-hidden="true">+</span>
  </span>;
}

function InjuryDialog({ game, updated, close }) {
  const ref = useRef(null);
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (dialog.showModal) dialog.showModal();
    else dialog.open = true;
    return () => dialog.close?.();
  }, []);
  return <dialog ref={ref} className="week-dialog" aria-labelledby="week-report-title"
    onCancel={event => { event.preventDefault(); close(); }}
    onClick={event => { if (event.target === ref.current) close(); }}>
    <div>
      <header>
        <div><h3 id="week-report-title">{game.away.code} at {game.home.code} · Injuries</h3>
          <small>{kickoff(game)}</small>
        </div>
        <button type="button" aria-label="Close injury report" onClick={close}>×</button>
      </header>
      {[game.away, game.home].map(team => <section key={team.code}>
        <h4><TeamLogo code={team.code} badge />{teamInfo(team.code).name} <span>{team.record}</span></h4>
        {team.injuries?.length ? <ul>
          {team.injuries.map(player => <li key={player.name + player.position}>
            <div><b>{player.name}</b> <small>{player.position}</small>
              <small>{[player.issue, date.format(player.date)].filter(Boolean).join(' · ')}</small>
            </div>
            <Status player={player} />
          </li>)}
        </ul> : <p>{team.injuries ? 'No recent injury designations listed.' : 'Injury report unavailable.'}</p>}
      </section>)}
      <footer><a href="https://www.espn.com/nfl/injuries" target="_blank" rel="noreferrer">ESPN injury report ↗</a>
        {updated && <span>Updated {date.format(updated)} · {clock.format(updated)}</span>}
        <span>Recent designations from the past seven days. Status can change before kickoff.</span>
      </footer>
    </div>
  </dialog>;
}

function Control({ label, path, click }) {
  return <button type="button" aria-label={label} title={label} onClick={click}>
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d={path} /></svg>
  </button>;
}

export function MatchupDeck({ games, round, updated, loading, visible = true }) {
  const pages = Math.ceil(games.length / 2);
  const [{ page, direction, previous }, setSlide] = useState({ page: 0, direction: 1, previous: null });
  const [paused, setPaused] = useState(() => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
  const [held, hold] = useState(false);
  const [focused, focus] = useState(false);
  const [selectedId, select] = useState(null);
  const selected = games.find(game => game.id === selectedId);
  const gesture = useRef(null);
  const swiped = useRef(false);
  const running = pages > 1 && visible && !paused && !held && !focused && !selected;
  const pair = index => games.length === 1 ? games : [games[index * 2], games[(index * 2 + 1) % games.length]];
  function turn(step) {
    if (pages > 1) setSlide(s => ({
      page: (s.page + step + pages) % pages, previous: s.page, direction: step,
    }));
  }
  useEffect(() => {
    if (!running) return;
    const timer = setTimeout(() => turn(1), interval);
    return () => clearTimeout(timer);
  }, [running, page, pages]);
  useEffect(() => {
    if (previous === null) return;
    const timer = setTimeout(() => setSlide(s => ({ ...s, previous: null })), 510);
    return () => clearTimeout(timer);
  }, [previous, page]);
  return <section className="week-deck" aria-label="Upcoming matchups" aria-roledescription="carousel"
    style={{ '--step': direction, '--duration': interval + 'ms' }}
    onKeyDown={event => {
      if (selected || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      turn(event.key === 'ArrowLeft' ? -1 : 1);
    }}>
    <header className="week-toolbar">
      <h2>Up next <span>{round}</span></h2>
      {pages > 1 && <>
        <div className="week-progress" aria-hidden="true">
          {Array.from({ length: pages }, (_, i) => <i key={i} data-current={i === page}>
            {page === i && running && <b />}
          </i>)}
        </div>
        <span className="week-count">{page + 1} / {pages}</span>
        <div className="week-controls">
          <Control label="Previous matchups" click={() => turn(-1)} path="M15 5l-7 7 7 7" />
          <Control label={paused ? 'Play carousel' : 'Pause carousel'} click={() => setPaused(!paused)}
            path={paused ? 'M7 5v14l11-7z' : 'M9 5v14M15 5v14'} />
          <Control label="Next matchups" click={() => turn(1)} path="M9 5l7 7-7 7" />
        </div>
      </>}
    </header>
    <div className="week-window" aria-live={running ? 'off' : 'polite'}
      onPointerDown={() => { swiped.current = false; }}
      onPointerEnter={e => { if (e.pointerType === 'mouse') hold(true); }}
      onPointerLeave={() => hold(false)}
      onFocus={e => focus(e.target.matches(':focus-visible'))} onBlur={() => focus(false)}
      onTouchStart={event => {
        swiped.current = false;
        gesture.current = event.touches.length === 1 ? event.touches[0] : null;
        hold(true);
      }}
      onTouchCancel={() => { gesture.current = null; hold(false); }}
      onTouchEnd={event => {
        hold(false);
        const start = gesture.current;
        gesture.current = null;
        if (!start || pages < 2) return;
        const dx = event.changedTouches[0].clientX - start.clientX;
        const dy = event.changedTouches[0].clientY - start.clientY;
        if (Math.abs(dx) > Math.max(42, 1.5 * Math.abs(dy))) {
          swiped.current = true;
          turn(dx < 0 ? 1 : -1);
        }
      }}>
      <div className="week-pair">
        {pair(page).map((game, slot) => (
          <button type="button" className="week-game" key={slot} aria-haspopup="dialog"
            aria-label={teamLabel(game.away) + ' at ' + teamLabel(game.home) + ', ' + kickoff(game) + '. Open injury report'}
            onClick={event => { if (!swiped.current || !event.detail) select(game.id); swiped.current = false; }}>
            <span key={game.id} className={previous === null ? 'week-face' : 'week-face entering'}>
              <Matchup game={game} loading={loading} />
            </span>
          </button>
        ))}
      </div>
      {previous !== null && <div className="week-pair exiting" aria-hidden="true" key={page}>
        {pair(previous).map(game => <span key={game.id}><Matchup game={game} loading={loading} /></span>)}
      </div>}
    </div>
    {selected && <InjuryDialog game={selected} updated={updated} close={() => select(null)} />}
  </section>;
}

export default function WeekCarousel({ schedule }) {
  const [data, visible] = usePreview();
  const [now, setNow] = useState(Date.now);
  const source = data ?? schedulePreview(schedule, now);
  const games = source.games.filter(g => g.kickoff > now && isTeam(g.home.code) && isTeam(g.away.code));
  const next = games[0]?.kickoff;
  useEffect(() => {
    if (!visible) return;
    setNow(Date.now());
    if (!next) return;
    const timer = setTimeout(() => setNow(Date.now()), Math.min(2147483647, Math.max(0, next - Date.now())));
    return () => clearTimeout(timer);
  }, [next, visible]);
  if (!games.length) return null;
  return <MatchupDeck games={games} round={source.round} updated={source.updated}
    key={[source.season, source.round, ...games.map(g => g.id)].join('/')}
    visible={visible} loading={data === undefined} />;
}
