import { useEffect, useMemo, useState } from 'react';
import { getWeekForecasts, getWeeklyTake } from '../api/client.js';
import { normalizeMatchup } from '../utils/gameUtils.js';
import { BriefStrip, Prism } from './MatchupInsights.jsx';
import CoachPrompt from './CoachPrompt.jsx';
import { gamePreview, weeklyBrief } from './insights.js';
import './preview.css';

function CoachTake({ season, week, games }) {
  const [take, setTake] = useState({ pending: true });
  useEffect(() => {
    let current = true;
    getWeeklyTake(season, week).then(answer => {
      const { slate, favorites, reply, used_llm } = answer;
      if (!used_llm && answer.error_code === 'usage_required') {
        if (current) setTake({ error: true, quota: true });
        return;
      }
      // An older API may include completed games. Reject different or revised slates.
      const complete = Array.isArray(favorites) && favorites.length === games.length &&
        games.every(g => {
          const fresh = gamePreview({ ...g, home_team: g.home, away_team: g.away }, favorites);
          return fresh && fresh.model === g.model && fresh.favorite === g.favorite && fresh.win_probability === g.win_probability
            && fresh.home_score === g.home_score && fresh.away_score === g.away_score;
        });
      if (!used_llm || !reply?.trim() || !complete || slate?.season !== season || slate.week !== week) {
        throw Error('No aligned commentary');
      }
      if (current) setTake({ text: reply.trim() });
    }).catch(() => {
      if (current) setTake({ error: true });
    });
    return () => { current = false; };
  }, [season, week, games]);
  return <div className="intel-coach">
    <div role="status">{take.pending ? 'Reading the upcoming games…' : take.error
      ? take.quota ? 'AI commentary is unavailable. You can still explore the weekly brief.'
        : 'No AI take is available for these exact forecasts. Refresh the brief to try again.'
      : <><b>AI Coach</b> {take.text}</>}</div>
    {take.error && <CoachPrompt season={season} week={week} />}
  </div>;
}

export default function WeekBrief({ season, week, schedule, onPreview, concealed }) {
  const [now, setNow] = useState(Date.now);
  const [revision, refresh] = useState(0);
  const [data, setData] = useState({ pending: true });
  const [coach, showCoach] = useState(false);
  const upcoming = useMemo(() => schedule.map(normalizeMatchup).filter(g =>
    g.season === season && g.week === week && Date.parse(g.kickoff) > now
  ).sort((a, b) => Date.parse(a.kickoff) - Date.parse(b.kickoff)), [schedule, season, week, now]);
  const next = upcoming[0]?.kickoff;
  const games = useMemo(() => data.favorites
    ? upcoming.map(game => gamePreview(game, data.favorites)).filter(Boolean) : [], [upcoming, data.favorites]);

  useEffect(() => {
    if (!next) return;
    const start = Date.parse(next);
    const update = () => {
      if (Date.now() >= start) { showCoach(false); setNow(Date.now()); }
    };
    const timer = setTimeout(() => {
      if (Date.now() >= start) update();
      else setNow(Date.now()); // Reschedule kickoffs beyond the browser timer limit.
    }, Math.min(Math.max(0, start - Date.now()), 2147483647));
    document.addEventListener('visibilitychange', update);
    return () => { clearTimeout(timer); document.removeEventListener('visibilitychange', update); };
  }, [next, now]);

  const hasGames = !!next;
  useEffect(() => {
    if (!hasGames) return;
    let current = true;
    getWeekForecasts(season, week).then(result => {
      if (result?.slate?.season !== season || result.slate.week !== week || !Array.isArray(result.favorites)) {
        throw Error('Wrong slate');
      }
      if (current) setData(old => ({ favorites: result.favorites, previous: old.previous, asOf: new Date().toISOString() }));
    }).catch(() => {
      if (current) setData(old => ({ previous: old.previous }));
    });
    return () => { current = false; };
  }, [season, week, hasGames, revision]);

  function reload() {
    showCoach(false);
    setData({ pending: true, previous: games.length ? games : data.previous });
    refresh(value => value + 1);
  }

  if (!hasGames || concealed) return null;
  const highlights = weeklyBrief(games, data.previous);
  if (!highlights.length) return <div className="dashboard__brief intel-message" role="status">
    {data.pending ? 'Reading weekly forecasts…' : <>Weekly brief unavailable.
      <button type="button" onClick={reload}>Retry brief</button></>}
  </div>;
  return <div className="dashboard__brief">
    <BriefStrip count={games.length} missing={upcoming.length - games.length} highlights={highlights}
      onGame={id => {
        const row = games.find(g => g.game_id === id);
        const game = upcoming.find(g => g.away_team === row.away && g.home_team === row.home);
        if (game && Date.parse(game.kickoff) > Date.now()) onPreview(game, { ...row, as_of: data.asOf });
      }}>
      <button className="intel-ai" type="button" aria-expanded={coach} onClick={() => showCoach(!coach)}>
        {coach ? 'Hide AI' : 'AI take'}
      </button>
      <button type="button" aria-label="Refresh weekly brief" onClick={reload}><Prism kind="reload" /></button>
    </BriefStrip>
    {coach && <CoachTake games={games} season={season} week={week} />}
  </div>;
}
