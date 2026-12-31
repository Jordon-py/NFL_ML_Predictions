import React, { useEffect, useState } from 'react';
import { useFeatureReach } from '../FeatureReach';
import { getMatchupHighlights } from '../../api/client.js';
import { getGameSeason, getGameWeek, normalizeTeamCode } from '../../utils/gameUtils.js';
import { teamName } from '../../utils/matchupDisplay.js';
import styles from './MatchupHighlights.module.css';

const officialChannel = 'https://www.youtube.com/@NFL/search';
const videoId = /^[A-Za-z0-9_-]{11}$/;
function HighlightsPanel({ match }) {
  const [result, setResult] = useState({ loading: false, videos: null });
  const report = useFeatureReach();
  const opened = () => report('highlights');
  const [playing, setPlaying] = useState(null);
  const { season, week, away_team, home_team } = match;
  const search = new URLSearchParams({
    query: `${teamName(away_team)} vs ${teamName(home_team)} Game Highlights ${season} NFL Season Week ${week}`,
  });
  const fallback = `${officialChannel}?${search}`;

  useEffect(() => {
    let controller;
    let disposed = false;
    const refresh = () => {
    if (disposed || document.hidden || (controller && !controller.signal.aborted)) return;
    controller = new AbortController();
    const signal = controller.signal;
    setResult(previous => ({ ...previous, loading: true }));
    getMatchupHighlights(match, signal).then(data => {
      if (signal.aborted) return;
      const same = data?.season === season && data?.week === week
        && data?.away_team === away_team && data?.home_team === home_team;
      setResult({ loading: false, videos: same && Array.isArray(data.videos)
        ? data.videos.filter(v => videoId.test(v?.video_id || '') && typeof v.title === 'string').slice(0, 1) : [] });
    }).catch(() => {
      if (!signal.aborted) setResult(previous => ({ loading: false, videos: previous.videos ?? [] }));
    }).finally(() => { controller = undefined; });
    };
    refresh();
    const timer = setInterval(refresh, 5 * 60 * 1000);
    document.addEventListener('visibilitychange', refresh);
    return () => { disposed = true; clearInterval(timer); controller?.abort(); document.removeEventListener('visibilitychange', refresh); };
  }, [season, week, away_team, home_team]);

  return (
    <section className={styles.highlights} aria-label="Official game highlights">
      <div className={styles.heading}><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="4" width="20" height="16" rx="5"/><path d="m10 8 6 4-6 4z"/></svg>
        <span>Game highlights <small>Official NFL</small></span>
      </div>
      <div className={styles.content}>
        {result.loading && <p role="status">Checking for the official recap…</p>}
        {result.videos?.map(video => (
          <div key={video.video_id} className={styles.video}>
            {playing === video.video_id && video.embeddable === true ? (
              <iframe src={`https://www.youtube-nocookie.com/embed/${video.video_id}`}
                title={video.title} allow="autoplay; encrypted-media; picture-in-picture; fullscreen"
                referrerPolicy="strict-origin-when-cross-origin" allowFullScreen />
            ) : video.embeddable === true ? (
              <button className={styles.play} type="button" onClick={() => { opened(); setPlaying(video.video_id); }}
                aria-label={`Play ${video.title}`}>
                <img alt="" src={`https://i.ytimg.com/vi/${video.video_id}/hqdefault.jpg`} loading="lazy"/>
                <span aria-hidden="true">▶</span>
              </button>
            ) : <a onClick={opened} href={`https://www.youtube.com/watch?v=${video.video_id}`} target="_blank" rel="noopener noreferrer" aria-label={`Watch ${video.title}`}><img className={styles.thumbnail} alt="" src={`https://i.ytimg.com/vi/${video.video_id}/hqdefault.jpg`} loading="lazy"/></a>}
            <p>{video.title}</p>
            <a onClick={opened} href={`https://www.youtube.com/watch?v=${video.video_id}`} target="_blank" rel="noopener noreferrer">
              Watch on YouTube ↗
            </a>
          </div>
        ))}
        {!result.loading && !result.videos?.length && <p>No verified recap in the current catalog. Browse the NFL channel for this matchup.</p>}
        {!result.videos?.length && <a href={fallback} target="_blank" rel="noopener noreferrer">Find official highlights ↗</a>}
      </div>
    </section>
  );
}

export default function MatchupHighlights({ matchup, final }) {
  if (!final) return null;
  const season = getGameSeason(matchup);
  const week = getGameWeek(matchup);
  const away_team = normalizeTeamCode(matchup.away_team);
  const home_team = normalizeTeamCode(matchup.home_team);
  if (!season || !week || !away_team || !home_team) return null;
  const match = { season, week, away_team, home_team };
  return <HighlightsPanel key={`${season}-${week}-${away_team}-${home_team}`} match={match} />;
}
