import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { predictGame } from '../api/client.js';
import ForecastNotes from '../components/Card/ForecastNotes.jsx';
import IntelligenceLink from '../components/IntelligenceLink.jsx';
import { TeamLogo } from '../components/TeamPicker.jsx';
import { buildMatchupKey, buildPredictPayload } from '../utils/gameUtils.js';
import { teamAccent } from '../utils/teams.js';
import { MatchupInsights, Prism } from './MatchupInsights.jsx';
import ForecastBalance from './ForecastBalance.jsx';
import { evidence, fixtureId } from './insights.js';
import './preview.css';

export default function IntelligencePreview({ matchup, onClose, weekly, earlier }) {
  const dialog = useRef(null);
  const [preview, setPreview] = useState();
  const [revision, retry] = useState(0);
  const [closed, setClosed] = useState(false);
  const { away_team: away, home_team: home, season, week, kickoff } = matchup;
  useLayoutEffect(() => {
    const node = dialog.current;
    const trigger = document.activeElement;
    if (node.showModal) node.showModal();
    else node.open = true;
    node.querySelector('button').focus({ preventScroll: true });
    return () => {
      node.close?.();
      trigger?.focus?.({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    let current = true;
    const start = Date.parse(kickoff);
    if (!(start > Date.now())) { setClosed(true); return; }
    function watch() {
      if (start <= Date.now()) setClosed(true);
      else timer = setTimeout(watch, Math.min(start - Date.now(), 2147483647));
    }
    let timer;
    watch();
    const payload = buildPredictPayload({ away_team: away, home_team: home, season, week });
    predictGame(payload, null, { local: true }).then(result => {
      if (buildMatchupKey(result) !== buildMatchupKey(payload) || fixtureId(result) !== fixtureId(payload)
        || ![result.away_score, result.home_score, result.home_win_probability].every(Number.isFinite)
        || result.home_score < 0 || result.away_score < 0 || result.home_win_probability < 0 || result.home_win_probability > 1) throw Error('Incomplete preview');
      if (current && Date.now() < start) setPreview(result);
    }).catch(() => { if (current) setPreview(null); });
    return () => { current = false; clearTimeout(timer); };
  }, [season, week, away, home, kickoff, revision]);

  const sides = [away, home];
  const game = preview && { ...preview, ...evidence(preview), away, home, as_of: preview.generated_at };
  const baseline = weekly ?? (earlier && { ...earlier, ...evidence(earlier) });
  function refresh() {
    setPreview(undefined);
    retry(x => x + 1);
  }
  return createPortal(<dialog ref={dialog} aria-labelledby="intel-title" className="intel-preview"
    style={{ '--away-color': teamAccent(away), '--home-color': teamAccent(home) }}
    onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.target === dialog.current) onClose(); }}>
    <div className="intel-glass intel-modal">
      <div className="intel-heading">
        <h2 id="intel-title"><Prism />{away} at {home} · Preview</h2>
        <button type="button" aria-label="Close preview" onClick={onClose}><Prism kind="closeDialog" /></button>
      </div>
      {closed ? <p role="status">Kickoff has passed. This preview has closed.</p>
        : preview === undefined ? <p role="status">Reading the Week {week} preview…</p>
        : !preview ? <p role="alert">No matching forecast available.
          <button type="button" onClick={refresh}>Try again</button>
        </p> : <>
          <div className="intel-score">
            {sides.map((code, i) => <div key={code}>
              <TeamLogo code={code} badge />
              <strong>{(i ? preview.home_score : preview.away_score).toFixed(1)}</strong>
            </div>)}
          </div>
          <ForecastBalance game={game} earlier={baseline} label={weekly ? 'the weekly brief' : 'your earlier forecast'} />
          <MatchupInsights game={game} />
          <ForecastNotes prediction={preview} matchup={matchup} onRefresh={refresh} />
        </>}
      <div className="intel-meta"><span>Week {week} · No picks changed</span>
        <IntelligenceLink compact season={season} week={week} team={away} />
      </div>
    </div>
  </dialog>, document.body);
}
