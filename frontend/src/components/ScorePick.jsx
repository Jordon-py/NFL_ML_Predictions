import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Link } from 'react-router-dom';
import { buildMatchupKey } from '../utils/gameUtils';
import { canPick, hasPick } from '../utils/personalScores';
import { showScore, teamName } from '../utils/matchupDisplay';
import './ScorePick.css';

const REVEAL_SECONDS = 12;

function ScoreField({ code, value, onChange, logo, side }) {
  return (
    <label className="score-field">
      <span>
        {logo && <img alt="" src={logo} onError={e => { e.currentTarget.hidden = true; }} />}
        {code}
      </span>
      <input aria-label={teamName(code) + ' score'} inputMode="numeric" autoComplete="off"
        placeholder="–" value={value} enterKeyHint={side === 'away' ? 'next' : 'done'}
        onFocus={event => event.target.select()} onChange={event => onChange(event.target.value)} />
    </label>
  );
}

function ScoreDialog({ game, onSave, close, blind }) {
  const ref = useRef(null);
  const [away, setAway] = useState(String(game.pick_away ?? ''));
  const [home, setHome] = useState(String(game.pick_home ?? ''));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const editing = hasPick(game);
  const [idleReveal, setIdleReveal] = useState(false);
  const hidden = blind && !idleReveal;
  // Only an empty draft can time out. Never submit, close, or change either field.
  useEffect(() => {
    if (!hidden || away || home || busy || error) return;
    const timer = setTimeout(() => setIdleReveal(true), REVEAL_SECONDS * 1000);
    return () => clearTimeout(timer);
  }, [hidden, away, home, busy, error]);
  const valid = [away, home].every(input => /^\d{1,3}$/.test(input));
  const difference = Number(away) - Number(home);
  const verdict = difference === 0 ? 'Tie game' :
    (difference > 0 ? game.away_team : game.home_team) + ' by ' + Math.abs(difference);

  useLayoutEffect(() => {
    const dialog = ref.current;
    if (dialog.showModal) dialog.showModal();
    else dialog.open = true;
    dialog.querySelector('input').focus({ preventScroll: true });
    return () => dialog.close?.();
  }, []);

  async function submit(event) {
    event.preventDefault();
    if (busy) return;
    if (!valid) return setError('Enter both scores as whole numbers from 0 to 999.');
    if (!canPick(game)) return setError('Picks closed at kickoff.');
    const scores = { pick_away: Number(away), pick_home: Number(home) };
    setBusy(true);
    try {
      const result = await onSave(game, scores);
      if (result.ok) close(scores);
      else setError(result.message || 'Pick not saved. Try again.');
    } catch {
      setError('Pick not saved. Check your connection and try again.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog className="score-dialog" ref={ref} aria-labelledby="pick-title" aria-describedby="pick-help"
      onClick={e => { if (e.target === e.currentTarget && !away && !home && !busy) close(); }}
      onCancel={e => { e.preventDefault(); if (!busy) close(); }}>
      <form onSubmit={submit} onChange={() => setError('')}
        onKeyDown={event => {
          if (event.key === 'Enter' && event.target === ref.current.querySelector('input')) {
            event.preventDefault();
            ref.current.querySelectorAll('input')[1].focus();
          }
        }}>
        <div className="pick-eyebrow">Week {game.week} &nbsp; / &nbsp; {game.away_team} at {game.home_team}</div>
        <h2 id="pick-title">{editing ? 'Edit your pick' : 'What’s your call?'}</h2>
        <p className="pick-model" aria-live="polite" aria-atomic="true">
          Model prediction <strong aria-hidden={hidden || undefined}>
            {hidden ? '•• – ••' : `${game.away_team} ${showScore(game.away_score)} – ${showScore(game.home_score)} ${game.home_team}`}
          </strong>
        </p>
        <div className="pick-fields">
          <ScoreField side="away" code={game.away_team} logo={game.away_logo} value={away} onChange={setAway} />
          <span aria-hidden="true">–</span>
          <ScoreField side="home" code={game.home_team} logo={game.home_logo} value={home} onChange={setHome} />
        </div>
        <div className="pick-call" aria-live="polite">{valid
          ? verdict + ' · ' + (Number(away) + Number(home)) + ' total points'
          : 'Enter your final score'}</div>
        <p id="pick-help">{!hidden ? 'Optional · Edit in History until kickoff.'
          : away || home || error ? 'Save or skip to reveal the prediction.'
          : `Save or skip to reveal, or wait ${REVEAL_SECONDS} seconds.`}</p>
        {error && <p role="alert">{error}</p>}
        <div className="pick-actions">
          <button type="button" disabled={busy} onClick={() => close()}>{editing ? 'Cancel' : 'Skip'}</button>
          <button type="submit" disabled={busy}>{busy ? 'Saving…' : editing ? 'Update pick' : 'Save pick'}</button>
        </div>
      </form>
    </dialog>
  );
}

// Multiple individual requests can finish together. Never replace a half-entered score.
export function useScorePrompt(save, inHistory = false) {
  const [queue, setQueue] = useState([]);
  const [notice, setNotice] = useState('');
  const game = queue[0];
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(''), 4000);
    return () => clearTimeout(timer);
  }, [notice]);
  function offer(row) {
    if (!save || !canPick(row)) return;
    setNotice('');
    setQueue(list => list.some(x => buildMatchupKey(x) === buildMatchupKey(row)) ? list : [...list, row]);
  }
  function close(scores) {
    if (scores && !inHistory) setNotice('Saved · ' + game.away_team + ' ' + scores.pick_away + ' – ' + scores.pick_home + ' ' + game.home_team);
    setQueue(list => list.slice(1));
  }
  // Scope the mask to new forecasts, including any waiting behind the open dialog.
  const concealed = new Set(inHistory ? [] : queue.filter(row => !hasPick(row)).map(buildMatchupKey));
  return [offer, game || notice ? createPortal(game
    ? <ScoreDialog key={buildMatchupKey(game)} game={game} onSave={save} close={close}
        blind={concealed.has(buildMatchupKey(game))} />
    : <div role="status" className="pick-notice">{notice}{!inHistory && <Link to="/history">History →</Link>}</div>,
  document.body) : null, concealed];
}
