import React from 'react';
import { showScore } from '../../utils/matchupDisplay.js';
import ForecastNotes from './ForecastNotes.jsx';
import { MatchupInsights, Prism } from '../../intelligence/MatchupInsights.jsx';
import { evidence } from '../../intelligence/insights.js';
import styles from './Card.module.css';

// Keep the score margin consistent with the displayed points. Win probabilities
// are a separate model output and may favor the other side in a close game.
function ScoreSummary({ awayTeam, homeTeam, awayScore, homeScore }) {
  const away = showScore(awayScore);
  const home = showScore(homeScore);
  const margin = Math.abs(away - home);
  const edge = margin ? `${away > home ? awayTeam : homeTeam} by ${margin}` : 'Even score';

  return (
    <div className={styles.readout} role="group" aria-label="Projected score margin and total">
      <strong>{edge}</strong>
      <span> Total <b>{away + home} pts</b></span>
    </div>
  );
}

// One focusable control survives request, retry and result. Bulk actions never take focus.
export default function ForecastActions({ matchup, prediction, forecast, showingScore, concealed, loading, error, kickoffHasPassed, onClick, onReset, onPreview }) {
  const [expanded, setExpanded] = React.useState(false);
  const [requested, setRequested] = React.useState(false);
  const panelId = React.useId();
  const action = React.useRef(null);
  const ready = forecast.hasPrediction && !error && !concealed;
  const open = ready && expanded;
  const hasBothScores = Number.isFinite(forecast.awayScore) && Number.isFinite(forecast.homeScore);
  const canPreview = onPreview && !kickoffHasPassed && !concealed && !loading && Date.parse(matchup.kickoff) > Date.now();

  // Opening the dialog moved focus off this button. Announce the result on return.
  React.useEffect(() => {
    if (concealed) setRequested(true);
  }, [concealed]);

  function collapse() {
    setExpanded(false);
    action.current?.focus({ preventScroll: true });
  }

  function activate() {
    if (loading || concealed) return;
    if (ready) setExpanded(!open);
    else {
      setRequested(true);
      onClick?.();
    }
  }

  const actionLabel = concealed ? 'Prediction hidden' : loading ? 'Calculating forecast…' : error ? 'Try again'
    : kickoffHasPassed ? 'Run historical forecast' : 'Generate prediction';

  return (
    <footer className={`${styles.gameCardFooter} game-card__footer`}
      onKeyDown={(event) => {
        if (open && event.key === 'Escape') collapse();
      }}>
      {/* Only announce the requested card, never every result of a bulk action. */}
      <span role="status" className={styles.srOnly}>
        {requested && (loading ? 'Calculating forecast…' : ready && (
          hasBothScores
            ? `Projected ${matchup.away_team} ${showScore(forecast.awayScore)}, ${matchup.home_team} ${showScore(forecast.homeScore)}.`
            : 'Forecast ready.'
        ))}
      </span>
      {error && (
        <div className={styles.errorPanel} role="alert">
          <strong>Prediction unavailable</strong>
          <span>{error}</span>
        </div>
      )}
      {!ready && kickoffHasPassed && <p className={styles.hint}>A forecast run now is not a pregame prediction.</p>}
      {ready && prediction.saveError && (
        <div className={styles.errorPanel} role="alert">
          {prediction.saveError}
          <button type="button" className={styles.textButton} onClick={onClick} disabled={loading}>Retry save</button>
        </div>
      )}
      <div className={styles.actionRow} data-ready={ready}>
        {ready && hasBothScores && showingScore && (
          <div className={styles.comparison} aria-label="Model projection" role="group">
            <span>Projected</span>
            <strong>{matchup.away_team} {showScore(forecast.awayScore)} · {matchup.home_team} {showScore(forecast.homeScore)}</strong>
          </div>
        )}
        {ready && hasBothScores && !showingScore && (
          <ScoreSummary awayTeam={matchup.away_team} homeTeam={matchup.home_team}
            awayScore={forecast.awayScore} homeScore={forecast.homeScore} />
        )}
        <button type="button" ref={action}
          className={ready ? styles.disclosure : styles.predictButton}
          onClick={activate} onBlur={() => setRequested(false)}
          disabled={!ready && typeof onClick !== 'function'}
          aria-disabled={loading || concealed || undefined}
          aria-expanded={ready ? open : undefined}
          aria-controls={ready ? panelId : undefined}>
          {ready ? (
            <>
              Details
              <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m5 8 5 5 5-5" /></svg>
            </>
          ) : (
            <>
              {loading ? <span className={styles.spinner} aria-hidden="true" /> : (
                <svg aria-hidden="true" viewBox="0 0 20 20">
                  <path d="M3 15v-3m5 3V7m5 8V4m4 11v-5" />
                </svg>
              )}
              {actionLabel}
            </>
          )}
        </button>
        {!ready && canPreview && <button type="button" className={styles.peek} onClick={() => onPreview(matchup)}
          aria-label={'Preview ' + matchup.away_team + ' at ' + matchup.home_team + ' without saving'}
          title="Preview without saving"><Prism /></button>}
      </div>
      {ready && (
        <div id={panelId} hidden={!open} className={styles.details}>
          {showingScore && hasBothScores && (
            <ScoreSummary awayTeam={matchup.away_team} homeTeam={matchup.home_team}
              awayScore={forecast.awayScore} homeScore={forecast.homeScore} />
          )}
          {open && hasBothScores && <MatchupInsights game={{
            ...evidence(prediction), away: matchup.away_team, home: matchup.home_team,
            away_score: forecast.awayScore, home_score: forecast.homeScore,
            home_win_probability: prediction.home_win_probability, as_of: prediction.generated_at ?? prediction.ts,
          }} />}
          <ForecastNotes key={prediction.ts ?? prediction.timestamp ?? prediction.game_id}
            matchup={matchup} prediction={prediction} />
          {open && canPreview && !prediction.saveError && prediction.kind !== 'replay' &&
            <button className={styles.textButton} type="button" onClick={() => onPreview(matchup)}>
              Compare with current forecast
            </button>}
          {typeof onReset === 'function' && (
            <button type="button" className={styles.textButton} disabled={loading}
              onClick={() => { collapse(); onReset(matchup); }}>
              Reset prediction
            </button>
          )}
        </div>
      )}
    </footer>
  );
}
