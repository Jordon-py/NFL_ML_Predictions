// ==========================================
// File: frontend/src/components/Card/Card.jsx
// Role: React component for UI rendering.
// Input Data: Props (data and callbacks).
// Output Data: JSX markup.
// Dependencies: react, ./Card.module.css
// Notes: Presentation-focused component.
// ==========================================

// File: frontend/src/components/Card/Card.jsx
// Purpose: Presentational card for a single NFL matchup with probabilities
//          and optional score / model details. Used inside TeamGrid as the
//          main "game tile" for each matchup.
//
// Interacts With:
//   - TeamGrid (parent grid layout).
//   - Parent container (provides `matchup` + `prediction` data).
//   - Backend /predict responses (home/away win probabilities, scores).

import React from 'react';
import styles from './Card.module.css'; // CSS module styles
import ForecastNotes from './ForecastNotes.jsx';

import { kickoffTime, showScore, teamName } from '../../utils/matchupDisplay.js';

const TEAM_CODE_ALIASES = {
  LA: 'LAR',
  STL: 'LAR',
  SD: 'LAC',
  OAK: 'LV',
  WSH: 'WAS',
  COMMANDERS: 'WAS',
  RAMS: 'LAR',
  RAIDERS: 'LV',
  CHARGERS: 'LAC',
  JAGUARS: 'JAX',
};

const NFLVERSE_ASSET_ROOT = 'https://raw.githubusercontent.com/nflverse/nflverse-pbp/master';
const GENERIC_LEAGUE_LOGO = `${NFLVERSE_ASSET_ROOT}/NFL.png`;
const SPECIAL_LOGO_FALLBACKS = {
  AFC: `${NFLVERSE_ASSET_ROOT}/AFC.png`,
  NFC: `${NFLVERSE_ASSET_ROOT}/NFC.png`,
  NFL: GENERIC_LEAGUE_LOGO,
};

const normalizeLogoTeamCode = (value) => {
  const raw = (value ?? '').toString().trim().toUpperCase();
  if (!raw) return '';
  return TEAM_CODE_ALIASES[raw] ?? raw;
};

const buildTeamLogoCandidates = (teamCode, explicitLogo) => {
  const normalizedCode = normalizeLogoTeamCode(teamCode);
  const candidates = [explicitLogo];

  if (normalizedCode && SPECIAL_LOGO_FALLBACKS[normalizedCode]) {
    candidates.push(SPECIAL_LOGO_FALLBACKS[normalizedCode]);
  } else if (normalizedCode && /^[A-Z]{2,3}$/.test(normalizedCode)) {
    candidates.push(`${NFLVERSE_ASSET_ROOT}/squared_logos/${normalizedCode}.png`);
  }

  candidates.push(GENERIC_LEAGUE_LOGO);

  return Array.from(new Set(candidates.filter(Boolean)));
};

const buildTeamStyleVars = (wordmark, primaryColor, secondaryColor) => ({
  ...(wordmark ? { '--team-wordmark': `url(${wordmark})` } : {}),
  ...(primaryColor ? { '--team-primary': primaryColor } : {}),
  ...((secondaryColor || primaryColor)
    ? { '--team-secondary': secondaryColor || primaryColor }
    : {}),
});

const getTeamBadgeText = (teamCode, teamName) => {
  const normalizedCode = normalizeLogoTeamCode(teamCode);
  if (normalizedCode) return normalizedCode;

  const initials = (teamName ?? '')
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0])
    .join('')
    .slice(0, 3)
    .toUpperCase();

  return initials || 'NFL';
};

function TeamLogoBadge({ teamCode, teamName, logoSrc }) {
  const logoCandidates = React.useMemo(
    () => buildTeamLogoCandidates(teamCode, logoSrc),
    [teamCode, logoSrc]
  );
  const [candidateIndex, setCandidateIndex] = React.useState(0);

  React.useEffect(() => {
    setCandidateIndex(0);
  }, [logoCandidates]);

  const activeLogo = logoCandidates[candidateIndex];
  const badgeText = getTeamBadgeText(teamCode, teamName);
  const accessibleTeamLabel = teamName || teamCode || 'NFL team';

  if (!activeLogo) {
    return (
      <div className={styles.logoFrame} aria-hidden="true">
        <span className={styles.logoFallback}>{badgeText}</span>
      </div>
    );
  }

  return (
    <div className={styles.logoFrame}>
      <img
        src={activeLogo}
        alt={`${accessibleTeamLabel} logo`}
        className={styles.gameCardLogo}
        loading="lazy"
        onError={() => setCandidateIndex((current) => current + 1)}
      />
    </div>
  );
}

const isProbability = (value) => Number.isFinite(value) && value >= 0 && value <= 1;

/**
 * Normalize a 0-1 probability into a rounded 0-100 integer.
 * Returns `null` when the input is missing or invalid.
 */
const formatProbabilityAsPercentage = (probabilityValue) =>
  isProbability(probabilityValue)
    ? Math.round(probabilityValue * 100)
    : null;

/** Build the main card CSS class string. */
const buildCardClassNames = ({ hasPrediction, loading, error }) =>
  [
    styles.card,
    'game-card',
    hasPrediction ? styles.hasPrediction : '',
    loading ? styles.isLoading : '',
    error ? styles.isError : '',
  ]
    .filter(Boolean)
    .join(' ');

const gameDate = new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric' });
const localTime = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit', timeZoneName: 'short' });

/**
 * Derive convenient flags and values from the prediction object.
 * Keeps the render section clean and self-documenting.
 */
const derivePredictionMeta = (prediction) => {
  const homeScore = prediction?.home_score;
  const awayScore = prediction?.away_score;
  const hasScoreDetails = Number.isFinite(homeScore) || Number.isFinite(awayScore);

  const homeProb = prediction?.home_win_probability;
  const awayProb = prediction?.away_win_probability;
  return {
    hasScoreDetails,
    homeScore,
    awayScore,
    homePct: formatProbabilityAsPercentage(homeProb),
    awayPct: formatProbabilityAsPercentage(awayProb),
  };
}

/**
 * @typedef {Object} Matchup
 * @property {string} away_team   - Abbreviation for away team, e.g. "KC".
 * @property {string} home_team   - Abbreviation for home team, e.g. "DAL".
 * @property {string | number | Date} [kickoff] - Kickoff timestamp (any Date-compatible type).
 * @property {string} [away_logo] - URL for away team logo.
 * @property {string} [home_logo] - URL for home team logo.
 * @property {string} [away_color] - Primary color for away team (hex).
 * @property {string} [home_color] - Primary color for home team (hex).
 * @property {string} [away_color2] - Secondary color for away team (hex).
 * @property {string} [home_color2] - Secondary color for home team (hex).
 * @property {string} [away_wordmark] - Wordmark URL for away team.
 * @property {string} [home_wordmark] - Wordmark URL for home team.
 */

/**
 * @typedef {Object} Prediction
 * @property {number} [home_win_probability] - 0-1 probability home team wins.
 * @property {number} [away_win_probability] - 0-1 probability away team wins.
 * @property {number} [home_score]           - Predicted or actual home score.
 * @property {number} [away_score]           - Predicted or actual away score.
 * @property {number} [point_diff]           - Predicted margin (home - away, usually).
 * @property {boolean} [win_classifier_used] - Whether a classifier model was used.
 */

/**
 * @typedef {Object} CardProps
 * @property {Matchup} matchup
 * @property {Prediction} [prediction]
 * @property {string} [title]
 * @property {string} [status]
 * @property {React.ReactNode} [icon]
 * @property {number} [progress]
 * @property {boolean} [loading]
 * @property {string} [error]
 * @property {number} [index]
 * @property {() => void} [onClick]
 * @property {Object} [actualScore] - Optional final result ({home_score, away_score, status}) returned from scoreboard sync.
 * @property {(matchup: Matchup) => void} [onReset] - Optional callback when the reset button is clicked.
 */

/**
 * Card v2 - Prop-driven & motion-aware.
 *
 * Props:
 *  - matchup: { away_team, home_team, kickoff, away_logo, home_logo }
 *  - prediction?: {
 *        home_win_probability,
 *        away_win_probability,
 *        home_score?,
 *        away_score?,
 *        point_diff?,
 *        win_classifier_used?
 *    }
 *  - title?: string   (e.g., "AI Node")
 *  - status?: string  (e.g., "Active" | "Idle" | "Error")
 *  - icon?: ReactNode
 *  - progress?: number (0..100)
 *  - loading?: boolean
 *  - error?: string
 *  - index?: number     (stagger animation index)
 *  - onClick?: () => void
 *  - onReset?: (matchup: Matchup) => void
 *
 * @param {CardProps} props
 */
export default function Card({
  matchup,
  prediction,
  title,
  status,
  icon,
  progress,
  loading = false,
  error,
  actualScore,
  now = Date.now(),
  index = 0,
  onClick,
  onReset,
}) {
  if (!matchup) return null;

  const awayTeam = matchup.away_team ?? '';
  const homeTeam = matchup.home_team ?? '';
  const awayFullName = teamName(awayTeam, matchup.away_name);
  const homeFullName = teamName(homeTeam, matchup.home_name);
  const awayLogo = matchup.away_logo;
  const homeLogo = matchup.home_logo;
  const awayColor = matchup.away_color;
  const homeColor = matchup.home_color;
  const awayColor2 = matchup.away_color2;
  const homeColor2 = matchup.home_color2;
  const awayWordmark = matchup.away_wordmark;
  const homeWordmark = matchup.home_wordmark;

  const kickoff = kickoffTime(matchup.kickoff);
  const kickoffHasPassed = kickoff != null && kickoff <= now;

  const { hasScoreDetails, homeScore, awayScore, homePct, awayPct } = derivePredictionMeta(prediction);
  const hasProbability = homePct != null || awayPct != null;
  const hasPrediction = hasScoreDetails || hasProbability;
  const hasScore = Number.isFinite(homeScore) || Number.isFinite(awayScore);
  const actualHasScore = Number.isFinite(actualScore?.home_score) && Number.isFinite(actualScore?.away_score);

  const cardClassName = buildCardClassNames({ hasPrediction, loading, error });
  const cardStyle = {
    "--i": index,
    ...(awayColor ? { "--away-color": awayColor } : {}),
    ...(homeColor ? { "--home-color": homeColor } : {}),
    ...(awayColor2 ? { "--away-color-2": awayColor2 } : {}),
    ...(homeColor2 ? { "--home-color-2": homeColor2 } : {}),
  };
  const awayTeamStyle = buildTeamStyleVars(awayWordmark, awayColor, awayColor2);
  const homeTeamStyle = buildTeamStyleVars(homeWordmark, homeColor, homeColor2);

  return (
    <article
      className={cardClassName}
      // @ts-ignore custom property used by some animations
      style={cardStyle}
      aria-busy={loading ? 'true' : undefined}
    >


      {/* Card content lives in a single inner wrapper so overlays + progress bars can be positioned safely */}
      <div className={styles.cardInner}>
        {/* Header: optional title/status + kickoff time */}
        <header className={styles.head}>
          {(title || status || icon) && (
            <div className={styles.topBar}>
              <div className={styles.left}>
                {icon && (
                  <span className={styles.icon} aria-hidden>
                    {icon}
                  </span>
                )}
                {title && <strong className={styles.title}>{title}</strong>}
              </div>

              {status && <span className={styles.status}>{status}</span>}
            </div>
          )}

          <div className={styles.kickoffRow}>
            {kickoff != null ? (
              <time className={styles.kickoffTime} dateTime={new Date(kickoff).toISOString()}>
                <span>{gameDate.format(kickoff)}</span>
                <strong>{localTime.format(kickoff)}</strong>
              </time>
            ) : <span>Kickoff TBD</span>}
            {kickoffHasPassed && <small>Kickoff passed</small>}
          </div>
        </header>

        {/* Matchup row: logos + full team names */}
        <div className={styles.teamRow}>
          <div
            className={`${styles.gameCard} game-card__team game-card__team--away`}
            style={awayTeamStyle}
          >
            <TeamLogoBadge teamCode={awayTeam} teamName={awayFullName} logoSrc={awayLogo} />

            <div className={styles.teamMetaRow}>
              <span className={`${styles.gameCardLabel} game-card__label`}>Away</span>
              <span className={styles.teamCodePill}>{normalizeLogoTeamCode(awayTeam) || awayTeam}</span>
            </div>
            <span className={`${styles.gameCardName} game-card__name`}>{awayFullName}</span>
          </div>

          <div className={`${styles.vs} game-card__vs`}>VS</div>

          <div
            className={`${styles.gameCard} game-card__team game-card__team--home`}
            style={homeTeamStyle}
          >
            <TeamLogoBadge teamCode={homeTeam} teamName={homeFullName} logoSrc={homeLogo} />

            <div className={styles.teamMetaRow}>
              <span className={`${styles.gameCardLabel} game-card__label`}>Home</span>
              <span className={styles.teamCodePill}>{normalizeLogoTeamCode(homeTeam) || homeTeam}</span>
            </div>
            <span className={`${styles.gameCardName} game-card__name`}>{homeFullName}</span>
          </div>
        </div>

        {/* Prediction body / footer */}
        <footer className={`${styles.gameCardFooter} game-card__footer`}>
          {loading ? (
            <div className={styles.actionPanel} role="status" aria-live="polite">
              <span className="game-card__prediction--loading">
                <span className={styles.spinner} aria-label="Loading" /> Calculating forecast…
              </span>
              <span className={styles.actionHint}>Checking scores and win chances.</span>
            </div>
          ) : error ? (
            <div className={`${styles.actionPanel} ${styles.errorPanel}`} role="alert">
              <strong>Prediction unavailable</strong>
              <span>{error}</span>
              <button
                type="button"
                className={styles.predictButton}
                onClick={onClick}
                disabled={typeof onClick !== 'function'}
              >
                Try again
              </button>
            </div>
          ) : hasPrediction ? (
            <>
              {prediction?.saveError ? <div role="alert">{prediction.saveError}
                <button type="button" className="profile-link" onClick={onClick}>Retry save</button>
              </div> : prediction?.kind && <small>{prediction.kind === 'pregame' ? 'Pregame' : 'Replay'} · Saved</small>}
              {/* Reset button: clears prediction via parent handler */}
              <button
                type="button"
                className={styles.resetButton}
                onClick={() => onReset?.(matchup)}
                aria-label="Reset prediction"
              >
                Reset
              </button>

              <div className={styles.predictionBody}>
                <dl className={styles.forecastSummary}>
                  {hasProbability && (
                    <div>
                      <dt>Win chance</dt>
                      <dd>{awayTeam} {awayPct == null ? '—' : `${awayPct}%`} · {homeTeam} {homePct == null ? '—' : `${homePct}%`}</dd>
                    </div>
                  )}
                  {hasScore && (
                    <div>
                      <dt>Projected score</dt>
                      <dd>{awayTeam} {showScore(awayScore)} · {homeTeam} {showScore(homeScore)}</dd>
                    </div>
                  )}
                  {Number.isFinite(awayScore) && Number.isFinite(homeScore) && (
                    <div>
                      <dt>Projected total</dt>
                      <dd>{Math.round(awayScore) + Math.round(homeScore)} pts</dd>
                    </div>
                  )}
                  {actualHasScore && (
                    <div>
                      <dt>Final score</dt>
                      <dd>{awayTeam} {actualScore.away_score} · {homeTeam} {actualScore.home_score}</dd>
                    </div>
                  )}
                </dl>
                <ForecastNotes key={prediction?.ts ?? prediction?.timestamp ?? prediction?.game_id} matchup={matchup} prediction={prediction} />
              </div>
            </>
          ) : (
            <div className={styles.actionPanel}>
              <div>
                <strong>{kickoffHasPassed ? "Historical matchup" : "Ready to forecast"}</strong>
                <span>{kickoffHasPassed ? "A forecast run now is not a pregame prediction." : "See projected scores and win chances."}</span>
              </div>
              <button
                type="button"
                className={styles.predictButton}
                onClick={onClick}
                disabled={typeof onClick !== 'function'}
              >
                {kickoffHasPassed ? "Run historical forecast" : "Generate prediction"}
              </button>
            </div>
          )}
        </footer>
      </div>

      {/* Optional progress meter (e.g., confidence, pipeline completeness) */}
      {typeof progress === 'number' && isFinite(progress) && (
        <div className={styles.progressTrack} aria-hidden>
          <div
            className={styles.progressBar}
            style={{ width: `${Math.max(0, Math.min(100, progress))}%` }}
          />
        </div>
      )}
    </article>
  );
}
