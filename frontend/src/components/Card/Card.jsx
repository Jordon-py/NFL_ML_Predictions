import React from 'react';
import styles from './Card.module.css';
import ForecastNotes from './ForecastNotes.jsx';
import Star from './Star.jsx';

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
        alt=""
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
  let homePct = formatProbabilityAsPercentage(homeProb);
  let awayPct = formatProbabilityAsPercentage(awayProb);
  // Only complementary odds share a rounding remainder. Never invent missing odds.
  if (homePct != null && awayPct != null && Math.abs(homeProb + awayProb - 1) < 1e-9) {
    if (homeProb >= awayProb) awayPct = 100 - homePct;
    else homePct = 100 - awayPct;
  }

  return {
    hasScoreDetails,
    homeScore,
    awayScore,
    homePct,
    awayPct,
  };
}

// Keep the score margin consistent with the displayed points. Win probabilities
// are a separate model output and may favor the other side in a close game.
function ScoreSummary({ awayTeam, homeTeam, awayScore, homeScore }) {
  if (!Number.isFinite(awayScore) || !Number.isFinite(homeScore)) return null;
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

/**
 * @typedef {Object} Matchup
 * @property {string} away_team   - Abbreviation for away team, e.g. "KC".
 * @property {string} home_team   - Abbreviation for home team, e.g. "DAL".
 * @property {string | number | Date} [kickoff] - Kickoff timestamp (any Date-compatible type).
 * @property {string} [away_logo] - URL for away team logo.
 * @property {string} [home_logo] - URL for home team logo.
 * @property {string} [away_color] - Primary color for away team (hex).
 * @property {string} [home_color] - Primary color for home team (hex).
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
 * @property {boolean} [starred]
 * @property {() => void} [onStar]
 * @property {boolean} [loading]
 * @property {string} [error]
 * @property {() => void} [onClick]
 * @property {Object} [actualScore] - Optional final result ({home_score, away_score, status}) returned from scoreboard sync.
 * @property {(matchup: Matchup) => void} [onReset] - Optional callback when the reset button is clicked.
 */

/**
 * @param {CardProps} props
 */
export default function Card({
  matchup,
  prediction,
  title,
  status,
  starred = false,
  onStar,
  icon,
  progress,
  loading = false,
  error,
  actualScore,
  now = Date.now(),
  onClick,
  onReset,
}) {
  if (!matchup) return null;

  const awayTeam = matchup.away_team ?? '';
  const homeTeam = matchup.home_team ?? '';
  const awayFullName = teamName(awayTeam, matchup.away_name);
  const homeFullName = teamName(homeTeam, matchup.home_name);
  const kickoff = kickoffTime(matchup.kickoff);
  const kickoffHasPassed = kickoff != null && kickoff <= now;

  const { hasScoreDetails, homeScore, awayScore, homePct, awayPct } = derivePredictionMeta(prediction);
  const hasProbability = homePct != null || awayPct != null;
  const hasPrediction = hasScoreDetails || hasProbability;
  const teams = [
    { side: 'away', label: 'Away', code: awayTeam, name: awayFullName, score: awayScore, chance: awayPct },
    { side: 'home', label: 'Home', code: homeTeam, name: homeFullName, score: homeScore, chance: homePct },
  ];
  const actualHasScore = Number.isFinite(actualScore?.home_score) && Number.isFinite(actualScore?.away_score);

  const cardClassName = buildCardClassNames({ hasPrediction, loading, error });
  return (
    <article
      className={cardClassName}
      aria-label={`${awayFullName} at ${homeFullName}`}
      style={{ '--away-color': matchup.away_color, '--home-color': matchup.home_color }}
      aria-busy={loading ? 'true' : undefined}
    >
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
            {onStar && (
              <button type="button" className={styles.star} aria-pressed={starred} onClick={onStar}
                aria-label={`Star ${awayTeam} at ${homeTeam}`}
                title={starred ? 'Remove from starred games' : 'Star this game on this browser'}>
                <Star filled={starred} />
              </button>
            )}
            {kickoffHasPassed && <small>Kickoff passed</small>}
          </div>
        </header>

        <table className={styles.scoreboard} aria-label={hasPrediction ? 'Forecast' : 'Teams'}>
          {hasPrediction && (
            <thead>
              <tr>
                <th scope="col">Team</th>
                {hasProbability && <th scope="col" aria-label="Win chance">Win %</th>}
                {hasScoreDetails && <th scope="col">
                  <span className={styles.srOnly}>Projected score</span>
                  <span aria-hidden="true">Pts</span>
                </th>}
              </tr>
            </thead>
          )}
          <tbody>
            {teams.map(({ side, label, code, name, score, chance }) => (
              <tr key={side}>
                <th scope="row">
                  <div className={styles.team} style={{
                      '--team-color': matchup[side + '_color'],
                      '--team-trim': matchup[side + '_color2'],
                    }}>
                    <TeamLogoBadge teamCode={code} teamName={name} logoSrc={matchup[side + '_logo']} />
                    <div>
                      <div className={styles.teamMeta}>{label} <span>{normalizeLogoTeamCode(code)}</span></div>
                      <span className={styles.teamName}>{name}</span>
                    </div>
                  </div>
                </th>
                {hasProbability && <td>
                  {chance == null ? '—' : (
                    <span className={styles.chance} data-favorite={chance > 50}>
                      {chance}%
                      <span className={styles.chanceTrack} aria-hidden="true">
                        <span style={{ width: `${chance}%` }} />
                      </span>
                    </span>
                  )}
                </td>}
                {hasScoreDetails && <td className={styles.points}>{showScore(score)}</td>}
              </tr>
            ))}
          </tbody>
        </table>

        {/* Prediction body / footer */}
        <footer className={`${styles.gameCardFooter} game-card__footer`}>
          {loading ? (
            <div className={styles.actionPanel} role="status" aria-live="polite">
              <span className="game-card__prediction--loading">
                <span className={styles.spinner} aria-label="Loading" /> Calculating forecast…
              </span>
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
              <div className={styles.summary}>
                <ScoreSummary awayTeam={awayTeam} homeTeam={homeTeam} awayScore={awayScore} homeScore={homeScore} />
                {typeof onReset === 'function' && (
                  <button type="button" className={styles.resetButton}
                    onClick={() => onReset(matchup)} aria-label="Reset prediction">
                    Reset
                  </button>
                )}
              </div>
              {actualHasScore && <div>Final score · {awayTeam} {actualScore.away_score} · {homeTeam} {actualScore.home_score}</div>}
              <ForecastNotes key={prediction?.ts ?? prediction?.timestamp ?? prediction?.game_id}
                matchup={matchup} prediction={prediction} />
            </>
          ) : (
            <div className={styles.actionPanel}>
              {kickoffHasPassed && <span>A forecast run now is not a pregame prediction.</span>}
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
