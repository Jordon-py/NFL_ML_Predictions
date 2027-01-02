import React from 'react';
import styles from './Card.module.css';
import ForecastActions from './ForecastActions.jsx';
import Star from './Star.jsx';
import GameWeather from './GameWeather.jsx';
import MatchupHighlights from './MatchupHighlights.jsx';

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
  const complementary = homePct != null && awayPct != null && Math.abs(homeProb + awayProb - 1) < 1e-9;
  if (complementary) {
    if (homeProb >= awayProb) awayPct = 100 - homePct;
    else homePct = 100 - awayPct;
  }

  const hasProbability = homePct != null || awayPct != null;
  return {
    hasScoreDetails,
    complementary,
    hasProbability,
    hasPrediction: hasScoreDetails || hasProbability,
    homeScore,
    awayScore,
    homePct,
    awayPct,
  };
};

const disrupted = { delayed: 'Delayed', suspended: 'Suspended', postponed: 'Postponed', canceled: 'Canceled' };
const periodName = (period) => period > 5 ? `${period - 4}OT` : period === 5 ? 'OT' : period > 0 ? 'Q' + period : '';

function scoreView(game) {
  const state = game?.state;
  if (!['live', 'halftime', 'final', 'suspended', 'delayed'].includes(state)) return null;
  if (![game.away_score, game.home_score].every(n => Number.isInteger(n) && n >= 0 && n < 1000)) return null;
  const period = periodName(game.period);
  const live = state === 'live' || state === 'halftime';
  const phase = state === 'final' ? (game.period > 4 ? 'Final / ' + period : 'Final')
    : state === 'halftime' ? 'Halftime' : disrupted[state] || [period, game.clock].filter(Boolean).join(' · ') || 'In play';
  const stale = game.stale && state !== 'final';
  const label = stale ? 'Last score' : live ? 'Live score' : state === 'final' ? 'Final score' : 'Score at pause';
  return { phase, state, label, live: live && !stale, stale };
}

// Only score changes draw attention. The clock never triggers an animation.
function Points({ value, live, masked }) {
  const ref = React.useRef(null);
  const previous = React.useRef(null);
  React.useEffect(() => {
    if (live && previous.current != null && value !== previous.current
        && window.matchMedia?.('(prefers-reduced-motion: no-preference)').matches) {
      ref.current.animate?.([{ textShadow: '0 0 16px var(--success, #76fbd1)', scale: '1.12' },
        { textShadow: 'none', scale: '1' }], { duration: 560, easing: 'ease-out' });
    }
    previous.current = live ? value : null;
  }, [live, value]);
  return <td ref={ref} className={styles.points} aria-hidden={masked || undefined}>
    {masked ? '••' : showScore(value)}
  </td>;
}

// Keep the row order away/home for assistive technology and mirror it on screen.
function MatchupBoard({ matchup, teams, forecast, loading, error, score, concealed }) {
  const { hasScoreDetails, hasProbability, hasPrediction, complementary, awayPct } = forecast;
  const board = React.useRef(null);
  const waiting = React.useRef(false);

  // Focus only the model values. Restored cards, logos and live scores stay still.
  React.useLayoutEffect(() => {
    const reveal = waiting.current && !loading && !concealed && hasPrediction && !error;
    waiting.current = loading || concealed;
    if (reveal && window.matchMedia?.('(prefers-reduced-motion: no-preference)').matches) {
      const values = [styles.chance, styles.split];
      if (!score) values.push(styles.points);
      board.current.querySelectorAll(values.map(name => '.' + name).join(',')).forEach(value => {
        value.animate?.(
          [{ filter: 'blur(6px)', opacity: .5 }, { filter: 'blur(0)', opacity: 1 }],
          { duration: 240, easing: 'ease-out' }
        );
      });
    }
  }, [loading, concealed, hasPrediction, error, score]);

  return (
    <div className={styles.board} data-odds={hasProbability} ref={board}>
      <div className={styles.center} aria-hidden="true">
        {score || hasScoreDetails ? (
          <><span className={styles.projected}>{score?.phase ?? 'Projected'}</span><span className={styles.dash} /></>
        ) : <span className={styles.versus}>VS</span>}
      </div>
      <table className={styles.scoreboard} aria-label={score?.label ?? (concealed ? 'Forecast hidden' : hasPrediction ? 'Forecast' : 'Teams')}>
        {(hasPrediction || score) && (
          <thead className={styles.srOnly}>
            <tr>
              <th scope="col">Team</th>
              {hasProbability && <th scope="col">{score ? 'Model win chance' : 'Win chance'}</th>}
              {(score || hasScoreDetails) && <th scope="col">{score?.label ?? 'Projected score'}</th>}
            </tr>
          </thead>
        )}
        <tbody>
          {teams.map(({ side, label, code, name, score: points, chance }) => (
            <tr key={side} className={styles[side]}>
              <th scope="row">
                <TeamLogoBadge teamCode={code} teamName={name} logoSrc={matchup[side + '_logo']} />
                <span className={styles.teamMeta}>{label} <b>{normalizeLogoTeamCode(code)}</b></span>
                <span className={styles.teamName}>{name}</span>
              </th>
              {hasProbability && (
                <td className={styles.chance} aria-hidden={concealed || undefined}
                  data-favorite={!concealed && complementary && chance > 50}>
                  {concealed ? '••%' : chance == null ? '—' : `${chance}%`}
                </td>
              )}
              {(score || hasScoreDetails) && <Points live={score?.live} value={points} masked={concealed && !score} />}
            </tr>
          ))}
        </tbody>
      </table>
      {hasProbability && <span className={styles.oddsLabel} aria-hidden="true">{score ? 'Model win chance' : 'Win chance'}</span>}
      {complementary && !concealed && (
        <div className={styles.split} aria-hidden="true"
          data-leader={awayPct === 50 ? 'even' : awayPct > 50 ? 'away' : 'home'}
          style={{ '--away-share': `${awayPct}%` }}>
          {awayPct > 0 && awayPct < 100 && <span />}
        </div>
      )}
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
  concealed = false,
  title,
  status,
  starred = false,
  onStar,
  icon,
  progress,
  loading = false,
  error,
  actualScore,
  gameUpdate,
  conditions,
  weatherLoading,
  scoreUnavailable,
  now = Date.now(),
  onClick,
  onPreview,
  onReset,
}) {
  if (!matchup) return null;

  const awayTeam = matchup.away_team ?? '';
  const homeTeam = matchup.home_team ?? '';
  const awayFullName = teamName(awayTeam, matchup.away_name);
  const homeFullName = teamName(homeTeam, matchup.home_name);
  const game = gameUpdate ?? (actualScore ? { state: 'final', ...actualScore } : null);
  const score = scoreView(game);
  const kickoff = kickoffTime(game?.stale ? null : game?.kickoff) ?? kickoffTime(matchup.kickoff);
  const kickoffHasPassed = !!score || (kickoff != null && kickoff <= now);
  const updated = kickoffTime(game?.updatedAt);
  const badge = score?.stale ? 'Last score' : score?.live ? 'Live' : disrupted[game?.state]
    || (!score && ['live', 'halftime', 'final'].includes(game?.state) ? 'Score pending' : null);

  const forecast = derivePredictionMeta(prediction);
  const { hasPrediction, homeScore, awayScore, homePct, awayPct } = forecast;
  const teams = [
    { side: 'away', label: 'Away', code: awayTeam, name: awayFullName, score: score ? game.away_score : awayScore, chance: awayPct },
    { side: 'home', label: 'Home', code: homeTeam, name: homeFullName, score: score ? game.home_score : homeScore, chance: homePct },
  ];
  const savedLabel = hasPrediction && prediction.kind && !prediction.saveError
    ? `${prediction.kind === 'pregame' ? 'Pregame' : 'Replay'} · Saved` : null;


  const cardClassName = buildCardClassNames({ hasPrediction, loading, error });
  return (
    <article
      className={cardClassName}
      data-game-state={score?.stale ? 'stale' : game?.state}
      aria-label={`${awayFullName} at ${homeFullName}`}
      style={{
        '--away-color': matchup.away_color, '--home-color': matchup.home_color,
        '--away-trim': matchup.away_color2, '--home-trim': matchup.home_color2,
      }}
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
            {badge ? (
              <div className={styles.gameStamp}>
                <strong data-live={!!score?.live}>{badge}</strong>
                {score?.stale && updated != null ? <span>{localTime.format(updated)}</span>
                  : kickoff != null && <span>{gameDate.format(kickoff)}</span>}
              </div>
            ) : kickoff != null ? (
              <time className={styles.kickoffTime} dateTime={new Date(kickoff).toISOString()}>
                <span>{gameDate.format(kickoff)}</span>
                <strong>{localTime.format(kickoff)}</strong>
              </time>
            ) : <span>Kickoff TBD</span>}
            {savedLabel && (
              <span className={styles.saved} title={savedLabel}>
                <svg viewBox="0 0 20 20" aria-hidden="true">
                  <circle cx="10" cy="10" r="8" /><path d="m6 10 3 3 5-6" />
                </svg>
                <span aria-hidden="true">Saved</span>
                <span className={styles.srOnly}>{savedLabel}</span>
              </span>
            )}
            {onStar && (
              <button type="button" className={styles.star} aria-pressed={starred} onClick={onStar}
                aria-label={`Star ${awayTeam} at ${homeTeam}`}
                title={starred ? 'Remove from starred games' : 'Star this game on this browser'}>
                <Star filled={starred} />
              </button>
            )}
            {kickoffHasPassed && !badge && !score && (
              <small>{scoreUnavailable ? 'Score unavailable' : game?.state === 'scheduled'
                ? 'Awaiting kickoff update' : 'Kickoff passed'}</small>
            )}
          </div>
        </header>

        <MatchupBoard matchup={matchup} teams={teams} forecast={forecast} loading={loading} error={error}
          score={score} concealed={concealed} />
        <span className={styles.srOnly} aria-live="polite" aria-atomic="true">
          {score && `${score.label}. ${awayTeam} ${game.away_score}, ${homeTeam} ${game.home_score}.`}
        </span>
        <GameWeather game={game} conditions={conditions} started={kickoffHasPassed} loading={weatherLoading} />
        <MatchupHighlights matchup={matchup} final={score?.state === 'final'} />
        <ForecastActions matchup={matchup} prediction={prediction} forecast={forecast} showingScore={!!score} concealed={concealed}
          onPreview={onPreview}
          loading={loading} error={error} kickoffHasPassed={kickoffHasPassed} onClick={onClick} onReset={onReset} />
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
