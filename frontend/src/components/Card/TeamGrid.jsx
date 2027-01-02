// File: frontend/src/components/Card/TeamGrid.jsx
// Renders the weekly schedule grid, local slate filters, and delegates prediction actions to its parent.

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import Card from './Card.jsx';
import Star from './Star.jsx';
import { useGameStars } from '../../hooks/useGameStars';
import {
  buildMatchupKey,
  getGameWeek,
  getGameSeason,
  normalizeMatchup,
} from '../../utils/gameUtils.js';
import { gameMatchesSearch, kickoffStatus, kickoffTime } from '../../utils/matchupDisplay.js';
import { useGameDay, isLive } from '../../hooks/useGameDay.js';
import './TeamGrid.css';

const STATUS_FILTERS = [
  { value: 'all', label: 'All games' },
  { value: 'open', label: 'Needs prediction' },
  { value: 'predicted', label: 'Predicted' },
  { value: 'error', label: 'Needs retry' },
];

const GAME_ORDERS = {
  schedule: 'Schedule order',
  close: 'Closest scores',
  total: 'Highest total',
  confidence: 'Highest win chance',
};

// Use raw forecasts for ranking. Incomplete entries stay last in schedule order.
function rankValue(forecast, order) {
  if (!forecast) return null;
  if (order === 'confidence') {
    const chances = [forecast.away_win_probability, forecast.home_win_probability]
      .filter((n) => Number.isFinite(n) && n >= 0 && n <= 1);
    return chances.length ? Math.max(...chances) : null;
  }
  const { away_score: away, home_score: home } = forecast;
  if (!Number.isFinite(away) || !Number.isFinite(home)) return null;
  return order === 'close' ? -Math.abs(away - home) : away + home;
}

// One timer for the whole week. Keep both cards and filters current at kickoff.
function useKickoffClock(games) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const update = () => setNow(Date.now());
    const future = games.map((game) => kickoffTime(game.kickoff)).filter((time) => time > now);
    if (!future.length) return;
    const delay = Math.min(Math.min(...future) - Date.now(), 2 ** 31 - 1);
    const timer = window.setTimeout(update, Math.max(0, delay));
    document.addEventListener('visibilitychange', update);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', update);
    };
  }, [games, now]);
  return now;
}

function getGameStatus(game, predictions, loading, errors) {
  const key = buildMatchupKey(game);
  if (!key) return 'open';
  if (loading?.[key]) return 'loading';
  if (errors?.[key]) return 'error';
  if (predictions?.[key]) return 'predicted';
  return 'open';
}

/**
 * TeamGrid component
 *
 * @param {Object} [props]
 * @param {string} [props.profileId]
 * @param {number} [props.week]
 * @param {Array<any>} [props.games]
 * @param {boolean} [props.isLoading]
 * @param {Record<string, any>} [props.predictions]
 * @param {Record<string, boolean>} [props.loading]
 * @param {Record<string, any>} [props.errors]
 * @param {(game: any) => void} [props.onPredict]
 * @param {(game: any) => void} [props.onReset]
 * @param {(games?: Array<any>) => Promise<void> | void} [props.onPredictAll]
 * @param {boolean} [props.isBulkLoading]
 */
export default function TeamGrid({
  profileId,
  week,
  games = [],
  isLoading = false,
  predictions = {},
  concealed,
  loading = {},
  errors = {},
  onPredict,
  onPreview,
  onReset,
  onPredictAll,
  isBulkLoading = false,
} = {}) {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [kickoffFilter, setKickoffFilter] = useState('all');
  const [order, setOrder] = useState('schedule');
  const [filtersOpen, setFiltersOpen] = useState(false);
  const stars = useGameStars(profileId);
  const [starredOnly, setStarredOnly] = useState(false);
  const starFilter = useRef(null);
  const filtersId = useId();
  const filtersButton = useRef(null);
  const finder = useRef(null);
  const search = useRef(null);
  const safeGames = Array.isArray(games) ? games : [];
  const first = !isLoading && safeGames[0];
  const { scores, conditions } = useGameDay(getGameSeason(first), getGameWeek(first));
  // Respect a broadcast reschedule in the kickoff filters and pick eligibility, too.
  // Only copy the date. Scores never enter an action payload.
  const scheduled = useMemo(() => safeGames.map(game => {
    const update = scores.games[buildMatchupKey(game)];
    if (!update || update.stale || kickoffTime(update.kickoff) == null) return game;
    return { ...game, kickoff: update.kickoff };
  }), [safeGames, scores.games]);
  const now = useKickoffClock(scheduled);
  const rows = scheduled.map((game) => ({
    game,
    update: scores.games[buildMatchupKey(game)],
    starred: stars.games.has(buildMatchupKey(game)),
    status: getGameStatus(game, predictions, loading, errors),
    kickoff: kickoffStatus(game.kickoff, now),
  }));
  const predictedCount = rows.filter((row) => row.status === 'predicted').length;
  const runningCount = rows.filter((row) => row.status === 'loading').length;
  const starCount = rows.filter((row) => row.starred).length;
  const liveCount = rows.filter(row => isLive(row.update)).length;
  const visible = rows.filter(({ game, status, kickoff, starred, update }) =>
    (!starredOnly || starred) &&
    (kickoffFilter === 'all' || kickoffFilter === kickoff || (kickoffFilter === 'live' && isLive(update))) &&
    (statusFilter === 'all' || statusFilter === status) &&
    gameMatchesSearch({ ...game, stadium: update?.venue || game.stadium }, searchQuery)
  );
  if (order !== 'schedule') {
    // filter() produced a fresh list, so the parent schedule is never reordered.
    const rank = ({ game }) => {
      const key = buildMatchupKey(game);
      return concealed?.has(key) ? null : rankValue(predictions?.[key], order);
    };
    visible.sort((a, b) => {
      const first = rank(a);
      const second = rank(b);
      if (first == null) return second == null ? 0 : 1;
      return second == null ? -1 : second - first;
    });
  }
  const filteredGames = visible.map(({ game }) => game);
  const visiblePending = visible.filter(({ status }) => status === 'open').map(({ game }) => game);
  const retryableGames = visible.filter(({ status, game }) =>
    status === 'error' && !predictions?.[buildMatchupKey(game)]
  ).map(({ game }) => game);
  const activeFilters = [
    starredOnly && 'Starred on this browser',
    statusFilter !== 'all' && STATUS_FILTERS.find(({ value }) => value === statusFilter)?.label,
    kickoffFilter !== 'all' && { live: 'Live now', upcoming: 'Upcoming', past: 'Kickoff passed', unknown: 'Time TBD' }[kickoffFilter],
  ].filter(Boolean);
  const hasActiveFilters = Boolean(searchQuery.trim()) || activeFilters.length > 0;
  const sortLabel = order !== 'schedule' ? GAME_ORDERS[order] : '';
  const closeFilters = () => {
    setFiltersOpen(false);
    (finder.current?.getClientRects().length ? finder : filtersButton).current?.focus();
  };
  const clearFilters = () => {
    setSearchQuery('');
    setStatusFilter('all');
    setKickoffFilter('all');
    setStarredOnly(false);
    setOrder('schedule');
    if (finder.current?.getClientRects().length && !filtersOpen) finder.current.focus();
    else search.current?.focus();
  };

  const safeWeek = week ?? getGameWeek(safeGames[0]) ?? '—';

  // 1. Global "isLoading" state: show skeleton/spinner and skip the grid entirely.
  if (isLoading) {
    return (
      <section className="team-grid" aria-busy="true">
        <header className="team-grid__header">
          <h2 className="team-grid__title">Week {safeWeek} Games</h2>
          <p className="team-grid__subtitle">Loading matchups…</p>
        </header>
        <div className="team-grid__empty">
          <div className="team-grid__spinner" />
        </div>
      </section>
    );
  }

  // 2. Empty schedule state: show a helpful message instead of an empty grid.
  if (safeGames.length === 0) {
    return (
      <section className="team-grid">
        <header className="team-grid__header">
          <h2 className="team-grid__title">Week {safeWeek} Games</h2>
          <p className="team-grid__subtitle">
            No games found for Week {safeWeek}. Try another week.
          </p>
        </header>
        <div className="team-grid__empty">
          <p className="team-grid__empty-text">
            Once the schedule loads, all Week {safeWeek} matchups will appear here.
          </p>
        </div>
      </section>
    );
  }

  // 3. Normal, "loaded" path: render the header and the card grid.
  return (
    <section
      className="team-grid"
      aria-label={`NFL Week ${safeWeek}`}
      data-week={safeWeek}
    >
      <div className="team-grid__toolbar">
        <header className="team-grid__header">
          <div className="team-grid__summary">
            <h2 className="team-grid__title">Matchups</h2>
            <p className="team-grid__subtitle" aria-live="polite">
              {predictedCount} of {safeGames.length} predicted
              {runningCount > 0 && ` · ${runningCount} running`}
              {hasActiveFilters && <span className="team-grid__shown"><span className="team-grid__long"> · </span>{filteredGames.length} shown</span>}
            </p>
            <progress aria-label="Weekly predictions completed" value={predictedCount} max={safeGames.length} />
          </div>
          <div className="team-grid__actions">
            {retryableGames.length > 0 && (
              <button
                type="button"
                className="team-grid__btn team-grid__btn--ghost"
                disabled={isBulkLoading || typeof onPredictAll !== 'function'}
                onClick={() => onPredictAll?.(retryableGames.map(normalizeMatchup))}
              >
                Retry {retryableGames.length} failed
              </button>
            )}
            <button
              type="button"
              className="team-grid__btn"
              onClick={() => onPredictAll?.(visiblePending.map(normalizeMatchup))}
              disabled={isBulkLoading || !visiblePending.length || typeof onPredictAll !== 'function'}
              aria-busy={isBulkLoading}
            >
              {isBulkLoading ? 'Predicting…' : hasActiveFilters ? 'Predict visible' : <>
                <span className="team-grid__long">Predict remaining</span>
                <span className="team-grid__short">
                  {predictedCount === safeGames.length ? 'All set' : `Predict ${visiblePending.length || 'all'}`}
                </span>
              </>}
            </button>
          </div>
        </header>

        <button ref={finder} type="button" aria-expanded={filtersOpen} aria-controls={filtersId + '-tools'}
          className="team-grid__btn team-grid__btn--ghost team-grid__find"
          onClick={() => filtersOpen ? closeFilters() : setFiltersOpen(true)}>
          <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="10" cy="10" r="7" /><path d="m15 15 6 6" />
          </svg>
          {filtersOpen ? 'Done' : 'Find'}
        </button>
        <div className="team-grid__tools" id={filtersId + '-tools'} aria-label="Slate filters"
          onKeyDown={event => {
            if (event.key === 'Escape' && filtersOpen && !(event.target === search.current && searchQuery)) {
              closeFilters();
            }
          }}>
          <label className="team-grid__search">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="10" cy="10" r="7" /><path d="m15 15 6 6" />
            </svg>
            <input
              ref={search} type="search"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Escape') setSearchQuery('');
              }}
              placeholder="Team or stadium"
              aria-label="Search games by team or stadium"
            />
          </label>

          {profileId && (
            <button type="button" className="team-grid__btn team-grid__btn--ghost team-grid__stars"
              ref={starFilter} aria-pressed={starredOnly}
              aria-label={`Starred games, ${starCount} this week`}
              title="Starred games for this profile on this browser"
              onClick={() => setStarredOnly(!starredOnly)}>
              <Star filled={starCount > 0} /><span>Starred</span>{starCount}
            </button>
          )}
          <button type="button" className="team-grid__btn team-grid__btn--ghost team-grid__tool"
            aria-label="Filters & sort" title="Filters & sort"
            ref={filtersButton} aria-controls={filtersId} aria-expanded={filtersOpen}
            onClick={() => setFiltersOpen(!filtersOpen)}>
            <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
              <path d="M3 7h3m5 0h10M3 17h10m5 0h3" />
              <circle cx="8.5" cy="7" r="2.5" /><circle cx="15.5" cy="17" r="2.5" />
            </svg>
            <span>Filters &amp; sort</span>
          </button>
          <div className="team-grid__options" id={filtersId} hidden={!filtersOpen}>
            <label className="team-grid__filter">
              <span>Status</span>
              <select
                value={statusFilter}
                onChange={(event) => setStatusFilter(event.target.value)}
                aria-label="Filter games by prediction state"
              >
                {STATUS_FILTERS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="team-grid__filter">
              <span>Kickoff</span>
              <select value={kickoffFilter} onChange={(event) => setKickoffFilter(event.target.value)}
                aria-label="Filter games by kickoff">
                <option value="all">All kickoffs</option>
                <option value="live">Live now ({liveCount})</option>
                <option value="upcoming">Upcoming</option>
                <option value="past">Kickoff passed</option>
                {(kickoffFilter === 'unknown' || rows.some((row) => row.kickoff === 'unknown')) && <option value="unknown">Time TBD</option>}
              </select>
            </label>

            <label className="team-grid__filter">
              <span>Sort by</span>
              <select value={order} onChange={(event) => setOrder(event.target.value)} aria-label="Sort games">
                {Object.entries(GAME_ORDERS).map(([key, label]) => (
                  <option key={key} value={key}>{label}</option>
                ))}
              </select>
            </label>
          </div>
        </div>
        {(hasActiveFilters || sortLabel) && (
          <div className="team-grid__active">
            <span>{[searchQuery.trim(), ...activeFilters, sortLabel].filter(Boolean).join(' · ')}</span>
            <button type="button" className="team-grid__btn team-grid__btn--ghost" onClick={clearFilters}>
              Clear filters
            </button>
          </div>
        )}
      </div>

      {stars.error && <p role="alert" className="team-grid__warning">{stars.error}</p>}
      {filteredGames.length === 0 ? (
        <div className="team-grid__empty team-grid__empty--filtered" role="status">
          {starredOnly && starCount === 0 ? (
            <>
              <strong>No starred games this week.</strong>
              <p className="team-grid__empty-text">Clear filters and tap the star next to a kickoff to add a game here.</p>
            </>
          ) : (
            <>
              <strong>No games match these filters.</strong>
              <p className="team-grid__empty-text">Choose Clear filters to see all games this week.</p>
            </>
          )}
        </div>
      ) : null}

      <div className="team-grid__grid">
        {filteredGames.map((game, index) => {
          // Keep this key aligned with Dashboard's prediction-state keys.
          const key = buildMatchupKey(game) || String(index);
          const prediction = predictions?.[key];
          const isGameLoading = Boolean(loading?.[key]);
          const errorMessage = errors?.[key] ?? null;
          const matchup = normalizeMatchup(game);

          return (
            <Card
              key={key}
              matchup={matchup}
              starred={stars.games.has(key)}
              onStar={stars.canStar(key) ? () => {
                // Keep a usable focus target when removing a card from a filtered view.
                if (stars.toggle(key) && starredOnly) {
                  if (finder.current?.getClientRects().length && !filtersOpen) finder.current.focus();
                  else starFilter.current?.focus();
                }
              } : undefined}
              now={now}
              gameUpdate={scores.games[key]}
              scoreUnavailable={scores.failed || (!scores.loading && !scores.games[key])}
              conditions={conditions.games[key]}
              weatherLoading={conditions.loading}
              prediction={prediction}
              concealed={concealed?.has(key)}
              loading={isGameLoading}
              error={errorMessage}
              onClick={typeof onPredict === 'function' ? () => onPredict(matchup) : undefined}
              onPreview={onPreview}
              onReset={typeof onReset === 'function' ? () => onReset(matchup) : undefined}
            />
          );
        })}
      </div>
      <p className="team-grid__sources">
        Scores from <a href="https://www.espn.com/nfl/scoreboard" target="_blank" rel="noreferrer">ESPN</a>
        {' · '}Weather from <a href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo</a> and ESPN
      </p>
    </section>
  );
}
