// File: frontend/src/components/Card/TeamGrid.jsx
// Renders the weekly schedule grid, local slate filters, and delegates prediction actions to its parent.

import { useEffect, useState } from 'react';
import Card from './Card.jsx';
import {
  buildMatchupKey,
  getGameWeek,
  normalizeMatchup,
} from '../../utils/gameUtils.js';
import { gameMatchesSearch, kickoffStatus, kickoffTime } from '../../utils/matchupDisplay.js';
import './TeamGrid.css';

const STATUS_FILTERS = [
  { value: 'all', label: 'All games' },
  { value: 'open', label: 'Needs prediction' },
  { value: 'predicted', label: 'Predicted' },
  { value: 'error', label: 'Needs retry' },
];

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
  week,
  games = [],
  isLoading = false,
  predictions = {},
  loading = {},
  errors = {},
  onPredict,
  onReset,
  onPredictAll,
  isBulkLoading = false,
} = {}) {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [kickoffFilter, setKickoffFilter] = useState('all');
  const safeGames = Array.isArray(games) ? games : [];
  const now = useKickoffClock(safeGames);
  const rows = safeGames.map((game) => ({
    game,
    status: getGameStatus(game, predictions, loading, errors),
    kickoff: kickoffStatus(game.kickoff, now),
  }));
  const predictedCount = rows.filter((row) => row.status === 'predicted').length;
  const runningCount = rows.filter((row) => row.status === 'loading').length;
  const visible = rows.filter(({ game, status, kickoff }) =>
    (kickoffFilter === 'all' || kickoffFilter === kickoff) &&
    (statusFilter === 'all' || statusFilter === status) &&
    gameMatchesSearch(game, searchQuery)
  );
  const filteredGames = visible.map(({ game }) => game);
  const visiblePending = visible.filter(({ status }) => status === 'open').map(({ game }) => game);
  const retryableGames = visible.filter(({ status, game }) =>
    status === 'error' && !predictions?.[buildMatchupKey(game)]
  ).map(({ game }) => game);
  const hasActiveFilters = Boolean(searchQuery.trim()) || statusFilter !== 'all' || kickoffFilter !== 'all';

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
      <header className="team-grid__header">
        <div className="team-grid__summary">
          <h2 className="team-grid__title">Matchups</h2>
          <p className="team-grid__subtitle" aria-live="polite">
            {predictedCount} of {safeGames.length} predicted
            {runningCount > 0 && ` · ${runningCount} running`}
            {hasActiveFilters && ` · ${filteredGames.length} shown`}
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
            {isBulkLoading ? 'Predicting…' : hasActiveFilters ? 'Predict visible' : 'Predict remaining'}
          </button>
        </div>
      </header>

      <div className="team-grid__tools" aria-label="Slate filters">
        <label className="team-grid__search">
          <span>Search teams</span>
          <input
            type="search"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Escape') setSearchQuery('');
            }}
            placeholder="Try Bills, KC @ BUF or a stadium"
            aria-label="Search games by team or stadium"
          />
        </label>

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
            <option value="upcoming">Upcoming</option>
            <option value="past">Kickoff passed</option>
            {(kickoffFilter === 'unknown' || rows.some((row) => row.kickoff === 'unknown')) && <option value="unknown">Time TBD</option>}
          </select>
        </label>

        {hasActiveFilters ? (
          <button
            type="button"
            className="team-grid__btn team-grid__btn--ghost"
            onClick={() => {
              setSearchQuery('');
              setStatusFilter('all');
              setKickoffFilter('all');
            }}
          >
            Clear filters
          </button>
        ) : null}
      </div>

      {filteredGames.length === 0 ? (
        <div className="team-grid__empty team-grid__empty--filtered" role="status">
          <strong>No games match these filters.</strong>
          <p className="team-grid__empty-text">
            Choose Clear filters to see all games this week.
          </p>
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
              now={now}
              prediction={prediction}
              loading={isGameLoading}
              error={errorMessage}
              index={index}
              onClick={typeof onPredict === 'function' ? () => onPredict(matchup) : undefined}
              onReset={typeof onReset === 'function' ? () => onReset(matchup) : undefined}
            />
          );
        })}
      </div>
    </section>
  );
}
