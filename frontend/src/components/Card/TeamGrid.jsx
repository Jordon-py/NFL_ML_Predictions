// File: frontend/src/components/Card/TeamGrid.jsx
// Renders the weekly schedule grid, local slate filters, and delegates prediction actions to its parent.

import { useMemo, useState } from 'react';
import Card from './Card.jsx';
import {
  buildMatchupKey,
  getGameWeek,
  normalizeMatchup,
} from '../../utils/gameUtils.js';
import './TeamGrid.css';

const STATUS_FILTERS = [
  { value: 'all', label: 'All games' },
  { value: 'open', label: 'Needs prediction' },
  { value: 'predicted', label: 'Predicted' },
  { value: 'error', label: 'Needs retry' },
];

const normalizeSearchText = (value) => (value ?? '').toString().trim().toLowerCase();

function getGameStatus(game, predictions, loading, errors) {
  const key = buildMatchupKey(game);
  if (!key) return 'open';
  if (loading?.[key]) return 'loading';
  if (errors?.[key]) return 'error';
  if (predictions?.[key]) return 'predicted';
  return 'open';
}

function gameMatchesSearch(game, query) {
  const normalizedQuery = normalizeSearchText(query);
  if (!normalizedQuery) return true;

  const matchup = normalizeMatchup(game);
  const haystack = [
    matchup.away_team,
    matchup.home_team,
    matchup.away_name,
    matchup.home_name,
    game?.away_abbr,
    game?.home_abbr,
    game?.away_team,
    game?.home_team,
    game?.stadium,
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();

  return haystack.includes(normalizedQuery);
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
  week = 10,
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
  const safeGames = Array.isArray(games) ? games : [];
  const predictedCount = safeGames.filter((game) =>
    getGameStatus(game, predictions, loading, errors) === 'predicted',
  ).length;
  const filteredGames = useMemo(
    () =>
      safeGames.filter((game) => {
        const matchesSearch = gameMatchesSearch(game, searchQuery);
        const gameStatus = getGameStatus(game, predictions, loading, errors);
        const matchesStatus =
          statusFilter === 'all' ||
          (statusFilter === 'open' && gameStatus === 'open') ||
          (statusFilter === 'predicted' && gameStatus === 'predicted') ||
          (statusFilter === 'error' && gameStatus === 'error');
        return matchesSearch && matchesStatus;
      }),
    [safeGames, searchQuery, statusFilter, predictions, loading, errors]
  );
  const visiblePending = filteredGames.filter((game) =>
    getGameStatus(game, predictions, loading, errors) === 'open',
  );
  const retryableGames = filteredGames.filter((game) => {
    const key = buildMatchupKey(game);
    return Boolean(key && errors?.[key] && !predictions?.[key] && !loading?.[key]);
  });
  const hasActiveFilters = Boolean(searchQuery.trim()) || statusFilter !== 'all';

  // Prefer explicit week; fall back to first game; default to 10 as safe placeholder.
  const safeWeek = week ?? getGameWeek(safeGames[0]) ?? 10;

  // 1. Global "isLoading" state: show skeleton/spinner and skip the grid entirely.
  if (isLoading) {
    return (
      <section className="team-grid" aria-busy="true">
        <header className="team-grid__header">
          <h2 className="team-grid__title">Week {safeWeek} Games</h2>
          <p className="team-grid__subtitle">Loading schedule, team context, and prediction state...</p>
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
            No games found for Week {safeWeek}. Try refreshing or checking your API.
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
        <div>
          <h2 className="team-grid__title">Matchups</h2>
          <p className="team-grid__subtitle" aria-live="polite">
            {filteredGames.length} of {safeGames.length} games · {predictedCount} predicted
          </p>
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
            placeholder="Team, code, or stadium"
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

        {hasActiveFilters ? (
          <button
            type="button"
            className="team-grid__btn team-grid__btn--ghost"
            onClick={() => {
              setSearchQuery('');
              setStatusFilter('all');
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
            Clear the search or switch status to All games to return to the full slate.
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
