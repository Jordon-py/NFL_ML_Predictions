import React, { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { buildMatchupKey } from "../utils/gameUtils";
import { hasPick } from "../utils/personalScores";
import { useScorePrompt } from "./ScorePick";
import { PickRecord, PickComparison } from "./PickComparison";
import { gameMatchesSearch } from "../utils/matchupDisplay.js";

const PAGE_SIZE = 12;
const savedTime = new Intl.DateTimeFormat(undefined, {
  month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit",
});

function toDateOrNull(value) {
  if (value == null) return null;
  const date = value instanceof Date ? value : new Date(value);
  return Number.isNaN(date.getTime()) ? null : date;
}

function toFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatPercent(value) {
  return typeof value === "number" ? `${Math.round(value * 100)}%` : "n/a";
}

function buildGameLabel(event, index) {
  if (!event) return `prediction-${index}`;
  const season = event.season ?? "";
  const week = event.week != null ? `W${event.week}` : "";
  const away = event.away_team || "away";
  const home = event.home_team || "home";
  return `${season} ${week} ${away}@${home}`.trim();
}

function buildReadableMatchup(event) {
  const away = event?.away_team || "Away";
  const home = event?.home_team || "Home";
  return {
    away,
    home,
    meta: [event?.season, event?.week != null ? `Week ${event.week}` : null]
      .filter(Boolean)
      .join(" • "),
  };
}

function normalizeHistoryRow(event, index) {
  const predictedHome = toFiniteNumber(event?.home_score);
  const predictedAway = toFiniteNumber(event?.away_score);
  const actualHome = toFiniteNumber(event?.final_home_score);
  const actualAway = toFiniteNumber(event?.final_away_score);
  const homeWinProbability = toFiniteNumber(event?.home_win_probability);
  const awayWinProbability = toFiniteNumber(event?.away_win_probability);
  const predictedDiff =
    predictedHome != null && predictedAway != null ? predictedHome - predictedAway : null;
  const actualDiff =
    actualHome != null && actualAway != null ? actualHome - actualAway : null;
  const resolved = actualHome != null && actualAway != null;
  const predictedHomeWins =
    homeWinProbability != null || awayWinProbability != null
      ? (homeWinProbability ?? 0) >= (awayWinProbability ?? 0)
      : predictedDiff != null
        ? predictedDiff >= 0
        : null;
  const actualHomeWins = resolved && actualDiff !== 0 ? actualDiff > 0 : null;
  const correct = actualHomeWins != null && predictedHomeWins != null
    ? predictedHomeWins === actualHomeWins
    : null;
  const projectedTotal = predictedDiff != null ? predictedHome + predictedAway : null;
  const totalMiss = resolved && projectedTotal != null
    ? Math.abs(actualHome + actualAway - projectedTotal)
    : null;

  return {
    id: `${event?.game_id || buildGameLabel(event, index)}-${event?.ts || event?.timestamp || ""}-${index}`,
    timestamp: toDateOrNull(event?.ts || event?.timestamp || event?.time || null),
    label: buildGameLabel(event, index),
    game: event ?? {},
    kind: event?.kind,
    matchup: buildReadableMatchup(event),
    predictedHome,
    predictedAway,
    actualHome,
    actualAway,
    predictedDiff,
    confidence:
      homeWinProbability != null || awayWinProbability != null
        ? Math.max(homeWinProbability ?? 0, awayWinProbability ?? 0)
        : null,
    predictedHomeWins,
    actualDiff,
    totalMiss,
    resolved,
    correct,
  };
}

function SummaryTile({ label, value, detail }) {
  return (
    <article className="history-chart__summaryTile">
      <span className="history-chart__summaryLabel">{label}</span>
      <strong className="history-chart__summaryValue">{value}</strong>
      {detail ? <span className="history-chart__summaryDetail">{detail}</span> : null}
    </article>
  );
}

export default function HistoryChart({ history = [], summary = null, schedule, teamMeta, onSavePick, onSync, syncing }) {
  const [statsOpen, setStatsOpen] = useState(false);
  const [offer, prompt] = useScorePrompt(onSavePick, true);
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 15000);
    return () => clearInterval(timer);
  }, []);
  const [filter, setFilter] = useState("all");
  const search = useRef(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [sortConfig, setSortConfig] = useState({ key: "date", direction: "desc" });
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);
  const historyItems = Array.isArray(history) ? history : [];

  const clearSearch = () => {
    setSearchQuery("");
    setVisibleCount(PAGE_SIZE);
    search.current?.focus();
  };

  const rows = useMemo(() => {
    const starts = new Map(schedule?.map(g => [buildMatchupKey(g), g.kickoff]));
    return historyItems.map((event, index) => normalizeHistoryRow({
      ...event, kickoff: event.kickoff ?? starts.get(buildMatchupKey(event)),
    }, index));
  }, [historyItems, schedule]);
  const picks = historyItems.filter(game => game.kind !== "replay" && hasPick(game));

  const filteredAndSortedRows = useMemo(() => {
    let result = rows;

    // Status Filter
    if (filter === "resolved") result = result.filter((row) => row.resolved);
    if (filter === "pending") result = result.filter((row) => !row.resolved);

    if (filter === "mine") result = result.filter(row => hasPick(row.game));

    // Search Filter
    if (searchQuery.trim() !== "") {
      const q = searchQuery.trim().toLowerCase();
      const week = q.match(/^(?:w(?:eek)?\s*)?(\d{1,2})$/);
      result = result.filter((row) => week
        ? Number(row.game.week) === Number(week[1])
        : gameMatchesSearch(row.game, q) || row.label.toLowerCase().includes(q)
      );
    }

    const sortValue = (row) => {
      if (sortConfig.key === "margin") {
        return row.actualDiff != null && row.predictedDiff != null
          ? Math.abs(row.actualDiff - row.predictedDiff)
          : null;
      }
      if (sortConfig.key === "total") return row.totalMiss;
      if (sortConfig.key === "confidence") return row.confidence;
      return row.timestamp?.getTime() ?? null;
    };
    result = [...result].sort((a, b) => {
      const first = sortValue(a);
      const second = sortValue(b);
      if (first == null) return second == null ? 0 : 1;
      if (second == null) return -1;
      return sortConfig.direction === "asc" ? first - second : second - first;
    });

    return result;
  }, [filter, searchQuery, sortConfig, rows]);

  const displayRows = filteredAndSortedRows.slice(0, visibleCount);
  const resolvedCount =
    typeof summary?.resolved_games === "number"
      ? summary.resolved_games
      : rows.filter((row) => row.resolved).length;
  const totalPredictions =
    typeof summary?.total_predictions === "number" ? summary.total_predictions : rows.length;
  const winRate = typeof summary?.win_rate === "number" ? `${Math.round(summary.win_rate * 100)}%` : "n/a";
  const avgSpreadError =
    typeof summary?.avg_abs_spread_error === "number"
      ? `${summary.avg_abs_spread_error.toFixed(1)} pts`
      : "n/a";
  const pendingPicks = picks.filter(game =>
    !Number.isFinite(game.final_home_score) || !Number.isFinite(game.final_away_score)
  ).length;
  const header = (
    <header className="history-chart__header">
      <div>
        <h1><span>Prediction </span>History</h1>
        <small>{totalPredictions} saved{pendingPicks > 0 &&
          ` · ${pendingPicks} ${pendingPicks === 1 ? 'pick' : 'picks'} pending`}</small>
      </div>
      <div className="history-actions">
        {rows.length > 0 && <button type="button" aria-label="Model stats" aria-expanded={statsOpen} aria-controls="model-stats"
          onClick={() => setStatsOpen(!statsOpen)}>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V9m8 11V4m8 16v-6" /></svg>
          <span><span>Model </span>stats</span>
        </button>}
        {onSync && <button type="button" aria-label="Sync history" title="Sync history"
          disabled={syncing} aria-busy={syncing} onClick={onSync}>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M20 10a8.2 8.2 0 0 0-14-4L3 9m0-6v6h6m-5 5a8.2 8.2 0 0 0 14 4l3-3m0 6v-6h-6" />
          </svg>
          <span>{syncing ? 'Syncing…' : 'Sync'}</span>
        </button>}
      </div>
    </header>
  );
  if (rows.length === 0) {
    return (
      <section className="history-chart score-history">
        {header}
        <div className="history-chart__empty">
          <strong>No saved predictions yet.</strong>
          <p>Generate a prediction to save it to this profile.</p>
          <Link className="history-chart__emptyAction" to="/app">Go to dashboard</Link>
        </div>
      </section>
    );
  }

  return (
    <section className="history-chart score-history">
      {header}
      {prompt}
      <div className="model-record" id="model-stats" hidden={!statsOpen}>
        <p>Only pregame forecasts count toward accuracy. Replays are for review.</p>
        <section className="history-chart__summary" aria-label="History summary">
          <SummaryTile label="Resolved" value={resolvedCount} detail="Final scores" />
          <SummaryTile label="Win rate" value={winRate} detail="Correct picks" />
          <SummaryTile label="Spread error" value={avgSpreadError} detail="Avg. margin miss" />
          <SummaryTile
            label="Confidence"
            value={formatPercent(summary?.avg_confidence ?? null)}
            detail="Avg. win chance"
          />
        </section>
      </div>
      {picks.length > pendingPicks && <PickRecord games={picks} />}

      <div className="history-chart__toolbar">
        <div className="history-chart__search">
          <div className="history-chart__searchWrapper">
            <input
              ref={search}
              type="text"
              placeholder="Team or week (W16)"
              onKeyDown={(event) => {
                if (event.key === "Escape") clearSearch();
              }}
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setVisibleCount(PAGE_SIZE);
              }}
              className="history-chart__searchInput"
              aria-label="Search predictions by team or week"
            />
            {searchQuery && (
              <button
                type="button"
                className="history-chart__clearSearch"
                onClick={clearSearch}
                aria-label="Clear search"
              >
                ✕
              </button>
            )}
          </div>
        </div>

        <div className="history-chart__controls">
          <svg viewBox="0 0 24 24" className="history-sort-icon" aria-hidden="true">
            <path d="M7 20V4m-4 4 4-4 4 4m6-4v16m-4-4 4 4 4-4" />
          </svg>
          <select
            className="history-chart__sortSelect"
            value={`${sortConfig.key}-${sortConfig.direction}`}
            onChange={(e) => {
              const [key, direction] = e.target.value.split("-");
              setSortConfig({ key, direction });
              setVisibleCount(PAGE_SIZE);
            }}
            aria-label="Sort predictions"
          >
            <option value="date-desc">Newest First</option>
            <option value="date-asc">Oldest First</option>
            <option value="confidence-desc">Highest Confidence</option>
            <option value="confidence-asc">Lowest Confidence</option>
            <option value="margin-asc">Most Accurate (Margin)</option>
            <option value="margin-desc">Largest margin miss</option>
            <option value="total-desc">Largest total miss</option>
          </select>
        </div>

        <div className="history-chart__filters" role="group" aria-label="History filters">
          {[
            { key: "all", label: "All" },
            { key: "resolved", label: "Resolved" },
            { key: "pending", label: "Pending" },
            ...(picks.length ? [{ key: "mine", label: "My picks" }] : []),
          ].map((option) => (
            <button
              key={option.key}
              aria-pressed={filter === option.key}
              type="button"
              className={`history-chart__filter ${filter === option.key ? "is-active" : ""}`}
              onClick={() => {
                setFilter(option.key);
                setVisibleCount(PAGE_SIZE);
              }}
            >
              {option.label}
            </button>
          ))}
        </div>
        <p className="history-chart__toolbarText" role="status"
          hidden={displayRows.length === rows.length}>
          Showing {displayRows.length} of {filteredAndSortedRows.length}
        </p>
      </div>

      <div className="history-chart__grid">
        {displayRows.map((row) => {
          const resultLabel = row.kind === "replay" ? "Replay" : !row.resolved ? "Pending" : row.actualDiff === 0 ? "Tie"
            : row.correct == null ? "Final" : row.correct ? "Correct" : "Missed";
          const marginMiss = row.actualDiff != null && row.predictedDiff != null
            ? `${Math.abs(row.actualDiff - row.predictedDiff).toFixed(1)} pts`
            : "n/a";
          const predictedWinner = row.predictedHomeWins == null ? "n/a"
            : row.predictedHomeWins ? row.matchup.home : row.matchup.away;
          const confidencePercent =
            typeof row.confidence === "number" ? Math.round(row.confidence * 100) : null;
          return (
            <article key={row.id} className="history-card" aria-label={row.label}>
              <PickComparison row={row} status={resultLabel} teamMeta={teamMeta}
                offer={onSavePick && offer} now={now}>
                {row.predictedHomeWins != null && (
                  <p className="history-card__pick">
                    Model pick <strong>{predictedWinner}{confidencePercent != null ? ` · ${confidencePercent}%` : ""}</strong>
                  </p>
                )}
              </PickComparison>
              {row.resolved && row.totalMiss != null && (
                <details className="history-card__details">
                  <summary>Score details</summary>
                  <dl>
                    <div><dt>Margin miss</dt><dd>{marginMiss}</dd></div>
                    <div><dt>Total miss</dt><dd>{row.totalMiss.toFixed(1)} pts</dd></div>
                  </dl>
                </details>
              )}
              {row.timestamp && <time className="history-card__date" dateTime={row.timestamp.toISOString()}>
                Saved {savedTime.format(row.timestamp)}
              </time>}
            </article>
          );
        })}
        {displayRows.length === 0 && (
          <div className="history-chart__noResults">
            <strong>No matching predictions.</strong>
            <p>Try a team name or code, or clear your filters.</p>
            <button
              type="button"
              className="history-chart__moreButton"
              onClick={() => {
                clearSearch();
                setFilter("all");
              }}
            >
              Reset filters
            </button>
          </div>
        )}
      </div>

      {displayRows.length < filteredAndSortedRows.length ? (
        <div className="history-chart__footer">
          <button
            type="button"
            className="history-chart__moreButton"
            onClick={() => setVisibleCount((count) => count + PAGE_SIZE)}
          >
            Show more
          </button>
        </div>
      ) : null}
    </section>
  );
}
