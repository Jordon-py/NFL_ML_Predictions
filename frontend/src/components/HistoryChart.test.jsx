import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import HistoryChart from "./HistoryChart.jsx";
afterEach(cleanup);

it("matches the dashboard score while grading the unrounded forecast", () => {
  render(<HistoryChart history={[
    { away_team: "HOU", home_team: "PHI", away_score: 22.5951, home_score: 21.5951,
      final_away_score: 24, final_home_score: 21 },
    { away_team: "LV", home_team: "KC", away_score: 0 },
  ]} />);
  const scores = (name) => within(screen.getByRole('table', { name })).getAllByRole('row').slice(1)
    .map(row => within(row).getAllByRole('cell').map(cell => cell.textContent));
  expect(scores(/HOU at PHI/)).toEqual([['23', '24'], ['22', '21']]);
  expect(screen.getByText("0.8 pts")).toBeTruthy();
  expect(scores(/LV at KC/)).toEqual([['0', '—'], ['—', '—']]);
});

describe("HistoryChart", () => {
  it("renders summary metrics and filters resolved predictions", () => {
    render(
      <HistoryChart
        summary={{
          total_predictions: 2,
          resolved_games: 1,
          win_rate: 1,
          avg_abs_spread_error: 2.5,
          avg_confidence: 0.68,
        }}
        history={[
          {
            ts: "2026-03-20T00:00:00.000Z",
            season: 2025,
            week: 1,
            home_team: "BUF",
            away_team: "KC",
            home_score: 24,
            away_score: 20,
            home_win_probability: 0.68,
            away_win_probability: 0.32,
            final_home_score: 27,
            final_away_score: 20,
          },
          {
            ts: "2026-03-22T00:00:00.000Z",
            season: 2025,
            week: 2,
            home_team: "PHI",
            away_team: "DAL",
            home_score: 21,
            away_score: 24,
            home_win_probability: 0.41,
            away_win_probability: 0.59,
          },
        ]}
      />
    );

    const stats = screen.getByRole("button", { name: "Model stats" });
    expect(stats.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(stats);
    expect(stats.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByRole("region", { name: "History summary" })).toBeTruthy();
    expect(screen.getAllByText("Resolved").length).toBeGreaterThan(0);
    expect(screen.getByText("100%")).toBeTruthy();
    expect(screen.getByText("2.5 pts")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Resolved" }));

    expect(screen.getByRole("article", { name: /KC@BUF/ })).toBeTruthy();
    expect(screen.queryByRole("article", { name: /DAL@PHI/ })).toBeNull();
  });
});

it("shows away-first scores, reports ties, and sorts total misses ahead of pending games", () => {
  render(<HistoryChart history={[
    { away_team: "KC", home_team: "BUF", away_score: 23, home_score: 27 },
    { away_team: "DAL", home_team: "PHI", away_score: 14, home_score: 24, final_away_score: 24, final_home_score: 24, ts: "2026-01-01" },
    { away_team: "NYG", home_team: "WAS", away_score: 14, home_score: 17, final_away_score: 14, final_home_score: 20, ts: "2026-02-01" },
  ]} />);
  fireEvent.change(screen.getByRole("combobox", { name: "Sort predictions" }), { target: { value: "total-desc" } });
  const [first, , last] = screen.getAllByRole("article").slice(-3);
  expect(within(first).getAllByRole('cell').map(cell => cell.textContent)).toEqual(['14', '24', '24', '24']);
  expect(within(first).queryByRole('img', { name: 'Winner' })).toBeNull();
  expect(first.textContent).toContain("Tie");
  expect(first.textContent).toContain("Total miss10.0 pts");
  expect(last.textContent).toContain("Pending");
});

it("finds team names, matchup aliases and week codes, then restores results with Escape", () => {
  render(<HistoryChart history={[
    { season: 2026, week: 16, away_team: "LA", home_team: "NE", away_score: 17, home_score: 24 },
    { season: 2026, week: 15, away_team: "NYG", home_team: "BUF", away_score: 13, home_score: 22 },
  ]} />);
  const search = screen.getByLabelText("Search predictions by team or week");
  for (const query of ["Rams at Patriots", "LAR @ NE", "NE", "W16"]) {
    fireEvent.change(search, { target: { value: query } });
    expect(screen.getByRole("article", { name: /LA@NE/ })).toBeTruthy();
    expect(screen.queryByRole("article", { name: /NYG@BUF/ })).toBeNull();
  }
  fireEvent.keyDown(search, { key: "Escape" });
  expect(screen.getByRole("article", { name: /NYG@BUF/ })).toBeTruthy();
  expect(screen.queryByText("Score details")).toBeNull();
});

it("keeps replay labels and shows error metrics only in the expanded score details", () => {
  render(<HistoryChart history={[{
    away_team: "LV", home_team: "KC", kind: "replay", away_score: 14, home_score: 27,
    final_away_score: 17, final_home_score: 30,
  }]} />);
  expect(screen.getByText("Replay")).toBeTruthy();
  expect(screen.queryByText("Correct")).toBeNull();
  const toggle = screen.getByText("Score details");
  const details = toggle.closest("details");
  expect(details.open).toBe(false);
  fireEvent.click(toggle);
  expect(details.open).toBe(true);
  expect(details.textContent).toContain("Margin miss0.0 pts");
  expect(details.textContent).toContain("Total miss6.0 pts");
});

it("distinguishes Week 1 from Week 10 and retains the home and away labels", () => {
  render(<HistoryChart history={[
    { week: 1, away_team: "KC", home_team: "BUF", final_away_score: 0, final_home_score: 3 },
    { week: 10, away_team: "DAL", home_team: "PHI" },
  ]} />);
  for (const q of ["week 1", "W1", "1"]) {
    fireEvent.change(screen.getByLabelText("Search predictions by team or week"), { target: { value: q } });
    expect(screen.getAllByRole("table")).toHaveLength(1);
    expect(screen.getByRole("rowheader", { name: "Kansas City Chiefs, away" })).toBeTruthy();
    const home = screen.getByRole("rowheader", { name: "Buffalo Bills, home" });
    expect(within(home.closest('tr')).getByRole('img', { name: 'Winner' })).toBeTruthy();
  }
});
