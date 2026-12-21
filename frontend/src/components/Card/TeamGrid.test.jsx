import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import TeamGrid from "./TeamGrid.jsx";
import Card from "./Card.jsx";

const games = [
  {
    season: 2025,
    week: 1,
    away_team: "KC",
    away_abbr: "KC",
    home_team: "BUF",
    home_abbr: "BUF",
    stadium: "Highmark Stadium",
    kickoff: "2025-09-07T20:25:00Z",
  },
  {
    season: 2025,
    week: 1,
    away_team: "DAL",
    away_abbr: "DAL",
    home_team: "PHI",
    home_abbr: "PHI",
    stadium: "Lincoln Financial Field",
    kickoff: "2025-09-07T17:00:00Z",
  },
];

afterEach(() => {
  cleanup();
});

describe("TeamGrid slate filters", () => {
  it("filters by team search and predicts only the visible slate", () => {
    const onPredictAll = vi.fn();

    render(<TeamGrid week={1} games={games} onPredictAll={onPredictAll} />);

    fireEvent.change(screen.getByLabelText("Search games by team or stadium"), {
      target: { value: "DAL" },
    });

    expect(screen.queryByText("Buffalo Bills")).toBeNull();
    expect(screen.getByText("Philadelphia Eagles")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Predict visible" }));

    expect(onPredictAll).toHaveBeenCalledTimes(1);
    expect(onPredictAll.mock.calls[0][0]).toHaveLength(1);
    expect(onPredictAll.mock.calls[0][0][0].away_team).toBe("DAL");
  });

  it("filters by prediction status", () => {
    const predictions = {
      "2025-1-BUF-KC": {
        home_score: 27,
        away_score: 20,
        home_win_probability: 0.7,
        away_win_probability: 0.3,
      },
    };

    render(<TeamGrid week={1} games={games} predictions={predictions} />);

    fireEvent.change(screen.getByLabelText("Filter games by prediction state"), {
      target: { value: "open" },
    });

    expect(screen.queryByText("Buffalo Bills")).toBeNull();
    expect(screen.getByText("Philadelphia Eagles")).toBeTruthy();
  });

  it("normalizes Rams schedule aliases before prediction", () => {
    const onPredict = vi.fn();
    const ramsGame = {
      season: 2026,
      week: 1,
      away_team: "SF",
      away_abbr: "SF",
      home_team: "LA",
      home_abbr: "LA",
      home_name: "Los Angeles Rams",
      away_name: "San Francisco 49ers",
    };

    render(<TeamGrid week={1} games={[ramsGame]} onPredict={onPredict} />);

    expect(screen.getByText("LAR")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Generate prediction" }));

    expect(onPredict).toHaveBeenCalledTimes(1);
    expect(onPredict.mock.calls[0][0].home_team).toBe("LAR");
    expect(onPredict.mock.calls[0][0].home_abbr).toBe("LAR");
  });

  it("renders Gemma expert reasoning from the prediction response", async () => {
    const expertReasoning =
      "Kansas City's road efficiency keeps this close. Buffalo's home win profile and healthier defensive context support the edge. The calibrated model projection is strongest at 27-23 with a 64% Bills confidence.";
    const predictions = {
      "2025-1-BUF-KC": {
        game_id: "2025_01_KC_BUF",
        home_score: 27,
        away_score: 23,
        home_win_probability: 0.64,
        away_win_probability: 0.36,
        prediction_source: "gemma_cloud_expert_calibrated",
        expert_reasoning: expertReasoning,
        expert_prediction: {
          used_llm: true,
          reasoning: expertReasoning,
        },
      },
    };

    render(<TeamGrid week={1} games={games} predictions={predictions} />);

    const scorecard = screen.getByRole("table", { name: "Forecast and result by team" });
    const away = within(scorecard).getByRole("row", { name: /KC 36% 23/ });
    const home = within(scorecard).getByRole("row", { name: /BUF 64% 27/ });
    expect(within(away).getByRole("cell", { name: "36%" })).toBeTruthy();
    expect(within(home).getByRole("cell", { name: "27" })).toBeTruthy();
    expect(screen.getByText("50 pts")).toBeTruthy();

    const commentary = screen.getByText("AI commentary").closest("details");
    expect(commentary.open).toBe(false);
    commentary.open = true;
    expect(await screen.findByText(/Buffalo's home win profile/)).toBeTruthy();

  });
});

it("retries only failures visible under the current filter", () => {
  const onPredictAll = vi.fn();
  render(<TeamGrid games={games} onPredictAll={onPredictAll}
    errors={{ "2025-1-BUF-KC": "offline", "2025-1-PHI-DAL": "offline" }} />);
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "PHI" } });
  fireEvent.click(screen.getByRole("button", { name: "Retry 1 failed" }));
  expect(onPredictAll.mock.lastCall[0].map((game) => game.home_team)).toEqual(["PHI"]);
});

it("distinguishes a historical forecast from a pregame forecast", () => {
  render(<TeamGrid games={games} onPredict={vi.fn()} />);
  expect(screen.getAllByRole("button", { name: "Run historical forecast" })).toHaveLength(2);
  expect(screen.getAllByText("A forecast run now is not a pregame prediction.")).toHaveLength(2);
  expect(screen.queryByRole("button", { name: "Generate prediction" })).toBeNull();
});

it("separates observed finals from projected values without inventing missing metrics", () => {
  const game = games[0];
  const prediction = { home_score: 0, away_score: 21, away_win_probability: 1 };
  const view = render(<Card matchup={game} prediction={prediction} />);
  const table = screen.getByRole("table", { name: "Forecast and result by team" });
  expect(within(table).queryByRole("columnheader", { name: "Final" })).toBeNull();
  expect(within(table).getByRole("cell", { name: "0" })).toBeTruthy();
  expect(within(table).getByRole("cell", { name: "—" })).toBeTruthy();
  view.rerender(<Card matchup={game} prediction={prediction} actualScore={{ away_score: 22, home_score: 6 }} />);
  expect(within(table).getByRole("columnheader", { name: "Final" })).toBeTruthy();
  const home = within(table).getByRole("row", { name: /BUF .* 0 6/ });
  expect(within(home).getByRole("cell", { name: "6" })).toBeTruthy();
});

it("jumps to and focuses a visible game without starting a prediction", () => {
  const onPredict = vi.fn();
  render(<TeamGrid games={games} onPredict={onPredict} />);
  const select = screen.getByRole("combobox", { name: "Jump to matchup" });
  const jump = screen.getByRole("button", { name: "Go to game" });
  expect(jump.disabled).toBe(true);
  fireEvent.change(select, { target: { value: "2025-1-PHI-DAL" } });
  expect(jump.disabled).toBe(false);
  fireEvent.submit(jump.closest("form"));
  expect(document.activeElement).toBe(screen.getByRole("article", { name: "Dallas Cowboys at Philadelphia Eagles" }));
  expect(onPredict).not.toHaveBeenCalled();
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "BUF" } });
  expect(screen.queryByRole("combobox", { name: "Jump to matchup" })).toBeNull();
});
