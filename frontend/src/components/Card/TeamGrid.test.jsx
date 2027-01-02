import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import TeamGrid from "./TeamGrid.jsx";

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
  vi.useRealTimers();
  vi.restoreAllMocks();
  localStorage.clear();
});

const filtersButton = () => screen.getByRole("button", { name: "Filters & sort" });
function selectTeam(code) {
  const toggle = filtersButton();
  if (toggle.getAttribute("aria-expanded") === "false") fireEvent.click(toggle);
  const picker = screen.getByRole("group", { name: "Filter by team" });
  fireEvent.click(within(picker).getByRole("radio", { name: name => name.endsWith("(" + code + ")") }));
}

describe("TeamGrid slate filters", () => {
  it("filters by selected team and predicts only the visible slate", () => {
    const onPredictAll = vi.fn();

    render(<TeamGrid week={1} games={games} onPredictAll={onPredictAll} />);

    selectTeam("DAL");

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

    fireEvent.click(screen.getByRole("button", { name: "Filters & sort" }));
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

    const board = within(screen.getByRole("table", { name: "Forecast" }));
    expect(board.getByRole("columnheader", { name: "Projected score" })).toBeTruthy();
    expect(board.getByRole("columnheader", { name: "Win chance" })).toBeTruthy();
    expect(board.getByRole("row", { name: /KC.*36% 23/ })).toBeTruthy();
    expect(board.getByRole("row", { name: /BUF.*64% 27/ })).toBeTruthy();
    expect(screen.getByText("50 pts")).toBeTruthy();

    const details = screen.getByRole("button", { name: "Details" });
    const panel = document.getElementById(details.getAttribute("aria-controls"));
    expect(panel.hidden).toBe(true);
    expect(details.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(details);
    expect(panel.hidden).toBe(false);
    expect(within(panel).getByRole("heading", { name: "AI commentary" })).toBeTruthy();
    expect(await within(panel).findByText(/Buffalo's home win profile/)).toBeTruthy();

  });
});

it("retries only failures visible under the current filter", () => {
  const onPredictAll = vi.fn();
  render(<TeamGrid games={games} onPredictAll={onPredictAll}
    errors={{ "2025-1-BUF-KC": "offline", "2025-1-PHI-DAL": "offline" }} />);
  selectTeam("PHI");
  fireEvent.click(screen.getByRole("button", { name: "Retry 1 failed" }));
  expect(onPredictAll.mock.lastCall[0].map((game) => game.home_team)).toEqual(["PHI"]);
});

it("distinguishes a historical forecast from a pregame forecast", () => {
  render(<TeamGrid games={games} onPredict={vi.fn()} />);
  expect(screen.getAllByRole("button", { name: "Run historical forecast" })).toHaveLength(2);
  expect(screen.getAllByText("A forecast run now is not a pregame prediction.")).toHaveLength(2);
  expect(screen.queryByRole("button", { name: "Generate prediction" })).toBeNull();
});

it("offers all 32 teams, matches either side and clears just the team selection", () => {
  render(<TeamGrid games={games} />);
  expect(screen.queryByRole("searchbox")).toBeNull();
  expect(screen.queryByRole("radio")).toBeNull();
  selectTeam("BUF");
  expect(screen.getAllByRole("radio")).toHaveLength(32);
  expect(screen.getByRole("radio", { name: "Buffalo Bills (BUF)" }).checked).toBe(true);
  expect(screen.getAllByRole("article")).toHaveLength(1);
  selectTeam("KC");
  expect(screen.getByText("Buffalo Bills")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Filter games by prediction state"), { target: { value: "open" } });
  selectTeam("LV");
  expect(screen.getByText("No games match these filters.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "All teams" }));
  expect(screen.getByLabelText("Filter games by prediction state").value).toBe("open");
  expect(screen.getAllByRole("article")).toHaveLength(2);
  expect(screen.queryByRole("radio", { checked: true })).toBeNull();
});

it("matches legacy schedule codes with current team tiles", () => {
  render(<TeamGrid games={[
    { ...games[0], home_abbr: "NYJ", away_abbr: "BUF" },
    { ...games[1], home_abbr: "WSH", away_abbr: "LA" },
  ]} />);
  for (const code of ["WAS", "LAR"]) {
    selectTeam(code);
    expect(screen.getAllByRole("article")).toHaveLength(1);
    expect(within(screen.getByRole("article")).getByText("Washington Commanders")).toBeTruthy();
  }
});

it("filters future games, scopes bulk actions, and updates automatically when kickoff passes", () => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date("2025-09-07T20:24:59Z"));
  const onPredictAll = vi.fn();
  render(<TeamGrid games={games} onPredictAll={onPredictAll} />);
  fireEvent.click(screen.getByRole("button", { name: "Filters & sort" }));
  const select = screen.getByLabelText("Filter games by kickoff");
  fireEvent.change(select, { target: { value: "upcoming" } });
  expect(screen.getByText("Buffalo Bills")).toBeTruthy();
  expect(screen.queryByText("Dallas Cowboys")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Predict visible" }));
  expect(onPredictAll.mock.lastCall[0].map((game) => game.away_team)).toEqual(["KC"]);
  act(() => { vi.advanceTimersByTime(1000); });
  expect(screen.queryAllByRole("article")).toHaveLength(0);
  expect(screen.getByRole("button", { name: "Predict visible" }).disabled).toBe(true);
  fireEvent.change(select, { target: { value: "past" } });
  expect(screen.getAllByText("Kickoff passed", { selector: "article small" })).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
  expect(select.value).toBe("all");
});

it("keeps undated games out of both time filters and displays a timezone on valid games", () => {
  const { container } = render(<TeamGrid games={[games[0], { ...games[1], kickoff: "invalid" }]} />);
  const date = container.querySelector("time");
  expect(date.dateTime).toBe(new Date(games[0].kickoff).toISOString());
  const local = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", timeZoneName: "short" });
  expect(date.textContent).toContain(local.format(new Date(games[0].kickoff)));
  fireEvent.click(screen.getByRole("button", { name: "Filters & sort" }));
  const select = screen.getByLabelText("Filter games by kickoff");
  for (const value of ["upcoming", "past"]) {
    fireEvent.change(select, { target: { value } });
    expect(screen.queryByText("Dallas Cowboys")).toBeNull();
  }
  fireEvent.change(select, { target: { value: "unknown" } });
  expect(screen.getByText("Kickoff TBD")).toBeTruthy();
  expect(screen.getAllByRole("article")).toHaveLength(1);
});

it("keeps the selected team and scoped bulk action when filters close", () => {
  const onPredictAll = vi.fn();
  render(<TeamGrid games={games} onPredictAll={onPredictAll} />);
  const find = filtersButton();
  selectTeam("BUF");
  fireEvent.click(screen.getByRole("button", { name: "Done" }));
  expect(find.getAttribute("aria-expanded")).toBe("false");
  expect(document.activeElement).toBe(find);
  expect(screen.queryByRole("radio")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Predict visible" }));
  expect(onPredictAll.mock.lastCall[0].map(game => game.home_team)).toEqual(["BUF"]);
  fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
  expect(screen.getAllByRole("article")).toHaveLength(2);
  fireEvent.click(find);
  fireEvent.keyDown(screen.getByRole("radio", { name: "Buffalo Bills (BUF)" }), { key: "Escape" });
  expect(find.getAttribute("aria-expanded")).toBe("false");
});

it("shows weekly progress even when filters hide completed games", () => {
  const props = { games, predictions: { "2025-1-BUF-KC": { home_score: 17 } } };
  const { rerender } = render(<TeamGrid {...props} loading={{ "2025-1-PHI-DAL": true }} />);
  selectTeam("DAL");
  const bar = screen.getByRole("progressbar", { name: "Weekly predictions completed" });
  expect([bar.value, bar.max]).toEqual([1, 2]);
  expect(screen.getByText(/1 of 2 predicted/).textContent).toBe("1 of 2 predicted · 1 running · 1 shown");
  rerender(<TeamGrid {...props} predictions={{ ...props.predictions, "2025-1-PHI-DAL": { away_score: 14 } }} />);
  expect([bar.value, bar.max]).toEqual([2, 2]);
});

it("ranks raw projections, leaves incomplete games last and restores the original schedule", () => {
  const third = { season: 2025, week: 1, home_team: "SEA", away_team: "DET" };
  const schedule = [third, ...games];
  const predictions = {
    "2025-1-BUF-KC": { home_score: 24.4, away_score: 20.1, home_win_probability: .54 },
    "2025-1-PHI-DAL": { home_score: 23.9, away_score: 20.3, away_win_probability: .68 },
  };
  render(<TeamGrid games={schedule} predictions={predictions} />);
  const toggle = screen.getByRole("button", { name: "Filters & sort" });
  fireEvent.click(toggle);
  const select = screen.getByRole("combobox", { name: "Sort games" });
  const teams = () => screen.getAllByRole("article").map((el) => el.getAttribute("aria-label").split(" ")[0]);
  fireEvent.change(select, { target: { value: "close" } });
  expect(teams()).toEqual(["Dallas", "Kansas", "Detroit"]);
  fireEvent.change(select, { target: { value: "total" } });
  expect(teams()).toEqual(["Kansas", "Dallas", "Detroit"]);
  fireEvent.change(select, { target: { value: "confidence" } });
  expect(teams()).toEqual(["Dallas", "Kansas", "Detroit"]);
  fireEvent.keyDown(select, { key: "Escape" });
  expect(document.activeElement).toBe(toggle);
  expect(screen.queryByRole("combobox")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
  expect(teams()).toEqual(["Detroit", "Kansas", "Dallas"]);
  expect(document.activeElement).toBe(toggle);
  expect(schedule).toEqual([third, ...games]);
});

it("preserves a zero score and distinguishes missing forecast data from zero", () => {
  render(<TeamGrid games={[games[0]]} predictions={{
    "2025-1-BUF-KC": { home_score: 0, away_win_probability: 0 },
  }} />);
  const board = within(screen.getByRole("table", { name: "Forecast" }));
  expect(board.getByRole("row", { name: /KC.*0% —/ })).toBeTruthy();
  expect(board.getByRole("row", { name: /BUF.*— 0/ })).toBeTruthy();
  expect(screen.queryByRole("group", { name: "Projected score margin and total" })).toBeNull();
});

describe("Starred matchups", () => {
  const button = (name) => screen.getByRole("button", { name });

  it("limits bulk actions to starred games and restores focus when the last one leaves", () => {
    const onPredictAll = vi.fn();
    render(<TeamGrid profileId="first" games={games} onPredictAll={onPredictAll} />);
    fireEvent.click(button("Star KC at BUF"));
    fireEvent.click(button("Starred games, 1 this week"));
    expect(screen.queryByText("Philadelphia Eagles")).toBeNull();
    fireEvent.click(button("Predict visible"));
    expect(onPredictAll.mock.lastCall[0].map((game) => game.away_team)).toEqual(["KC"]);
    fireEvent.click(button("Star KC at BUF"));
    expect(screen.getByText("No starred games this week.")).toBeTruthy();
    expect(document.activeElement).toBe(button("Starred games, 0 this week"));
    expect(button("Predict visible").disabled).toBe(true);
    fireEvent.click(button("Clear filters"));
    expect(screen.getAllByRole("article")).toHaveLength(2);
  });

  it("restores stars by profile, season and week without storing the forecast", () => {
    const grid = (owner, schedule) => <TeamGrid key={owner} profileId={owner} games={schedule} />;
    const { rerender } = render(grid("first", games));
    fireEvent.click(button("Star DAL at PHI"));
    expect(JSON.parse(localStorage.getItem(localStorage.key(0)))).toEqual(["2025-1-PHI-DAL"]);
    rerender(grid("neon:second", games));
    expect(button("Star DAL at PHI").getAttribute("aria-pressed")).toBe("false");
    for (const changes of [{ week: 2 }, { season: 2026 }]) {
      rerender(grid("first", [{ ...games[1], ...changes }]));
      expect(button("Starred games, 0 this week")).toBeTruthy();
    }
    rerender(grid("first", games));
    expect(button("Star DAL at PHI").getAttribute("aria-pressed")).toBe("true");
  });

  it("does not confirm a failed storage write and allows retry", () => {
    render(<TeamGrid profileId="first" games={games} />);
    vi.spyOn(Storage.prototype, "setItem").mockImplementationOnce(() => {
      throw new DOMException("Full", "QuotaExceededError");
    });
    const star = button("Star KC at BUF");
    fireEvent.click(star);
    expect(screen.getByRole("alert").textContent).toMatch(/Could not update/);
    expect(star.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(star);
    expect(star.getAttribute("aria-pressed")).toBe("true");
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

it("uses displayed points for the margin, independently of complementary win chances", () => {
  const grid = (away, home) => <TeamGrid games={[games[0]]} predictions={{
    "2025-1-BUF-KC": { away_score: away, home_score: home, away_win_probability: .445, home_win_probability: .555 },
  }} />;
  const { rerender } = render(grid(20.5, 20.49));
  const summary = screen.getByRole("group", { name: "Projected score margin and total" });
  expect(within(summary).getByText("KC by 1")).toBeTruthy();
  expect(within(summary).getByText("41 pts")).toBeTruthy();
  expect(screen.getByRole("row", { name: /KC.*44% 21/ })).toBeTruthy();
  expect(screen.getByRole("row", { name: /BUF.*56% 20/ })).toBeTruthy();
  rerender(grid(20.4, 20.49));
  expect(within(summary).getByText("Even score")).toBeTruthy();
  expect(within(summary).getByText("40 pts")).toBeTruthy();
  rerender(grid(17, 27));
  expect(within(summary).getByText("BUF by 10")).toBeTruthy();
});
