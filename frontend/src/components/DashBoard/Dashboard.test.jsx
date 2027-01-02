import React from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Dashboard from "./Dashboard";
import * as client from "../../api/client.js";

vi.mock("../NavBar/NavBar.jsx", () => ({ default: () => null }));
vi.mock("../Card/TeamGrid.jsx", () => ({
  default: ({ games }) => <section aria-label="Matchups">{games.length} listed</section>,
}));

afterEach(cleanup);

describe("compact predictions dashboard", () => {
  it("opens Intelligence separately even when no matchups are available", () => {
    render(<Dashboard />);
    const link = screen.getByRole("link", { name: /NFL Predict Intelligence/i });
    expect(link.href).toBe("https://nfl-predict.fm-vegas.chatgpt.site/");
    expect(link.target).toBe("_blank");
    expect(link.relList.contains("noopener")).toBe(true);
  });

  it("keeps season/week selection and restores the upcoming schedule", () => {
    const loadScheduleForWeek = vi.fn();
    render(<Dashboard week={5} seasonContext={{ current_season: 2026 }} loadScheduleForWeek={loadScheduleForWeek} />);
    expect(screen.getByRole("heading", { name: "Week 5 predictions" })).toBeTruthy();
    expect(screen.queryByText(/may be unavailable/i)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Jump to week" }));
    fireEvent.change(screen.getByLabelText("Season"), { target: { value: "2025" } });
    fireEvent.change(screen.getByLabelText("Week"), { target: { value: "9" } });
    fireEvent.click(screen.getByRole("button", { name: "Show games" }));
    expect(loadScheduleForWeek).toHaveBeenLastCalledWith(2025, 9);

    expect(screen.queryByRole("button", { name: "Upcoming games" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Jump to week" }));
    fireEvent.click(screen.getByRole("button", { name: "Upcoming games" }));
    expect(loadScheduleForWeek).toHaveBeenLastCalledWith(null, null);
  });

  it("moves relative to the loaded week, not an unsubmitted filter", () => {
    const loadScheduleForWeek = vi.fn();
    render(<Dashboard week={1} seasonContext={{ current_season: 2026 }} loadScheduleForWeek={loadScheduleForWeek} />);
    expect(screen.getByRole("button", { name: /previous week/i }).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Jump to week" }));
    fireEvent.change(screen.getByLabelText("Season"), { target: { value: "2025" } });
    fireEvent.change(screen.getByLabelText("Week"), { target: { value: "9" } });
    fireEvent.click(screen.getByRole("button", { name: /next week/i }));
    expect(loadScheduleForWeek).toHaveBeenCalledWith(2026, 2);
  });

  it("keeps the schedule visible when forecasting is unavailable", () => {
    render(<Dashboard health={{ status: "unhealthy" }} schedule={[{ season: 2026, week: 3 }]} />);
    expect(screen.getByText("New forecasts may be unavailable.")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Matchups" })).toBeTruthy();
  });
});

it("retries the actual failed request, not an unsubmitted dropdown selection", () => {
  const loadScheduleForWeek = vi.fn();
  const props = { week: 15, seasonContext: { current_season: 2026 }, loadScheduleForWeek };
  const { rerender } = render(<Dashboard {...props} />);
  fireEvent.click(screen.getByRole("button", { name: /next week/i }));
  rerender(<Dashboard {...props} scheduleError="offline" />);
  fireEvent.click(screen.getByRole("button", { name: "Jump to week" }));
  fireEvent.change(screen.getByLabelText("Week"), { target: { value: "19" } });
  fireEvent.click(screen.getByRole("button", { name: "Retry this schedule" }));
  expect(loadScheduleForWeek.mock.calls).toEqual([[2026, 16], [2026, 16]]);
});

it("offers a direct recovery when no games are scheduled", () => {
  const loadScheduleForWeek = vi.fn();
  render(<Dashboard week={20} seasonContext={{ current_season: 2026 }} loadScheduleForWeek={loadScheduleForWeek} />);
  expect(screen.getByText(/No games are available for 2026 Week 20/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Go to upcoming games" }));
  expect(loadScheduleForWeek).toHaveBeenCalledWith(null, null);
});

it("exposes a manual copy fallback for loaded weekly slates", async () => {
  render(<Dashboard week={16} schedule={[{ season: 2026, week: 16 }]} loadScheduleForWeek={vi.fn()} />);
  const picker = screen.getByRole("button", { name: "Jump to week" });
  fireEvent.click(picker);
  fireEvent.click(screen.getByRole("button", { name: "Copy week link" }));
  expect(document.activeElement).toBe(picker);
  expect(picker.getAttribute("aria-expanded")).toBe("false");
  const input = await screen.findByRole("textbox", { name: "Weekly schedule link" });
  expect(input.value).toContain("/app?season=2026&week=16");
});

it("does not advertise a fictional Week 0 while a shared week loads", () => {
  render(<Dashboard linkedSlate={{ season: 2026, week: 16 }} scheduleLoading
    seasonContext={{ current_season: 2026, display_week: null }} />);
  expect(screen.queryByText(/Week 0|Offseason predictions/)).toBeNull();
  expect(screen.getByText("Fetching 2026 Week 16")).toBeTruthy();
  expect(screen.getByLabelText("Week").value).toBe("16");
  expect(screen.queryByRole("button", { name: "Ask AI Coach" })).toBeNull();
});

it("clears the retry target when returning to an earlier link", () => {
  const loadScheduleForWeek = vi.fn();
  const props = { week: 16, seasonContext: { current_season: 2026 }, loadScheduleForWeek };
  const { rerender } = render(<Dashboard {...props} linkedSlate={{ season: 2026, week: 16 }} />);
  fireEvent.click(screen.getByRole("button", { name: /next week/i }));
  rerender(<Dashboard {...props} linkedSlate={{ season: 2026, week: 15 }} scheduleError="offline" />);
  fireEvent.click(screen.getByRole("button", { name: "Retry this schedule" }));
  expect(loadScheduleForWeek).toHaveBeenLastCalledWith(2026, 15);
});

it("moves keyboard focus to the week picker and returns on Escape without loading", () => {
  const load = vi.fn();
  render(<Dashboard week={5} seasonContext={{ current_season: 2026 }} loadScheduleForWeek={load} />);
  const button = screen.getByRole("button", { name: "Jump to week" });
  expect(screen.queryByRole("combobox")).toBeNull();
  fireEvent.click(button);
  expect(document.activeElement).toBe(screen.getByLabelText("Season"));
  fireEvent.keyDown(screen.getByLabelText("Week"), { key: "Escape" });
  expect(button.getAttribute("aria-expanded")).toBe("false");
  expect(document.activeElement).toBe(button);
  expect(load).not.toHaveBeenCalled();
});

it("keeps the active week in the calendar trigger until a new schedule is loaded", () => {
  const props = { seasonContext: { current_season: 2026 }, loadScheduleForWeek: vi.fn() };
  const { rerender } = render(<Dashboard {...props} week={16} />);
  const picker = screen.getByRole("button", { name: "Jump to week" });
  expect(screen.getByRole("heading", { name: "Week 16 predictions" }).contains(picker)).toBe(true);
  fireEvent.click(picker);
  const panel = screen.getByRole("form", { name: "Choose season and week" });
  expect(picker.getAttribute("aria-controls")).toBe(panel.id);
  fireEvent.change(screen.getByLabelText("Week"), { target: { value: "10" } });
  expect(picker.textContent).toBe("Week 16");
  fireEvent.click(screen.getByRole("button", { name: "Show games" }));
  expect(picker.getAttribute("aria-expanded")).toBe("false");
  rerender(<Dashboard {...props} week={10} />);
  expect(picker.textContent).toBe("Week 10");
});

it("keeps the weekly brief last in the hero and removes it after the slate ends", async () => {
  const slate = { season: 2026, week: 17 };
  const matchup = { ...slate, home_team: "ARI", away_team: "LV", game_id: "2026_17_ARI_LV",
    kickoff: "2099-01-01T00:00:00Z" };
  const forecasts = vi.spyOn(client, "getWeekForecasts").mockResolvedValue({
    slate, favorites: [{ game_id: matchup.game_id, projected_score: "LV 24 - 20 ARI",
      predicted_winner: "LV", favorite_win_probability: .65 }],
  });
  try {
    const { rerender } = render(<Dashboard schedule={[matchup]} loadScheduleForWeek={vi.fn()} />);
    const hero = screen.getByRole("heading", { name: "Week 17 predictions" }).closest(".dashboard__hero");
    const brief = await screen.findByRole("region", { name: "Weekly brief" });
    expect(hero.lastElementChild.contains(brief)).toBe(true);
    expect(hero.contains(screen.getByRole("region", { name: "Matchups" }))).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Jump to week" }));
    expect(hero.lastElementChild.contains(brief)).toBe(true);
    rerender(<Dashboard schedule={[{ ...matchup, kickoff: "2020-01-01T00:00:00Z" }]} />);
    expect(hero.querySelector(".dashboard__brief")).toBeNull();
  } finally {
    forecasts.mockRestore();
  }
});
