import React from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Dashboard from "./Dashboard";

vi.mock("../NavBar/NavBar.jsx", () => ({ default: () => null }));
vi.mock("../Card/TeamGrid.jsx", () => ({
  default: ({ games }) => <section aria-label="Matchups">{games.length} listed</section>,
}));

afterEach(cleanup);

describe("compact predictions dashboard", () => {
  it("keeps season/week selection and restores the upcoming schedule", () => {
    const loadScheduleForWeek = vi.fn();
    render(<Dashboard week={5} seasonContext={{ current_season: 2026 }} loadScheduleForWeek={loadScheduleForWeek} />);
    expect(screen.getByRole("heading", { name: "Week 5 predictions" })).toBeTruthy();
    expect(screen.queryByText(/may be unavailable/i)).toBeNull();

    fireEvent.change(screen.getByLabelText("Season"), { target: { value: "2025" } });
    fireEvent.change(screen.getByLabelText("Week"), { target: { value: "9" } });
    fireEvent.click(screen.getByRole("button", { name: "Show games" }));
    expect(loadScheduleForWeek).toHaveBeenLastCalledWith(2025, 9);

    fireEvent.click(screen.getByRole("button", { name: "Upcoming games" }));
    expect(loadScheduleForWeek).toHaveBeenLastCalledWith(null, null);
  });

  it("moves relative to the loaded week, not an unsubmitted filter", () => {
    const loadScheduleForWeek = vi.fn();
    render(<Dashboard week={1} seasonContext={{ current_season: 2026 }} loadScheduleForWeek={loadScheduleForWeek} />);
    expect(screen.getByRole("button", { name: /previous week/i }).disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Season"), { target: { value: "2025" } });
    fireEvent.change(screen.getByLabelText("Week"), { target: { value: "9" } });
    fireEvent.click(screen.getByRole("button", { name: /next week/i }));
    expect(loadScheduleForWeek).toHaveBeenCalledWith(2026, 2);
  });

  it("keeps the schedule visible when forecasting is unavailable", () => {
    render(<Dashboard health={{ status: "unhealthy" }} />);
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
  fireEvent.click(screen.getByRole("button", { name: "Copy week link" }));
  const input = await screen.findByRole("textbox", { name: "Weekly schedule link" });
  expect(input.value).toContain("/app?season=2026&week=16");
});
