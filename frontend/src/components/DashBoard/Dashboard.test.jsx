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
