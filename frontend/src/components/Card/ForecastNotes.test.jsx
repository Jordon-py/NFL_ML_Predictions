import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import ForecastNotes from "./ForecastNotes";
import { getPremiumExplanation } from "../../api/client.js";

vi.mock("../../api/client.js", () => ({ getPremiumExplanation: vi.fn() }));
afterEach(() => { cleanup(); vi.resetAllMocks(); });

it("keeps outage messages and revised forecasts out of saved AI notes", async () => {
  const matchup = { home_team: "PHI", away_team: "HOU", season: 2026, week: 16 };
  const prediction = { ...matchup, home_score: 16, away_score: 22,
    expert_prediction: { used_llm: false, reasoning: "Internal fallback" } };
  getPremiumExplanation.mockResolvedValueOnce({ used_llm: false, reply: "Fallback" })
    .mockResolvedValueOnce({ used_llm: true, reply: "Revised", prediction: { ...prediction, home_score: 24 } })
    .mockResolvedValueOnce({ used_llm: true, reply: "Consistent", prediction });
  render(<ForecastNotes matchup={matchup} prediction={prediction} />);
  fireEvent.click(screen.getByText("Load commentary"));
  await screen.findByText(/Commentary is unavailable/);
  fireEvent.click(screen.getByText("Retry commentary"));
  await screen.findByText(/differs from this saved game/);
  fireEvent.click(screen.getByText("Load commentary"));
  await screen.findByText("Consistent");
  expect(screen.queryByText(/Internal fallback|Fallback|Revised/)).toBeNull();
});
