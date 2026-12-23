import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { getWeekForecasts, premiumChat } from "../../api/client.js";
import Dashboard from "./Dashboard";
import WeekCoach from "./WeekCoach";

vi.mock("../NavBar/NavBar.jsx", () => ({ default: () => null }));
vi.mock("../Card/TeamGrid.jsx", () => ({ default: () => null }));
vi.mock("../../api/client.js", () => ({ getWeekForecasts: vi.fn(), premiumChat: vi.fn() }));

afterEach(() => { cleanup(); vi.resetAllMocks(); });
const button = (name) => screen.getByRole("button", { name });
const field = () => screen.getByRole("textbox", { name: "Ask the AI Coach" });

it("opens inline, closes with Escape, and restores keyboard focus", () => {
  render(<WeekCoach season={2026} week={16} userId="fan" />);
  const trigger = button("Ask AI Coach");
  fireEvent.click(trigger);
  expect(document.activeElement).toBe(field());
  expect(button("Send").disabled).toBe(true);
  fireEvent.keyDown(field(), { key: "Escape" });
  expect(trigger.getAttribute("aria-expanded")).toBe("false");
  expect(document.activeElement).toBe(trigger);
});

it("asks about the displayed games and resets the conversation on a different week", async () => {
  premiumChat.mockResolvedValue({ reply: "A Week 16 reply" });
  const props = { authSession: { userId: "fan" }, loadScheduleForWeek: vi.fn() };
  const { rerender } = render(<Dashboard {...props} schedule={[{ season: 2026, week: 16 }]} />);
  fireEvent.change(screen.getByLabelText("Week"), { target: { value: "17" } });
  fireEvent.change(screen.getByLabelText("Season"), { target: { value: "2025" } });
  fireEvent.click(button("Ask AI Coach"));
  fireEvent.change(field(), { target: { value: "Explain this slate" } });
  fireEvent.click(button("Send"));
  expect(premiumChat).toHaveBeenCalledWith("Explain this slate", 2026, 16, "fan");
  await screen.findByText("A Week 16 reply");
  rerender(<Dashboard {...props} schedule={[{ season: 2026, week: 17 }]} />);
  fireEvent.click(button("Ask AI Coach"));
  expect(screen.getByText("AI Coach · 2026 Week 17")).toBeTruthy();
  expect(screen.queryByText("A Week 16 reply")).toBeNull();
});

it("prevents duplicate submissions and retries a missing response without losing the draft", async () => {
  let finish;
  premiumChat.mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }))
    .mockResolvedValueOnce({ reply: "Matched" });
  render(<WeekCoach season={2026} week={16} userId="fan" />);
  fireEvent.click(button("Ask AI Coach"));
  fireEvent.change(field(), { target: { value: "Explain the spread" } });
  fireEvent.click(button("Send"));
  fireEvent.change(field(), { target: { value: "Another question" } });
  expect(button("Week favorites").disabled).toBe(true);
  expect(button("Send").disabled).toBe(true);
  finish({});
  await screen.findByRole("alert");
  expect(premiumChat).toHaveBeenCalledTimes(1);
  fireEvent.click(button("Retry question"));
  await waitFor(() => expect(screen.getByRole("log").textContent).toContain("Matched"));
  expect(premiumChat).toHaveBeenCalledTimes(2);
  expect(premiumChat.mock.calls[1]).toEqual(premiumChat.mock.calls[0]);
  expect(screen.getAllByText("Explain the spread")).toHaveLength(1);
  expect(field().value).toBe("Another question");
});

it("ranks the same weekly forecasts two ways without sending a second request", async () => {
  getWeekForecasts.mockResolvedValueOnce({
    slate: { season: 2026, week: 16, game_count: 3 },
    favorites: [
      { matchup: "DAL @ PHI", predicted_winner: "PHI", projected_margin: 2.3, favorite_win_probability: .55 },
      { matchup: "KC @ BUF", predicted_winner: "BUF", projected_margin: 6.1, favorite_win_probability: .75 },
      { matchup: "LA @ SEA", predicted_winner: "LA", projected_margin: null, favorite_win_probability: 2 },
    ],
  });
  render(<WeekCoach season={2026} week={16} userId="fan" />);
  fireEvent.click(button("Ask AI Coach"));
  fireEvent.click(button("Week favorites"));
  await screen.findByText(/BUF 75.0% to win/);
  fireEvent.click(button("Closest games"));
  const answers = screen.getAllByText("Model forecasts").map((x) => x.parentElement.textContent);
  expect(answers[0]).toMatch(/KC @ BUF.*DAL @ PHI/s);
  expect(answers[1]).toMatch(/DAL @ PHI · 2.3 pt margin.*KC @ BUF/s);
  expect(answers[1]).toContain("2 of 3 games");
  expect(answers.join("")).not.toMatch(/Ollama|SEA/);
  expect(getWeekForecasts).toHaveBeenCalledTimes(1);
  expect(getWeekForecasts).toHaveBeenCalledWith(2026, 16);
  expect(premiumChat).not.toHaveBeenCalled();
});

it("retries a mismatched ranking without showing or caching the wrong week", async () => {
  const favorites = [{ matchup: "KC @ BUF", projected_margin: 1.2 }];
  getWeekForecasts.mockResolvedValueOnce({ slate: { season: 2026, week: 15 }, favorites })
    .mockResolvedValueOnce({ slate: { season: 2026, week: 16 }, favorites });
  render(<WeekCoach season={2026} week={16} userId="fan" />);
  fireEvent.click(button("Ask AI Coach"));
  fireEvent.click(button("Closest games"));
  await screen.findByRole("alert");
  expect(screen.queryByText(/KC @ BUF/)).toBeNull();
  fireEvent.click(button("Retry question"));
  await screen.findByText(/KC @ BUF · 1.2 pt margin/);
  expect(getWeekForecasts).toHaveBeenCalledTimes(2);
  expect(screen.queryByRole("alert")).toBeNull();
});

it("keeps server instructions out of the conversation and rejects a different week", async () => {
  premiumChat.mockResolvedValueOnce({
    reply: "Premium AI analysis is temporarily unavailable because all configured Ollama models failed.",
  }).mockResolvedValueOnce({
    reply: "Wrong week", slate: { season: 2026, week: 3 }, favorites: [],
  });
  render(<WeekCoach season={2026} week={16} userId="fan" />);
  fireEvent.click(button("Ask AI Coach"));
  fireEvent.change(field(), { target: { value: "What is a margin?" } });
  fireEvent.click(button("Send"));
  await screen.findByRole("alert");
  expect(screen.queryByText(/Ollama/)).toBeNull();
  fireEvent.click(button("Retry question"));
  await screen.findByRole("alert");
  expect(screen.queryByText("Wrong week")).toBeNull();
});

it("labels live cloud answers and follows a matchup without triggering a second pick prompt", async () => {
  const prediction = { season: 2026, week: 16, away_team: 'HOU', home_team: 'PHI' };
  const result = { used_llm: true, provider: "ollama_cloud", has_prediction: true, prediction };
  premiumChat.mockResolvedValueOnce({ ...result, reply: "Houston has the edge." })
    .mockResolvedValueOnce({ ...result, reply: "A close finish is possible." });
  const onForecast = vi.fn();
  render(<WeekCoach season={2026} week={16} userId="fan" onForecast={onForecast} />);
  fireEvent.click(button("Ask AI Coach"));
  for (const value of ["Houston at Philadelphia", "Why?"]) {
    fireEvent.change(field(), { target: { value } });
    fireEvent.click(button("Send"));
    await waitFor(() => expect(button("Closest games").disabled).toBe(false));
  }
  expect(screen.getAllByText("Coach · Ollama Cloud")).toHaveLength(2);
  expect(premiumChat.mock.lastCall).toEqual(["Why?", 2026, 16, "fan", "HOU"]);
  expect(onForecast).toHaveBeenCalledTimes(1);
});

it("labels an ML fallback instead of passing it off as a generated answer", async () => {
  premiumChat.mockResolvedValue({ used_llm: false, source: "forecast", reply: "BUF 27 – KC 21" });
  render(<WeekCoach season={2026} week={16} userId="fan" />);
  fireEvent.click(button("Ask AI Coach"));
  fireEvent.change(field(), { target: { value: "Bills" } });
  fireEvent.click(button("Send"));
  await screen.findByText("Model forecast");
  expect(screen.queryByText(/Coach · Ollama Cloud/)).toBeNull();
});
