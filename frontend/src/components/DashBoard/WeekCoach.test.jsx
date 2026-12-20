import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { premiumChat } from "../../api/client.js";
import Dashboard from "./Dashboard";
import WeekCoach from "./WeekCoach";

vi.mock("../NavBar/NavBar.jsx", () => ({ default: () => null }));
vi.mock("../Card/TeamGrid.jsx", () => ({ default: () => null }));
vi.mock("../../api/client.js", () => ({ premiumChat: vi.fn() }));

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
  fireEvent.click(button("Closest games"));
  expect(premiumChat).toHaveBeenCalledWith(expect.stringContaining("slate"), 2026, 16, "fan");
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
