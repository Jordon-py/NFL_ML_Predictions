import { expect, it } from "vitest";
import { getDashboardDestination, makeSlateLink, parseSlateLink } from "./slateLinks";

it("restores a weekly bookmark after sign-in without carrying extra parameters", () => {
  expect(getDashboardDestination("/app?week=16&extra=hidden&season=2026")).toBe("/app?season=2026&week=16");
  expect(makeSlateLink("https://example.com", 2026, 16)).toBe("https://example.com/app?season=2026&week=16");
});

it("rejects malformed weeks and any external destination", () => {
  expect(parseSlateLink("?season=2026&week=0")).toBeNull();
  expect(parseSlateLink("?season=2026&week=23")).toBeNull();
  expect(parseSlateLink("?season=2026&week=NaN")).toBeNull();
  expect(getDashboardDestination("//other.example/app?season=2026&week=16")).toBe("/app");
});
