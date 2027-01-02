export const MAX_WEEK = 22;

export function parseSlateLink(search) {
  const params = new URLSearchParams(search);
  const season = params.get("season");
  const week = params.get("week");
  if (!/^\d{4}$/.test(season ?? "") || !/^\d{1,2}$/.test(week ?? "")) return null;
  const year = Number(season);
  const round = Number(week);
  return year >= 1990 && year <= 2100 && round >= 1 && round <= MAX_WEEK
    ? { season: year, week: round } : null;
}

export function getDashboardDestination(from) {
  if (typeof from !== "string" || !/^\/app\?[^#]*$/.test(from)) return "/app";
  const slate = parseSlateLink(from.slice(from.indexOf("?")));
  const team = new URLSearchParams(from.slice(from.indexOf("?"))).get("team");
  const path = slatePath(slate?.season, slate?.week);
  return slate && /^[A-Z]{2,3}$/.test(team ?? "") ? path + "&team=" + team : path;
}

export function slatePath(season, week) {
  if (season == null || week == null) return "/app";
  return `/app?season=${season}&week=${week}`;
}

export function makeSlateLink(origin, season, week) {
  return new URL(slatePath(season, week), origin).href;
}
