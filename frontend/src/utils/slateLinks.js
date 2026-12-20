export function parseSlateLink(search) {
  const params = new URLSearchParams(search);
  const season = params.get("season");
  const week = params.get("week");
  if (!/^\d{4}$/.test(season ?? "") || !/^\d{1,2}$/.test(week ?? "")) return null;
  const year = Number(season);
  const round = Number(week);
  return year >= 1990 && year <= 2100 && round >= 1 && round <= 22
    ? { season: year, week: round } : null;
}

export function getDashboardDestination(from) {
  if (typeof from !== "string" || !/^\/app\?[^#]*$/.test(from)) return "/app";
  const slate = parseSlateLink(from.slice(from.indexOf("?")));
  return slate ? `/app?season=${slate.season}&week=${slate.week}` : "/app";
}

export function makeSlateLink(origin, season, week) {
  return new URL(`/app?season=${season}&week=${week}`, origin).href;
}
