export const shortcuts = [
  { label: "Week favorites", rank: "probability" },
  { label: "Closest games", rank: "margin" },
];

function rankForecasts(result, rank) {
  const closest = rank === "margin";
  const rows = result.favorites.filter((game) => {
    if (!game?.matchup) return false;
    const { favorite_win_probability: p, projected_margin: margin } = game;
    if (closest) return Number.isFinite(margin) && margin >= 0;
    return game.predicted_winner && Number.isFinite(p) && p > 0.5 && p <= 1;
  });
  if (!rows.length) return null;

  rows.sort((a, b) => closest
    ? a.projected_margin - b.projected_margin
    : b.favorite_win_probability - a.favorite_win_probability);
  const lines = rows.slice(0, 3).map((game) => {
    const detail = closest
      ? `${game.projected_margin.toFixed(1)} pt margin`
      : `${game.predicted_winner} ${(game.favorite_win_probability * 100).toFixed(1)}% to win`;
    return `${game.matchup} · ${detail}`;
  });
  const count = result.slate.game_count;
  if (Number.isInteger(count) && rows.length < count) {
    lines.push(`Based on ${rows.length} of ${count} games with usable forecasts.`);
  }
  return { author: "Model forecasts", text: lines.join("\n") };
}

export function coachReply(result, season, week, rank) {
  if (result?.slate && (result.slate.season !== season || result.slate.week !== week)) return null;
  if (rank) return result?.slate && Array.isArray(result.favorites) ? rankForecasts(result, rank) : null;

  // During a rolling deploy an older backend can still send an outage message with HTTP 200.
  const reply = typeof result?.reply === "string" ? result.reply.trim() : "";
  if (!reply || /^Premium AI analysis is temporarily unavailable/i.test(reply)) return null;
  if (result.source === "schedule") return { author: "Schedule", text: reply };
  if (result.source === "forecast") return { author: "Model forecast", text: reply };
  if (result.used_llm === false) return null;
  const author = result.used_llm && result.provider === "ollama_cloud" ? "Coach · Ollama Cloud" : "Coach";
  return { author, text: reply };
}
