// The chat endpoint can return valid score forecasts alongside an unavailable AI reply.
export const shortcuts = [
  { label: "Week favorites", prompt: "Which teams are favorites on this slate?", rank: "probability" },
  { label: "Closest games", prompt: "Which games on this slate have the smallest projected margins?", rank: "margin" },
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
  if (rank && result?.slate && Array.isArray(result.favorites)) {
    const summary = rankForecasts(result, rank);
    if (summary) return summary;
  }

  // The existing service sometimes reports a provider outage in a successful HTTP response.
  const reply = typeof result?.reply === "string" ? result.reply.trim() : "";
  if (!reply || /^Premium AI analysis is temporarily unavailable/i.test(reply)) return null;
  return { author: "Coach", text: reply };
}
