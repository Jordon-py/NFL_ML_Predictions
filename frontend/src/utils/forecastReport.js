// One retained forecast per game comes from Postgres. Grade using the same
// probability comparison as History, even if the rounded scores are equal.
export function gradeForecasts(forecasts, scores) {
  return forecasts.map(row => {
    const [season, week, home, away] = row.game.split('-');
    const final = scores[row.game];
    const pickHome = row.homeChance >= row.awayChance;
    const common = { ...row, week: season + ' · Week ' + week, matchup: away + ' at ' + home,
      pick: pickHome ? home : away, chance: Math.max(row.homeChance, row.awayChance) };
    if (!final) return { ...common, outcome: 'unscored' };
    if (final.home === final.away) return { ...common, outcome: 'tie' };
    const direction = pickHome ? 1 : -1;
    const margin = (final.home - final.away) * direction;
    return { ...common, final, outcome: margin > 0 ? 'correct' : 'missed',
      margin: { forecast: (row.home - row.away) * direction, actual: margin },
      total: { forecast: row.home + row.away, actual: final.home + final.away } };
  });
}

export function chartSeries(graded, metric) {
  const points = graded.map(row => ({ ...row, ...row[metric] }))
    .sort((a, b) => b.actual - a.actual || a.game.localeCompare(b.game));
  const values = points.flatMap(p => [p.forecast, p.actual]);
  const low = Math.min(...values), high = Math.max(...values);
  const steps = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000];
  const step = steps.find(n => (Math.max(0, high) - Math.min(0, low)) / n <= 5) || 1000;
  const top = Math.max(step, Math.ceil(high / step) * step);
  const bottom = Math.min(0, Math.floor(low / step) * step);
  const ticks = Array.from({ length: 1 + (top - bottom) / step }, (_, i) => top - i * step);
  const position = n => (top - n) * 100 / (top - bottom) + '%';
  const mae = points.reduce((sum, p) => sum + Math.abs(p.actual - p.forecast), 0) / points.length;
  return { points, ticks, position, mae };
}
