// Shared by NFL Predict and the Intelligence worker. Keep the wire format JSON-only.
const finite = Number.isFinite;
const numeric = value => finite(value) ? value : null;
const teamCode = code => ({ LAR: 'LA', WSH: 'WAS', JAC: 'JAX' }[code] || code);
const canonical = id => String(id).split(/[-_]/).map(teamCode).join('_');

// Compare the fixture fields as well as the ID. Rams codes differ across feeds.
export function fixtureId(game) {
  if (!game) return null;
  const away = game.away_team ?? game.away, home = game.home_team ?? game.home;
  if (!Number.isInteger(game.season) || !Number.isInteger(game.week)
    || ![away, home].every(code => /^[A-Z]{2,3}$/.test(code)) || teamCode(away) === teamCode(home)) return null;
  const expected = canonical([game.season, game.week, home, away].join('_'));
  return game.game_id && canonical(game.game_id) !== expected ? null : expected;
}

const round = n => Math.round(n * 10000) / 10000;
export const percentage = p => (100 * p).toFixed(1) + '%';
export const signed = n => (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n).toFixed(2);

function interval(value, total) {
  return Array.isArray(value) && value.length === 2 && value.every(finite)
    && value[0] >= 0 && value[1] > value[0] && (!finite(total) || (value[0] <= total && total <= value[1])) ? value.map(round) : null;
}

// Join by fixture, never array position. Older APIs only include the display string.
export function gamePreview(game, favorites) {
  const away = game.away_team, home = game.home_team;
  const id = fixtureId(game);
  if (!id || !Array.isArray(favorites)) return null;
  const row = favorites.find(f => f?.game_id && canonical(f.game_id) === id);
  if (!row) return null;
  const score = /^([A-Z]{2,3}) (\d+(?:\.\d+)?) - (\d+(?:\.\d+)?) ([A-Z]{2,3})$/.exec(row.projected_score);
  if (!score || teamCode(score[1]) !== teamCode(away) || teamCode(score[4]) !== teamCode(home)) return null;
  const favorite = [away, home].find(code => teamCode(row.predicted_winner) === teamCode(code));
  const p = row.favorite_win_probability;
  if (!favorite || !finite(p) || p < .5 || p > 1) return null;
  const a = numeric(row.away_score) ?? Number(score[2]);
  const h = numeric(row.home_score) ?? Number(score[3]);
  if (![a, h].every(n => finite(n) && n >= 0 && n < 1000)) return null;
  const m = row.adjustments;
  const availability = m?.w2_applied === true && [m.w2_away_adjustment, m.w2_home_adjustment].every(finite)
    ? round(Math.abs(m.w2_away_adjustment) + Math.abs(m.w2_home_adjustment)) : null;
  return {
    game_id: game.game_id || id, season: game.season, week: game.week, kickoff: game.kickoff,
    away, home, away_name: game.away_name, home_name: game.home_name,
    away_score: a, home_score: h, favorite, win_probability: round(p), model: row.prediction_source,
    display_only: !finite(row.away_score) || !finite(row.home_score),
    home_win_probability: round(favorite === home ? p : 1 - p),
    total_interval_80: interval(m?.total_interval_80, a + h), availability_points: availability,
    w1_total_change: numeric(m?.w1_total_adjustment),
    availability_used: typeof m?.w2_applied === 'boolean' ? m.w2_applied : null,
    away_w2_change: numeric(m?.w2_away_adjustment), home_w2_change: numeric(m?.w2_home_adjustment),
  };
}

// Movement compares the same team's probability across two actual reads, even on a favorite flip.
export function weeklyBrief(games, previous = []) {
  const upcoming = games.filter(game => Date.parse(game.kickoff) > Date.now());
  const highlights = [];
  function best(kind, label, metric, format, direction = 1) {
    const valid = upcoming.map(game => ({ game, value: metric(game) })).filter(x => finite(x.value));
    valid.sort((a, b) => direction * (b.value - a.value));
    if (!valid.length) return;
    if (kind === 'availability' && valid[0].value === 0) return;
    if (kind === 'change' && valid[0].value < .05) return;
    const { game, value } = valid[0];
    highlights.push({
      kind, label, game_id: game.game_id, away: game.away, home: game.home,
      value: round(value), display: format(value, game), compared: valid.length,
    });
  }
  best('close', 'Closest odds', g => g.win_probability, p => percentage(p), -1);
  best('favorite', 'Top favorite', g => g.win_probability > .5 ? g.win_probability : null,
    (p, g) => g.favorite + ' ' + percentage(p));
  best('total', 'Highest total', g => g.away_score + g.home_score, n => n.toFixed(1) + ' pts');
  best('width', 'Widest 80% range', g => {
    const range = interval(g.total_interval_80);
    return range && range[1] - range[0];
  }, (_, g) => g.total_interval_80.map(n => n.toFixed(1)).join('–'));
  best('availability', 'Availability impact', g => g.availability_points,
    n => n.toFixed(2) + ' pts');
  const awayChance = g => g.favorite === g.away ? g.win_probability : 1 - g.win_probability;
  function change(g) {
    const prior = previous.find(p => p.game_id === g.game_id && p.away === g.away && p.home === g.home
      && p.season === g.season && p.week === g.week);
    return prior ? round(100 * (awayChance(g) - awayChance(prior))) : null;
  }
  best('change', 'Since last refresh', g => {
    const delta = change(g);
    return delta == null ? null : Math.abs(delta);
  },
    (n, g) => (change(g) > 0 ? g.away : g.home) + ' +' + n.toFixed(1) + ' pp');
  return highlights;
}

function recentForm(prediction) {
  const form = {};
  const source = prediction.expert_context?.recent_form ?? prediction.insight?.recent_form;
  for (const team of [prediction.away_team, prediction.home_team]) {
    const key = Object.keys(source || {}).find(k => teamCode(k) === teamCode(team));
    const row = source?.[key];
    const scored = row?.points_scored_per_game ?? row?.scored;
    const allowed = row?.points_allowed_per_game ?? row?.allowed;
    if (!row || !Number.isInteger(row.games) || row.games < 1 || row.games > 5
      || !Number.isInteger(row.through_week) || row.through_week >= prediction.week || row.through_week < 1
      || ![scored, allowed].every(n => finite(n) && n >= 0 && n < 1000)) continue;
    form[team] = { games: row.games, through_week: row.through_week, scored, allowed };
  }
  return form;
}

// Persist a small allowlist. No paths, hashes, report text or arbitrary model metadata.
export function evidence(prediction) {
  const fields = prediction.explanation_fields;
  const m = fields?.matchup;
  const saved = prediction.insight;
  const warnings = fields?.contract_warnings;
  const source = prediction.prediction_source ?? saved?.model;
  const applied = m ? m.w2_applied : saved?.availability_used;
  const received = m ? m.report_received : saved?.report_received;
  return {
    model: typeof source === 'string' ? source.slice(0, 80) : null,
    total_interval_80: interval(m?.total_interval_80 ?? saved?.total_interval_80, prediction.away_score + prediction.home_score),
    w1_total_change: numeric(m ? m.w1_total_adjustment : saved?.w1_total_change),
    availability_used: typeof applied === 'boolean' ? applied : null,
    away_w2_change: numeric(m ? m.w2_away_adjustment : saved?.away_w2_change),
    home_w2_change: numeric(m ? m.w2_home_adjustment : saved?.home_w2_change),
    report_received: typeof received === 'string' && finite(Date.parse(received))
      ? new Date(received).toISOString() : null,
    recent_form: recentForm(prediction),
    quality_warnings: Array.isArray(warnings) ? warnings.length
      : Number.isSafeInteger(saved?.quality_warnings) && saved.quality_warnings >= 0 ? saved.quality_warnings : null,
  };
}

// Compare the same teams, even when the favorite flips. No network or storage access.
export function compareForecasts(earlier, current) {
  const id = fixtureId(earlier);
  if (!id || id !== fixtureId(current) || earlier.kind === 'replay' || earlier.saveError) return null;
  const valid = g => [g.home_score, g.away_score].every(n => finite(n) && n >= 0)
    && finite(g.home_win_probability) && g.home_win_probability >= 0 && g.home_win_probability <= 1;
  if (!valid(earlier) || !valid(current)) return null;

  const differs = (a, b, tolerance = .00011) => finite(a) && finite(b) && Math.abs(a - b) > tolerance;
  const scoreChanged = ['home_score', 'away_score'].some(key =>
    differs(earlier[key], current[key], earlier.display_only ? .0501 : .00011));
  const awayDelta = round(100 * (earlier.home_win_probability - current.home_win_probability));
  const changes = [];
  if (earlier.model && current.model && earlier.model !== current.model) changes.push('model');
  if (earlier.total_interval_80 && current.total_interval_80
      && earlier.total_interval_80.some((n, i) => differs(n, current.total_interval_80[i]))) changes.push('range');
  if (differs(earlier.w1_total_change, current.w1_total_change)) changes.push('timing');
  if ((earlier.availability_used != null && current.availability_used != null
      && earlier.availability_used !== current.availability_used)
    || ['away_w2_change', 'home_w2_change'].some(key => differs(earlier[key], current[key]))) changes.push('availability');
  return { awayDelta, changes, changed: scoreChanged || Math.abs(awayDelta) >= .01 || changes.length > 0 };
}

export function analyze(game) {
  const { away, home, away_score: a, home_score: h, home_win_probability: p } = game;
  const total = [a, h].every(finite) ? round(a + h) : null;
  const favorite = !finite(p) || p === .5 || p < 0 || p > 1 ? null : p > .5 ? home : away;
  const opponent = favorite === home ? away : home;
  const edge = favorite
    ? favorite + ' leads on win probability at ' + percentage(Math.max(p, 1 - p)) + '.'
    : p === .5 ? 'Both teams have an even chance.' : 'Win probability unavailable.';
  const gap = total == null ? null : Math.abs(a - h);
  const caution = favorite && (a > h ? away : home) !== favorite && gap > 0
    ? 'The score projection favors ' + opponent + ' instead.'
    : favorite ? opponent + ' still has a ' + percentage(Math.min(p, 1 - p)) + ' chance.'
    : '';
  const steps = [];
  if (finite(game.w1_total_change)) {
    steps.push({ label: 'Rest & timing', points: game.w1_total_change,
      reason: 'Rest and season timing move the combined score equally across both teams. The margin stays the same.' });
  }
  if (game.availability_used === true) {
    for (const team of ['away', 'home']) {
      const points = game[team + '_w2_change'];
      if (finite(points)) steps.push({ label: game[team] + ' availability', points,
        reason: 'The availability model adjusted ' + game[team] + '’s points. This does not identify an individual player.' });
    }
  }
  const complete = steps.length === 3 || (steps.length === 1 && finite(game.w1_total_change)
    && game.availability_used === false);
  const base = complete && total != null ? round(total - steps.reduce((sum, s) => sum + s.points, 0)) : null;
  return { total, favorite, edge, caution, steps, before_adjustments: base };
}
