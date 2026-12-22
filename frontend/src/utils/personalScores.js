import { buildMatchupKey } from './gameUtils.js';
import { kickoffTime, showScore } from './matchupDisplay.js';

const validPoint = n => Number.isInteger(n) && n >= 0 && n <= 999;
export const hasPick = game => validPoint(game?.pick_away) && validPoint(game?.pick_home);
export const sameForecast = (a, b) => buildMatchupKey(a) === buildMatchupKey(b)
  && a.kind === b.kind && a.ts === b.ts;

export function canPick(game, now = Date.now()) {
  return game?.kind !== 'replay' && kickoffTime(game?.kickoff) > now
    && !Number.isFinite(game.final_home_score) && !Number.isFinite(game.final_away_score)
    && Number.isFinite(game.away_score) && Number.isFinite(game.home_score);
}

// Compare the two visible scorelines, not the probability model or the raw MAE metrics.
export function comparePick(game) {
  if (!hasPick(game) || game.kind === 'replay'
      || ![game.final_away_score, game.final_home_score, game.away_score, game.home_score].every(Number.isFinite)) {
    return null;
  }
  const miss = (away, home) =>
    Math.abs(away - game.final_away_score) + Math.abs(home - game.final_home_score);
  const yours = miss(game.pick_away, game.pick_home);
  const model = miss(showScore(game.away_score), showScore(game.home_score));
  return { yours, model, result: yours === model ? 'draw' : yours < model ? 'you' : 'model' };
}
