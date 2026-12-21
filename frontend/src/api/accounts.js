import { createClient } from '@supabase/supabase-js';

export const verifiedProfiles = import.meta.env.VITE_VERIFIED_PROFILES === 'true';
const url = import.meta.env.VITE_SUPABASE_URL;
const key = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY;
export const accounts = verifiedProfiles && url && key
  ? createClient(url, key, { auth: { flowType: 'pkce', storageKey: 'nfl-predict-verified-session' } })
  : null;

export const teams = 'ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS'.split(' ');

export async function readProfile(userId) {
  const { data, error } = await accounts.from('nfl_profiles')
    .select('display_name,favorite_team').eq('user_id', userId).maybeSingle();
  if (error) throw error;
  return data;
}

export async function saveProfile(userId, name, team) {
  const display_name = name.trim();
  if (!display_name || [...display_name].length > 50 || (team && !teams.includes(team))) {
    throw new Error('Enter a name of 1–50 characters and select an NFL team, or no team.');
  }
  const { data, error } = await accounts.from('nfl_profiles').upsert(
    { user_id: userId, display_name, favorite_team: team || null }, { onConflict: 'user_id' },
  ).select('display_name,favorite_team').single();
  if (error) throw new Error('Could not save your profile. Please retry.');
  return data;
}

// Only public forecast facts enter personal storage. Never store backend metadata, Auth tokens, or model traces.
const PREDICTION_KEYS = [
  'game_id','season','week','home_team','away_team','home_name','away_name','home_score','away_score',
  'home_win_probability','away_win_probability','predicted_winner','point_diff','prediction_source','generated_at',
];
export function privateRecord(userId, prediction, game) {
  const x = Object.fromEntries(PREDICTION_KEYS.filter((k) => prediction[k] != null).map((k) => [k,prediction[k]]));
  if (!x.game_id || !x.home_team || !x.away_team || !Number.isFinite(x.home_score) || !Number.isFinite(x.away_score)) {
    throw new Error('Cannot save an incomplete forecast.');
  }
  const kickoff = Date.parse(game?.kickoff);
  const timing = Number.isFinite(kickoff)
    ? (Date.now() < kickoff ? 'pregame' : 'replay') : 'unknown';
  return { user_id: userId, game_id: x.game_id, prediction: { ...x, timing } };
}

export async function savePrivateForecast(userId, prediction, game) {
  // Keep the first saved forecast; a late replay must not overwrite a saved pregame pick.
  const row = privateRecord(userId, prediction, game);
  const { error } = await accounts.from('nfl_saved_forecasts')
    .upsert(row, { onConflict: 'user_id,game_id', ignoreDuplicates: true });
  if (error) throw new Error('Forecast generated, but it could not be saved to your profile.');
}

export async function readPrivateForecasts(userId, limit) {
  const { data, count, error } = await accounts.from('nfl_saved_forecasts')
    .select('prediction,saved_at', { count: 'exact' }).eq('user_id', userId)
    .order('saved_at', { ascending: false }).order('game_id').limit(limit);
  if (error) throw error;
  const entries = (data || []).map((row) => ({ ...row.prediction, ts: row.saved_at }));
  return { entries, summary: { total_predictions: count ?? entries.length, latest_prediction_at: entries[0]?.ts ?? null } };
}

export async function clearPrivateForecasts(userId) {
  const { error } = await accounts.from('nfl_saved_forecasts').delete().eq('user_id', userId);
  if (error) throw error;
}
