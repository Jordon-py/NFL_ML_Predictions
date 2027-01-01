import { signupFields } from '../utils/identity';
import { isTeam } from '../utils/teams';
import { createClient } from '@neon/neon-js';
import { canPick, hasPick } from '../utils/personalScores';
import { savedForecast } from '../utils/localProfiles';
import { buildMatchupKey } from '../utils/gameUtils';

// Public endpoints only. Neon Auth supplies the token and Postgres enforces ownership.
const client = createClient({
  auth: { allowAnonymous: true, url: import.meta.env.VITE_NEON_AUTH_URL || 'https://ep-hidden-mountain-bf29u9z3.neonauth.c-5.us-west-2.aws.neon.tech/neondb/auth' },
  dataApi: { url: import.meta.env.VITE_NEON_DATA_API_URL || 'https://ep-hidden-mountain-bf29u9z3.apirest.c-5.us-west-2.aws.neon.tech/neondb/rest/v1' },
});

async function read(request) {
  const { data, error } = await request;
  if (error) throw error;
  return data;
}

export const send = email => read(client.auth.emailOtp.sendVerificationOtp({ email, type: 'sign-in' }));
export const logout = () => read(client.auth.signOut());

export async function verify(email, otp) {
  const { user } = await read(client.auth.signIn.emailOtp({ email, otp }));
  if (!user?.emailVerified || user.email.toLowerCase() !== email.toLowerCase()) throw Error('Verification failed');
  return user.id;
}

const columns = 'snapshot,kind,saved_at,pick_away,pick_home';
function unpack(row) {
  const pick = savedForecast({ ...row.snapshot, pick_home: row.pick_home, pick_away: row.pick_away });
  return pick && { ...pick, kind: row.kind, ts: row.saved_at };
}

// Verification and profile creation are separate. Never replace an existing
// profile when a returning fan accidentally chooses Sign up.
export async function loadAccount(owner, registration = null) {
  const session = await read(client.auth.getSession());
  if (!session?.user?.emailVerified || owner !== session.user.id) throw Error('Sign in again');
  if (registration) {
    const fields = signupFields(registration);
    const { error } = await client.from('nfl_profiles').insert({ owner, ...fields });
    if (error && error.code !== '23505') throw error;
  }

  // No real name in the normal app session, UI, or client-side profile cache.
  const details = await read(client.from('nfl_profiles')
    .select('name,color,season,week,generation,favorite_team').eq('owner', owner).maybeSingle());
  if (!details) {
    if (registration) throw Error('Profile unavailable');
    return null;
  }
  const { name, color, season, week, generation, favorite_team } = details;
  const team = isTeam(favorite_team) ? favorite_team : null;
  const history = [];
  for (let offset = 0; ; offset += 100) {
    const rows = await read(client.from('nfl_picks').select(columns)
      .eq('owner', owner).eq('generation', generation).order('saved_at', { ascending: false })
      .order('game').order('kind').range(offset, offset + 99));
    history.push(...rows.map(unpack).filter(Boolean));
    if (rows.length < 100) break;
  }
  return { id: owner, email: session.user.email, name, color, team, generation,
    slate: week ? { season, week } : null, history };
}

export function change({ id, generation }, patch) {
  return read(client.from('nfl_profiles').update(patch).eq('owner', id)
    .eq('generation', generation).select('generation').single());
}

export async function save({ id: owner, generation }, forecast, kind) {
  const snapshot = savedForecast(forecast);
  if (!snapshot) throw Error('Incomplete forecast');
  const game = buildMatchupKey(snapshot);

  const { data, error } = await client.from('nfl_picks').insert({ owner, generation, game, kind, snapshot })
    .select(columns).single();
  if (!error) return unpack(data);
  if (error.code !== '23505') throw error;
  // A repeated click or network retry returns the first saved prediction.
  return unpack(await read(client.from('nfl_picks').select(columns).eq('owner', owner)
    .eq('generation', generation).eq('game', game).eq('kind', kind).single()));
}

export async function savePick({ id, generation }, game, scores) {
  if (game.kind !== 'pregame' || !canPick(game) || !hasPick(scores)) throw Error('Invalid pick');
  const { pick_home, pick_away } = scores;
  return read(client.from('nfl_picks').update({ pick_home, pick_away })
    .eq('owner', id).eq('generation', generation).eq('game', buildMatchupKey(game))
    .eq('kind', 'pregame').eq('saved_at', game.ts).select('pick_home,pick_away').single());
}

// The capability controls navigation only. Postgres checks every report request.
export const isAdmin = () => read(client.rpc('nfl_is_admin', {}));
export const loadActivity = days => read(client.rpc('nfl_admin_activity', { window_days: days }));
export const recordFeature = feature => read(client.rpc('nfl_record_feature', { feature_name: feature }));

export const pingVisitor = (key, member) =>
  read(client.rpc(member ? 'nfl_member_ping' : 'nfl_guest_ping', { browser_key: key }));
export const loadVisitors = () => read(client.rpc('nfl_admin_live', {}));
export const loadWeekly = () => read(client.rpc('nfl_admin_weekly', {}));

// Only the admin RPC sees profiles. The public score API receives season/week only.
export const loadCompetition = scores => read(client.rpc('nfl_admin_competition', { final_scores: scores }));

export const sendResetCode = email =>
  read(client.auth.emailOtp.sendVerificationOtp({ email, type: 'forget-password' }));

export const resetPassword = (email, otp, password) =>
  read(client.auth.emailOtp.resetPassword({ email, otp, password }));

export async function verifyPassword(email, password) {
  const { user } = await read(client.auth.signIn.email({ email, password }));
  if (!user?.emailVerified || user.email.toLowerCase() !== email.toLowerCase()) throw Error('Verification failed');
  return user.id;
}

export const loadModelForecasts = () => read(client.rpc('nfl_admin_forecasts', {}));
