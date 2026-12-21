export const verifiedProfiles = import.meta.env.VITE_VERIFIED_PROFILES === 'true';
const config = {
  apiKey: import.meta.env.VITE_FIREBASE_API_KEY,
  authDomain: import.meta.env.VITE_FIREBASE_AUTH_DOMAIN,
  projectId: import.meta.env.VITE_FIREBASE_PROJECT_ID,
  appId: import.meta.env.VITE_FIREBASE_APP_ID,
};
const ready = verifiedProfiles && Object.values(config).every(Boolean);
let loading;
function runtime() {
  loading ??= Promise.all([import('firebase/app'), import('firebase/auth'), import('firebase/firestore')])
    .then(([appSdk, authSdk, store]) => {
      const app = appSdk.initializeApp(config);
      return { auth: authSdk.getAuth(app), authSdk, db: store.getFirestore(app), store };
    });
  return loading;
}

export const accounts = ready ? {
  subscribe(listener) {
    let closed = false;
    let unsubscribe;
    runtime().then(({ auth, authSdk }) => {
      if (!closed) unsubscribe = authSdk.onAuthStateChanged(auth, listener, () => listener(null));
    }).catch(() => { if (!closed) listener(null); });
    return () => { closed = true; unsubscribe?.(); };
  },
  async signIn() {
    const { auth, authSdk } = await runtime();
    return authSdk.signInWithPopup(auth, new authSdk.GoogleAuthProvider());
  },
  async signOut() {
    const { auth, authSdk } = await runtime();
    return authSdk.signOut(auth);
  },
} : null;

const profileDoc = ({ db, store }, id) => store.doc(db, 'nflProfiles', id);
const forecasts = (ctx, id) => ctx.store.collection(profileDoc(ctx, id), 'forecasts');

export const teams = 'ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS'.split(' ');

export async function readProfile(userId) {
  const ctx = await runtime();
  const snapshot = await ctx.store.getDocFromServer(profileDoc(ctx, userId));
  return snapshot.exists() ? snapshot.data() : null;
}

export async function saveProfile(userId, name, team) {
  const display_name = name.trim();
  if (!display_name || [...display_name].length > 50 || (team && !teams.includes(team))) {
    throw new Error('Enter a name of 1–50 characters and select an NFL team, or no team.');
  }
  const profile = { display_name, favorite_team: team || null };
  try {
    const ctx = await runtime();
    await ctx.store.setDoc(profileDoc(ctx, userId), profile);
  }
  catch { throw new Error('Could not save your profile. Please retry.'); }
  return profile;
}

// Only public forecast facts enter personal storage. Never store backend metadata, Auth tokens, or model traces.
const PREDICTION_KEYS = [
  'game_id','season','week','home_team','away_team','home_name','away_name','home_score','away_score',
  'home_win_probability','away_win_probability','predicted_winner','point_diff','prediction_source','generated_at',
];
export function privateRecord(userId, prediction, game) {
  const x = Object.fromEntries(PREDICTION_KEYS.filter((k) => prediction[k] != null).map((k) => [k,prediction[k]]));
  if (!/^[A-Za-z0-9_-]{1,80}$/.test(x.game_id || '') || !x.home_team || !x.away_team || !Number.isFinite(x.home_score) || !Number.isFinite(x.away_score)) {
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
  try {
    const ctx = await runtime();
    const { doc, runTransaction, serverTimestamp } = ctx.store;
    const entry = doc(forecasts(ctx, userId), row.game_id);
    await runTransaction(ctx.db, async (tx) => {
      if (!(await tx.get(entry)).exists()) {
        tx.set(entry, { prediction: row.prediction, saved_at: serverTimestamp() });
      }
    });
  } catch { throw new Error('Forecast generated, but it could not be saved to your profile.'); }
}

export async function readPrivateForecasts(userId, limit) {
  const ctx = await runtime();
  const { getDocsFromServer, getCountFromServer, query, orderBy, limit: queryLimit } = ctx.store;
  const rows = forecasts(ctx, userId);
  const [page, count] = await Promise.all([
    getDocsFromServer(query(rows, orderBy('saved_at', 'desc'), queryLimit(limit))),
    getCountFromServer(rows),
  ]);
  const entries = page.docs.map((row) => {
    const { prediction, saved_at } = row.data();
    return { ...prediction, ts: saved_at?.toDate().toISOString() ?? null };
  });
  return { entries, summary: { total_predictions: count.data().count, latest_prediction_at: entries[0]?.ts ?? null } };
}

export async function clearPrivateForecasts(userId) {
  const ctx = await runtime();
  const { getDocsFromServer, deleteDoc } = ctx.store;
  const snapshot = await getDocsFromServer(forecasts(ctx, userId));
  // Bound concurrent writes, and wait for each batch before starting the next.
  for (let start = 0; start < snapshot.size; start += 20) {
    await Promise.all(snapshot.docs.slice(start, start + 20).map((row) => deleteDoc(row.ref)));
  }
}
