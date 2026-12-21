import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { assertFails, assertSucceeds, initializeTestEnvironment } from '@firebase/rules-unit-testing';
import { collection, deleteDoc, doc, getDoc, getDocs, serverTimestamp, setDoc } from 'firebase/firestore';

const env = await initializeTestEnvironment({
  projectId: 'demo-nfl-profiles',
  firestore: { rules: await readFile(new URL('../firestore.rules', import.meta.url), 'utf8') },
});
try {
  const verified = { email_verified: true, firebase: { sign_in_provider: 'google.com' } };
  const player = (id, token = verified) => env.authenticatedContext(id, token).firestore();
  const chris = player('chris');
  const visitor = player('visitor');
  const unverified = player('visitor', { ...verified, email_verified: false });
  const differentProvider = player('chris', { ...verified, firebase: { sign_in_provider: 'password' } });
  const anon = env.unauthenticatedContext().firestore();
  const profile = (db, user) => doc(db, 'nflProfiles', user);
  const row = (db, user, match = 'BUF-KC') => doc(db, 'nflProfiles', user, 'forecasts', match);
  const save = { display_name: 'Chris', favorite_team: 'BUF' };
  const prediction = { game_id: 'BUF-KC', home_team: 'BUF', away_team: 'KC', home_score: 22, away_score: 20, timing: 'pregame' };
  await assertSucceeds(setDoc(profile(chris, 'chris'), save));
  await assertSucceeds(setDoc(profile(visitor, 'visitor'), { display_name: 'Visitor', favorite_team: null }));
  assert.deepEqual((await assertSucceeds(getDoc(profile(chris, 'chris')))).data(), save);
  await assertFails(setDoc(profile(chris, 'chris'), { ...save, email: 'hidden@example.com' }));
  await assertFails(getDoc(profile(visitor, 'chris')));
  await assertFails(getDoc(profile(unverified, 'visitor')));
  await assertFails(getDoc(profile(differentProvider, 'chris')));
  await assertFails(getDoc(profile(anon, 'chris')));
  await assertFails(setDoc(profile(visitor, 'chris'), save));
  await assertSucceeds(setDoc(row(chris, 'chris'), { prediction, saved_at: serverTimestamp() }));
  await assertFails(setDoc(row(chris, 'chris'), { prediction, saved_at: serverTimestamp() }));
  await assertFails(setDoc(row(chris, 'chris', 'BUF-NYJ'),
    { prediction: { ...prediction, game_id: 'BUF-NYJ', private_token: 'not-allowed' }, saved_at: serverTimestamp() }));
  await assertFails(getDoc(row(visitor, 'chris')));
  await assertFails(setDoc(row(visitor, 'chris', 'BUF-NYJ'),
    { prediction: { ...prediction, game_id: 'BUF-NYJ' }, saved_at: serverTimestamp() }));
  await assertFails(getDocs(collection(visitor, 'nflProfiles', 'chris', 'forecasts')));
  await assertFails(deleteDoc(row(visitor, 'chris')));
  await assertSucceeds(getDocs(collection(chris, 'nflProfiles', 'chris', 'forecasts')));
  await assertSucceeds(deleteDoc(row(chris, 'chris')));
  console.log('Passed 18 Firestore profile/forecast access and validation assertions.');
} finally {
  await env.cleanup();
}
