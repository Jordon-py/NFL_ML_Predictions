import { useCallback, useEffect, useState } from 'react';
import { accounts, verifiedProfiles, readProfile, saveProfile } from '../api/accounts';
import { useAuthSession as useLocalAuthSession } from './useLocalAuthSession';

function useVerifiedSession() {
  const [user, setUser] = useState(null);
  const [profile, setProfile] = useState(null);
  const [profileStatus, setProfileStatus] = useState('idle');
  const [authLoading, setAuthLoading] = useState(Boolean(accounts));
  const userId = user?.uid || null;
  useEffect(() => {
    if (!accounts) return;
    return accounts.subscribe((currentUser) => {
      setUser(currentUser?.emailVerified ? currentUser : null);
      setAuthLoading(false);
    });
  }, []);
  useEffect(() => {
    let active = true;
    setProfile(null);
    if (!userId) {
      setProfileStatus('idle');
      return;
    }
    setProfileStatus('loading');
    readProfile(userId).then((p) => {
      if (active) { setProfile(p); setProfileStatus('ready'); }
    }).catch(() => { if (active) setProfileStatus('error'); });
    return () => { active = false; };
  }, [userId]);
  const signIn = useCallback(async () => {
    if (!accounts) return { ok: false, message: 'Verified accounts are not configured for this deployment.' };
    try {
      const { user: currentUser } = await accounts.signIn();
      if (!currentUser.emailVerified) {
        await accounts.signOut();
        return { ok: false, message: 'Use a Google account with a verified email.' };
      }
      setUser(currentUser);
      return { ok: true };
    } catch (error) {
      const message = error.code === 'auth/popup-blocked'
        ? 'Allow pop-ups for this site and try again in your browser.'
        : error.code === 'auth/popup-closed-by-user'
          ? 'The sign-in window was closed. Try again when you’re ready.'
          : 'Could not sign in with Google. Please retry.';
      return { ok: false, message };
    }
  }, []);
  const signOut = useCallback(async () => {
    try {
      await accounts.signOut();
      setUser(null); setProfile(null);
      return { ok: true };
    } catch { return { ok: false }; }
  }, []);
  const updateProfile = useCallback(async (name, team) => {
    if (!userId) throw new Error('Sign in again before saving.');
    const updated = await saveProfile(userId, name, team);
    setProfile(updated); setProfileStatus('ready');
    return updated;
  }, [userId]);
  return {
    verified: true, configured: Boolean(accounts), authLoading, userId, profileStatus, profile,
    user: user ? { email: user.email, name: profile?.display_name || 'Analyst' } : null,
    isAuthenticated: Boolean(userId), signIn, signOut, updateProfile,
  };
}

// Build-time choice, not a user-selectable identity mode.
export const useAuthSession = verifiedProfiles ? useVerifiedSession : useLocalAuthSession;
