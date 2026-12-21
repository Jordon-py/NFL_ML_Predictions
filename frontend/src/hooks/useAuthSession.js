import { useCallback, useEffect, useState } from 'react';
import { accounts, verifiedProfiles, readProfile, saveProfile } from '../api/accounts';
import { useAuthSession as useLocalAuthSession } from './useLocalAuthSession';

function useVerifiedSession() {
  const [user, setUser] = useState(null);
  const [profile, setProfile] = useState(null);
  const [profileStatus, setProfileStatus] = useState('idle');
  const [authLoading, setAuthLoading] = useState(Boolean(accounts));
  const userId = user?.id || null;
  useEffect(() => {
    if (!accounts) return;
    const { data: { subscription } } = accounts.auth.onAuthStateChange((_event, session) => {
      setUser(session?.user?.email_confirmed_at ? session.user : null);
      setAuthLoading(false);
    });
    return () => subscription.unsubscribe();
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
  const requestCode = useCallback(async (email) => {
    if (!accounts) return { ok: false, message: 'Verified accounts are not configured for this deployment.' };
    try {
      const { error } = await accounts.auth.signInWithOtp({ email: email.trim().toLowerCase() });
      return error ? { ok: false, message: 'Could not send a code. Wait briefly and try again.' } : { ok: true };
    } catch { return { ok: false, message: 'Could not reach the sign-in service. Try again.' }; }
  }, []);
  const verifyCode = useCallback(async (email, token) => {
    try {
      const { data, error } = await accounts.auth.verifyOtp({ email: email.trim().toLowerCase(), token: token.trim(), type: 'email' });
      if (error || !data.user?.email_confirmed_at) return { ok: false, message: 'That code is invalid or expired.' };
      setUser(data.user);
      return { ok: true };
    } catch { return { ok: false, message: 'Could not verify the code. Try again.' }; }
  }, []);
  const signOut = useCallback(async () => {
    try {
      const { error } = await accounts.auth.signOut({ scope: 'local' });
      if (error) return { ok: false };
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
    isAuthenticated: Boolean(userId), requestCode, verifyCode, signOut, updateProfile,
  };
}

// Build-time choice, not a user-selectable identity mode.
export const useAuthSession = verifiedProfiles ? useVerifiedSession : useLocalAuthSession;
