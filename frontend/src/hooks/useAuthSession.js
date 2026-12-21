import { useEffect, useState } from 'react';
import { fetchJson } from '../api/client';

const KEY = __SAMPLE_PREVIEW__ ? 'nfl.preview.session' : 'nfl.account.v2';

function openSession(token, expire) {
  const controller = new AbortController();
  const headers = { Authorization: `Bearer ${token}` };
  async function request(path, method = 'GET', data) {
    try {
      return await fetchJson(path, {
        method, headers, signal: controller.signal, retryAttempts: 0, cache: 'no-store',
        ...(path === '/me/forecast' ? { timeoutMs: 60000 } : {}),
        body: data == null ? undefined : JSON.stringify(data),
      });
    } catch (error) {
      if (error.status === 401 && !controller.signal.aborted) { controller.abort(); expire(); }
      throw error;
    }
  }
  return { request, close: () => controller.abort(), headers };
}

export function useAuthSession() {
  const [account, setAccount] = useState(null);
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState('');
  const [attempt, setAttempt] = useState(0);

  function expire() {
    sessionStorage.removeItem(KEY);
    setAccount(null);
    setMessage('Session ended. Request a new code to continue.');
  }

  useEffect(() => {
    let active = true;
    const token = sessionStorage.getItem(KEY);
    if (!token) { setLoading(false); return; }
    const session = openSession(token, expire);
    setLoading(true);
    session.request('/me').then(user => {
      if (active) { setAccount({ session, user }); setMessage(''); }
    }).catch(error => {
      if (active && error.status !== 401) setMessage('Could not restore your account. Try again.');
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; session.close(); };
  }, [attempt]);

  useEffect(() => {
    if (!account) return;
    const timeout = setTimeout(() => { account.session.close(); expire(); }, Math.max(0, account.user.expires * 1000 - Date.now()));
    return () => clearTimeout(timeout);
  }, [account]);

  async function signIn(email, code) {
    try {
      const result = await fetchJson(code ? '/auth/verify' : '/auth/code', {
        method: 'POST', body: JSON.stringify({ email, code }), retryAttempts: 0,
      });
      setMessage('');
      if (!code) return { ok: true };
      const { token, ...user } = result;
      if (!token || !user.id) throw new Error('Missing session');
      sessionStorage.setItem(KEY, token);
      setAccount({ user, session: openSession(token, expire) });
      return { ok: true };
    } catch (error) {
      const detail = error.body?.detail;
      return { ok: false, message: typeof detail === 'string' ? detail : 'Could not verify your request. Try again.' };
    }
  }

  function signOut() {
    const { headers, close } = account.session;
    close();
    sessionStorage.removeItem(KEY);
    setAccount(null);
    setMessage('');
    fetchJson('/auth/logout', { method: 'POST', headers, keepalive: true })
      .catch(() => setMessage('Signed out here. Server revocation could not be confirmed.'));
  }

  async function rename(name) {
    const user = await account.session.request('/me', 'PATCH', { name });
    setAccount(current => current?.session === account.session ? { ...current, user } : current);
  }

  return { signIn, signOut, rename, loading, message, user: account?.user,
    userId: account?.user.id, request: account?.session.request, isAuthenticated: !!account,
    retry: sessionStorage.getItem(KEY) && !account ? () => setAttempt(n => n + 1) : null };
}
