import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';

const visitKey = 'nfl.active-browser';
const expiry = 120000;
let fallback;

// Share an expiring random key between tabs, including when a guest signs in.
// Keep names, device information, and page URLs out of the presence request.
function browserKey() {
  const now = Date.now();
  let visit = fallback;
  try { visit = JSON.parse(localStorage.getItem(visitKey)) || fallback; } catch { /* Memory only. */ }
  const fresh = visit?.until > now && visit.until <= now + expiry && typeof visit.id === 'string';
  fallback = { id: fresh ? visit.id : crypto.randomUUID(), until: now + expiry };
  try { localStorage.setItem(visitKey, JSON.stringify(fallback)); } catch { /* Memory only. */ }
  return fallback.id;
}

export default function VisitorPresence({ cloud }) {
  const { pathname, state } = useLocation();
  const publicPage = /^\/(app|history|stats|settings)?\/?$/i.test(pathname);
  const adminLogin = pathname === '/' && /^\/admin\/?(?:\?|$)/i.test(state?.from || '');
  const enabled = publicPage && !adminLogin && !navigator.globalPrivacyControl && navigator.doNotTrack !== '1';

  useEffect(() => {
    if (!enabled) return;
    let stopped = false;
    let pending = false;
    async function ping() {
      if (document.hidden || pending || stopped) return;
      pending = true;
      try {
        const api = await import('../api/neonAccounts');
        if (!stopped && !document.hidden) await api.pingVisitor(browserKey(), cloud === true);
      } catch { /* Losing a heartbeat must not interrupt the app. */ }
      finally { pending = false; }
    }
    // Skip transient redirects and StrictMode's initial effect replay.
    const initial = setTimeout(ping, 400);
    const timer = setInterval(ping, 45000);
    document.addEventListener('visibilitychange', ping);
    return () => {
      stopped = true;
      clearTimeout(initial);
      clearInterval(timer);
      document.removeEventListener('visibilitychange', ping);
    };
  }, [cloud, enabled]);
  return null;
}
