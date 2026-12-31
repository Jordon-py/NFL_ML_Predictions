import { createContext, useCallback, useContext, useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';

const FeatureContext = createContext(() => {});
const pages = new Map([
  ['/app', 'predictions'], ['/history', 'history'], ['/stats', 'overview'], ['/settings', 'account'],
]);
export const useFeatureReach = () => useContext(FeatureContext);

// Keep the reporter out of local profiles and the admin screen. Only a fixed
// feature name goes to Postgres, which supplies both identity and date.
export default function FeatureReach({ cloud, children }) {
  const { pathname } = useLocation();
  const sent = useRef(new Map());
  const report = useCallback(feature => {
    if (!cloud || navigator.globalPrivacyControl || navigator.doNotTrack === '1') return;
    // Both the dashboard's UTC day and the report's Pacific day may roll over.
    const now = new Date();
    const today = now.toISOString().slice(0, 10) + now.toLocaleDateString('en-US', { timeZone: 'America/Los_Angeles' });
    if (sent.current.get(feature) === today) return;
    sent.current.set(feature, today);
    import('../api/neonAccounts').then(api => api.recordFeature(feature)).catch(() => {
      // Measurement must never block navigation or video playback.
      sent.current.delete(feature);
    });
  }, [cloud]);

  useEffect(() => {
    const page = pages.get(pathname.toLowerCase().replace(/\/$/, ''));
    if (!page || !cloud) return;
    function visible() {
      if (!document.hidden) report(page);
    }
    visible();
    document.addEventListener('visibilitychange', visible);
    return () => document.removeEventListener('visibilitychange', visible);
  }, [cloud, pathname, report]);

  return <FeatureContext.Provider value={report}>{children}</FeatureContext.Provider>;
}
