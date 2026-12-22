import { createContext, useContext, useEffect, useLayoutEffect, useState } from 'react';
import { fanPalette, isTeam, teamInfo } from '../utils/teams';

const Appearance = createContext(null);
const options = { system: 'System', light: 'Light', dark: 'Dark' };

function preference(key) {
  try {
    const saved = localStorage.getItem(key);
    return Object.hasOwn(options, saved) ? saved : 'system';
  } catch { return 'system'; }
}

// A separate instance per signed-in account avoids carrying settings across sign-outs.
export default function FanTheme({ session, children }) {
  const team = session.cloud && session.isAuthenticated && isTeam(session.user?.team) && session.userId
    ? session.user.team : null;
  return <TeamAppearance key={session.userId} owner={session.cloud ? session.userId : null} team={team}>
    {children}
  </TeamAppearance>;
}

function TeamAppearance({ team, owner, children }) {
  const key = owner ? 'nfl.appearance.' + owner : null;
  const [choice, setChoice] = useState(() => key ? preference(key) : 'system');
  const [media] = useState(() => key && window.matchMedia?.('(prefers-color-scheme: light)'));
  const [deviceLight, setDeviceLight] = useState(() => !!media?.matches);
  const [temporary, setTemporary] = useState(false);
  const mode = choice === 'system' ? (deviceLight ? 'light' : 'dark') : choice;

  useEffect(() => {
    if (!key) return;
    function sync(event) {
      if (event.key === key || event.key === null) {
        setChoice(preference(key));
        setTemporary(false);
      }
    }
    const update = () => setDeviceLight(!!media?.matches);
    media?.addEventListener('change', update);
    window.addEventListener('storage', sync);
    return () => {
      media?.removeEventListener('change', update);
      window.removeEventListener('storage', sync);
    };
  }, [media, key]);

  function select(value) {
    setChoice(value);
    try {
      if (value === 'system') localStorage.removeItem(key);
      else localStorage.setItem(key, value);
      setTemporary(false);
    } catch { setTemporary(true); }
  }

  // Score dialogs render directly under body. Apply the same palette before paint.
  useLayoutEffect(() => {
    if (!team) return;
    const root = document.documentElement;
    const meta = document.querySelector('meta[name="theme-color"]');
    const previous = meta?.content;
    const { base, trim, badge, light, dark } = fanPalette(team);
    const tokens = { '--fan-base': base, '--fan-trim': trim, '--fan-glow': badge,
      '--fan-deep': light, '--fan-bright': dark };
    for (const [name, color] of Object.entries(tokens)) root.style.setProperty(name, color);
    root.dataset.fanMode = mode;
    if (meta) meta.content = mode === 'dark' ? '#090a0e' : '#f6f8fb';
    return () => {
      delete root.dataset.fanMode;
      for (const name of Object.keys(tokens)) root.style.removeProperty(name);
      if (meta) meta.content = previous;
    };
  }, [team, mode]);

  return <Appearance.Provider value={team ? { team, mode, choice, select, temporary } : null}>{children}</Appearance.Provider>;
}

function ModeIcon({ mode }) {
  return <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor"
    strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {mode === 'light' ? <><circle cx="12" cy="12" r="4.4" />
      <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5" /></>
      : mode === 'dark' ? <path d="M21 14a9.4 9.4 0 0 1-11-11A9.2 9.2 0 1 0 21 14Z" />
      : <><rect x="2" y="4" width="20" height="14" rx="2.6" /><path d="M12 18v3m-4 0h8" /></>}
  </svg>;
}

export function ModeSwitch() {
  const appearance = useContext(Appearance);
  if (!appearance) return null;
  const next = appearance.mode === 'dark' ? 'light' : 'dark';
  const label = 'Switch to ' + next + ' mode';
  return <button className="mode-switch" type="button" title={label} aria-label={label}
    onClick={() => appearance.select(next)}><ModeIcon mode={next} /></button>;
}

export function AppearanceSettings() {
  const appearance = useContext(Appearance);
  if (!appearance) return null;
  const { choice, select, team, temporary } = appearance;
  return <fieldset className="appearance">
    <legend>Appearance</legend>
    <div className="appearance__team"><span aria-hidden="true" />{teamInfo(team).name}</div>
    <div className="appearance__options">
      {Object.entries(options).map(([value, label]) =>
        <label key={value}>
          <input type="radio" name="appearance" value={value} checked={choice === value} onChange={() => select(value)} />
          <span><ModeIcon mode={value} />{label}</span>
        </label>)}
    </div>
    <small role="status">{temporary ? 'Storage is unavailable. This choice lasts until you leave.' :
      choice === 'system' ? 'Follows this device’s appearance.' : 'Saved for this account on this device.'}</small>
  </fieldset>;
}
