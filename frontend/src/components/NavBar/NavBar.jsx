import { teamAccent, teamInfo } from '../../utils/teams';
import { useLayoutEffect } from 'react';
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom';
import { ProfileBadge } from '../Profiles';
import { ModeSwitch } from '../FanTheme';
import Brand from '../Brand';
import { profileDestination } from '../../utils/localProfiles';
import './NavBar.css';

const destinations = [
  { to: '/app', label: 'Predictions', path: 'M3 4h7v7H3zM14 4h7v7h-7zM3 15h7v5H3zM14 15h7v5h-7z' },
  { to: '/history', label: 'History', path: 'M3 5v5h5M3.4 10a9 9 0 1 1 .8 6M12 7v5l3 2' },
  { to: '/stats', label: 'Overview', path: 'M4 20h16M6 16v-6m6 6V4m6 12V8' },
  { to: '/settings', label: 'Account', path: 'M16 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM4 21v-1a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v1' },
];

function Icon({ path }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none"
      stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d={path} />
    </svg>
  );
}

export default function NavBar({ state = {}, authSession, onSignOut }) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const health = state.health ?? state;
  const label = state.healthLabel || `Service: ${health.status ?? 'unknown'}`;
  const user = authSession?.isAuthenticated ? authSession.user : null;
  const predictions = profileDestination(user);
  const tone = health.status === 'healthy' ? 'ok'
    : ['unhealthy', 'degraded'].includes(health.status) ? 'error' : 'unknown';

  // A route opened from the bottom of a long schedule should start at its heading.
  useLayoutEffect(() => {
    document.documentElement.scrollTop = 0;
  }, [pathname]);

  function signOut() {
    onSignOut();
    navigate('/', { replace: true });
  }

  return (
    <header className="navBar" style={{ "--fan-light": teamAccent(user?.team) }}>
      <div className="navBar__surface">
        <Link className="navBar__brand" to={user ? predictions : '/'}>
          <Brand />
        </Link>
        <nav className="navBar__links" aria-label="Primary">
          {destinations.map(({ to, label, path }) => (
            <NavLink key={to} end to={to === '/app' ? predictions : to} className="navBar__link">
              <Icon path={path} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="navBar__meta">
          <span className={`navBar__status navBar__status--${tone}`} title={health.reason || label}>
            <span aria-hidden="true" className="navBar__dot" />
            <span className="navBar__health">{label}</span>
          </span>
          <ModeSwitch />
          {user && (
            <Link to="/settings" className="navBar__user" aria-label={[`Manage or switch profiles, ${user.name}`, teamInfo(user.team)?.name].filter(Boolean).join(", ")}>
              <ProfileBadge {...user} />
              <span>{user.name}</span>
            </Link>
          )}
          {user && typeof onSignOut === 'function' && (
            <button type="button" className="navBar__signOut" onClick={signOut} title="Sign out" aria-label="Sign out">
              <Icon path="M10 4H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h5M9 12h12m-5-5 5 5-5 5" />
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
