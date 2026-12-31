import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ProfileForm, ProfilePicker } from '../components/Profiles';
import { AppearanceSettings } from '../components/FanTheme';
import NavBar from '../components/NavBar/NavBar';
import { profileDestination } from '../utils/localProfiles';

function AdminLink() {
  const [allowed, setAllowed] = useState(false);
  useEffect(() => {
    let current = true;
    import('../api/neonAccounts').then(api => api.isAdmin())
      .then(result => { if (current) setAllowed(result === true); })
      .catch(() => {}); // A missing reporting service should never block profile edits.
    return () => { current = false; };
  }, []);
  return allowed ? <Link to="/admin">Admin dashboard →</Link> : null;
}

export default function ProfilePage({ authSession, onSignOut, health }) {
  const { user } = authSession;
  const count = user.history.length;
  const savedLabel = `${count} saved forecast${count === 1 ? '' : 's'}`;
  const navigate = useNavigate();
  const [removing, setRemoving] = useState(false);
  const [message, setMessage] = useState('');

  function edit(fields) {
    const result = authSession.editProfile(fields);
    function report(reply) { setMessage(reply.ok ? 'Profile saved.' : ''); return reply; }
    if (result?.then) return result.then(report);
    report(result);
    return result;
  }

  function remove() {
    const result = authSession.removeProfile();
    if (result.ok) navigate('/', { replace: true });
    else setMessage(result.message);
  }

  return <>
    <NavBar state={{ health }} authSession={authSession} onSignOut={onSignOut} />
    <main className="profile-account">
      <h1>Your profile</h1>
      <div className="profile-columns">
        <section className="profile-panel" aria-label="Edit profile">
          <h2>{user.name}</h2>
          <div className="profile-shortcuts">
            {authSession.cloud && <AdminLink key={authSession.userId} />}
            <Link to="/history">{savedLabel}</Link>
            <Link to={profileDestination(user)}>{user.slate ? `Resume Week ${user.slate.week}` : 'View games'} →</Link>
          </div>
          <ProfileForm key={user.name + user.color + user.team} profile={user} onSubmit={edit} action="Save changes" />
          {message && <p role="status">{message}</p>}
          {!authSession.cloud && (removing ? <div className="profile-confirm">
            <p>Remove {user.name}{count > 0 ? ` and ${savedLabel}` : ''} from this browser? This cannot be undone.</p>
            <button type="button" className="profile-link" onClick={() => setRemoving(false)}>Cancel</button>
            <button type="button" className="profile-link danger" onClick={remove}>Yes, remove profile</button>
          </div> : <button type="button" className="profile-link danger"
            onClick={() => { setRemoving(true); setMessage(''); }}>Remove profile</button>)}
        </section>
        {authSession.cloud ? <section className="profile-panel">
          <AppearanceSettings />
          <h2>Verified account</h2>
          <p style={{ overflowWrap: 'anywhere' }}>{user.email}</p>
          <p className="profile-privacy">Your forecasts and last viewed week sync across devices. We count signed-in feature use by the last day you opened each feature. Browser-only profiles stay on this device.</p>
          <button className="profile-action secondary" onClick={onSignOut}>Sign out</button>
        </section> : <ProfilePicker session={authSession} account />}
      </div>
    </main>
  </>;
}
