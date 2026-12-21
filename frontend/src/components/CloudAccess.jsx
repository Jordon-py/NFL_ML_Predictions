import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ProfilePicker } from './Profiles';
import { profileDestination } from '../utils/localProfiles';

export default function CloudAccess({ session, destination }) {
  const navigate = useNavigate();
  const [local, setLocal] = useState(false);
  const [email, setEmail] = useState('');
  const [code, setCode] = useState('');
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  if (session.cloud) return <section className="profile-panel">
    <h2>Welcome back, {session.user.name}</h2>
    <Link className="profile-action" to={profileDestination(session.user, destination)}>Continue</Link>
    <button className="profile-link" onClick={session.signOut}>Sign out</button>
  </section>;
  if (local || !session.cloudAccess) return <div>
    <ProfilePicker session={session} destination={destination} />
    {session.cloudAccess && <button className="profile-action secondary" onClick={() => setLocal(false)}>Sign in with email</button>}
  </div>;

  async function submit(event) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      if (!sent) {
        await session.cloudAccess.requestCode(email.trim());
        setSent(true);
      } else {
        const profile = await session.cloudAccess.enter(email.trim(), code.trim());
        navigate(profileDestination(profile, destination), { replace: true });
      }
    } catch {
      setError(sent ? 'Could not sign in. Check your code and connection.' : 'Could not send a code. Check your email address and try again in a minute.');
    } finally { setBusy(false); }
  }

  return <section className="profile-panel" aria-label="Sign in">
    <h2>{sent ? 'Check your inbox' : 'Sign in or create an account'}</h2>
    <p className="profile-privacy">{sent ? 'Enter the code sent to ' + email :
      'Keep your profile and picks in sync across devices. No password needed.'}</p>
    <form className="profile-form" onSubmit={submit}>
      {sent ? <label key="code">Verification code
        <input type="text" autoFocus required autoComplete="one-time-code" inputMode="numeric" value={code}
          onChange={e => setCode(e.target.value.trim())} disabled={busy} />
      </label> : <label key="email">Email address
        <input required type="email" autoComplete="email" value={email} placeholder="you@example.com"
          onChange={e => setEmail(e.target.value)} disabled={busy} />
      </label>}
      {error && <p role="alert" className="profile-error">{error}</p>}
      <button className="profile-action" disabled={busy}>{busy ? 'Please wait…' : sent ? 'Verify and continue' : 'Email me a code'}</button>
      {sent ? <button type="button" className="profile-link" disabled={busy}
        onClick={() => { setCode(''); setError(''); setSent(false); }}>Change email or request a new code</button>
        : <button type="button" className="profile-link" disabled={busy} onClick={() => setLocal(true)}>Use a browser-only profile</button>}
    </form>
  </section>;
}
