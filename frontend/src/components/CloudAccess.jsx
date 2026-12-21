import { useState } from 'react';
import { Navigate } from 'react-router-dom';
import { ProfilePicker } from './Profiles';
import { profileDestination } from '../utils/localProfiles';

export default function CloudAccess({ session, destination }) {
  const [local, setLocal] = useState(false);
  const [email, setEmail] = useState('');
  const [code, setCode] = useState('');
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  // Navigate only after the verified session has reached the route guard.
  if (session.cloud) return <Navigate replace to={profileDestination(session.user, destination)} />;
  if (local || !session.cloudAccess) return <div className="landing-local">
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
        await session.cloudAccess.enter(email.trim(), code.trim());
      }
    } catch {
      setError(sent ? 'Could not sign in. Check your code and connection.' : 'Could not send a code. Check your email address and try again in a minute.');
    } finally { setBusy(false); }
  }

  return <section className="profile-panel landing-login" aria-label="Sign in">
    <h2>{sent ? 'Check your inbox' : 'Sign in or join'}</h2>
    <p className="profile-privacy">{sent ? 'Enter the code sent to ' + email :
      'Get a one-time email code to keep your picks in sync across devices.'}</p>
    <form className="profile-form" onSubmit={submit}>
      {sent ? <label key="code">Verification code
        <input type="text" autoFocus required autoComplete="one-time-code" inputMode="numeric" value={code}
          onChange={e => setCode(e.target.value.trim())} disabled={busy} />
      </label> : <label key="email">Email address
        <input required type="email" autoComplete="email" autoCapitalize="none" spellCheck={false} value={email} placeholder="you@example.com"
          onChange={e => setEmail(e.target.value)} disabled={busy} />
      </label>}
      {error && <p role="alert" className="profile-error">{error}</p>}
      <button className="profile-action" disabled={busy}>{busy ? 'Please wait…' : sent ? 'Verify and continue' : 'Email me a code'}</button>
      {sent ? <button type="button" className="profile-link" disabled={busy}
        onClick={() => { setCode(''); setError(''); setSent(false); }}>Change email or request a new code</button>
        : <>
          <span className="landing-divider">or</span>
          <button type="button" className="profile-action secondary" disabled={busy} onClick={() => setLocal(true)}>
            <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" fill="none"
              stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
              <rect x="2" y="3" width="20" height="14" rx="2.5" /><path d="M12 17v4m-5 0h10" />
            </svg>
            Use a browser-only profile
          </button>
        </>}
    </form>
  </section>;
}
