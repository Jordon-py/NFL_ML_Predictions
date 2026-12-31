import { useEffect, useRef, useState } from 'react';
import { Navigate } from 'react-router-dom';
import { ProfileBadge, ProfilePicker } from './Profiles';
import TeamPicker from './TeamPicker';
import { teamInfo } from '../utils/teams';
import { cleanName, displayError, NAME_LIMIT, privateError, PRIVATE_LIMIT, respectful } from '../utils/identity';
import { profileDestination } from '../utils/localProfiles';

const headings = {
  signin: 'Welcome back',
  signup: 'Create your account',
  code: 'Check your inbox',
  details: 'Finish your profile',
  team: 'Pick your team',
};

// Navigation only. Every report still checks the admin grant in Postgres.
function DefaultDestination({ user }) {
  const [admin, setAdmin] = useState(null);
  useEffect(() => {
    let current = true;
    const finish = allowed => {
      if (!current) return;
      current = false;
      clearTimeout(timer);
      setAdmin(allowed === true);
    };
    const timer = setTimeout(() => finish(false), 5000);
    import('../api/neonAccounts').then(api => api.isAdmin()).then(finish, () => finish(false));
    return () => { current = false; clearTimeout(timer); };
  }, []);
  if (admin === null) return <p role="status">Opening account…</p>;
  return <Navigate replace to={admin ? '/admin' : profileDestination(user)} />;
}

export default function CloudAccess({ session, destination }) {
  const [step, setStep] = useState('signin');
  const [email, setEmail] = useState('');
  const [name, setName] = useState('');
  const [realName, setRealName] = useState('');
  const [team, setTeam] = useState(null);
  const [code, setCode] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const title = useRef(null);
  const codeField = useRef(null);
  const origin = useRef('signin');
  const initial = step === 'signin' || step === 'signup';
  const personal = step === 'signup' || step === 'details';

  useEffect(() => {
    if (step === 'code') codeField.current?.focus();
    if (step === 'team' || step === 'details') {
      title.current?.focus({ preventScroll: true });
      title.current?.scrollIntoView?.({ block: 'nearest' });
    }
  }, [step]);

  const adminEntry = destination === '/admin';
  if (session.cloud) return destination ? <Navigate replace to={destination} />
    : <DefaultDestination key={session.userId} user={session.user} />;
  if (step === 'local' || !session.cloudAccess) return <div className="landing-local">
    <ProfilePicker session={session} destination={destination} />
    {session.cloudAccess && <button className="profile-action secondary" onClick={() => move('signin')}>Sign in with email</button>}
  </div>;

  function move(next) {
    setError('');
    setCode('');
    setStep(next);
  }

  async function cancel() {
    setBusy(true);
    try {
      await session.cloudAccess.cancelSignup();
      setName('');
      setRealName('');
      setTeam(null);
      move('signin');
    } catch {
      setError('Unable to sign out. Check your connection and try again.');
    } finally { setBusy(false); }
  }

  async function submit(event) {
    event.preventDefault();
    if (busy) return;
    setError('');
    if (personal) {
      const problem = privateError(realName) || displayError(name);
      if (problem) { setError(problem); return; }
      if (step === 'details') { move('team'); return; }
    }
    setBusy(true);
    try {
      if (initial) {
        origin.current = step;
        await session.cloudAccess.requestCode(email.trim());
        move('code');
      } else if (step === 'code') {
        const result = await session.cloudAccess.enter(email.trim(), code.trim());
        if (result?.needsProfile && adminEntry) {
          await session.cloudAccess.cancelSignup();
          move('signin');
          setError('Use the email address of an existing admin account.');
        } else if (result?.needsProfile) move(origin.current === 'signup' ? 'team' : 'details');
      } else if (step === 'team' && team) {
        await session.cloudAccess.register({ name, realName, team });
      }
    } catch (failure) {
      if (step === 'team' && failure?.code === '23514') {
        move('details');
        setError(respectful);
      } else if (step === 'team') setError('Could not finish signup. Retry or start over with a new email code.');
      else if (step === 'code') setError('Could not sign in. Check your code and connection.');
      else setError('Could not send a code. Check your email address and try again in a minute.');
    } finally { setBusy(false); }
  }

  const heading = adminEntry && initial ? 'Admin sign in' : headings[step];
  return <section className={'profile-panel landing-login access-' + step} aria-label={heading}>
    {initial && !adminEntry && <div className="access-mode" role="group" aria-label="Account access">
      <button type="button" disabled={busy} aria-pressed={step === 'signin'} onClick={() => move('signin')}>Sign in</button>
      <button type="button" disabled={busy} aria-pressed={step === 'signup'} onClick={() => move('signup')}>Sign up</button>
    </div>}
    <header className="access-heading">
      {step === 'team' && <span className="landing-kicker">Final step</span>}
      <h2 ref={title} tabIndex={-1}>{heading}</h2>
      {step !== 'team' && <p>{step === 'code' ? 'Enter the code sent to ' + email.trim() + '.' :
        adminEntry ? 'Use your verified admin email to open the dashboard.' :
        step === 'signin' ? 'Sign in with an email code to sync your picks.' :
        'Only your display name and team appear on your badge.'}</p>}
    </header>
    <form className="profile-form" onSubmit={submit} onChange={() => setError('')}>
      {initial && <label key="email">Email address
        <input required type="email" autoComplete="email" autoCapitalize="none" spellCheck={false}
          value={email} placeholder="you@example.com" onChange={e => setEmail(e.target.value)} disabled={busy} />
      </label>}
      {personal && <>
        <label key="private"><span className="private-label">Real name
          <small><svg viewBox="0 0 20 20" aria-hidden="true"><rect x="4" y="9" width="12" height="9" rx="2" />
            <path d="M6 9V6a4 4 0 1 1 8 0v3" /></svg>Private</small></span>
          <input required type="text" autoComplete="name" aria-label="Real name" placeholder="Your full name"
            maxLength={PRIVATE_LIMIT} value={realName} disabled={busy} onChange={e => setRealName(e.target.value)} />
        </label>
        <label key="display">Display name
          <input required type="text" autoComplete="nickname" maxLength={NAME_LIMIT} spellCheck={false}
            disabled={busy} value={name} placeholder="Your fan name" onChange={e => setName(e.target.value)} />
        </label>
      </>}
      {step === 'code' && <label key="code">Verification code
        <input type="text" ref={codeField} required autoComplete="one-time-code" inputMode="numeric" value={code}
          onChange={e => setCode(e.target.value.trim())} disabled={busy} />
      </label>}
      {step === 'team' && <>
        <div className="team-preview" aria-live="polite">
          <ProfileBadge name={name} team={team} />
          <div><strong>{cleanName(name)}</strong><small>{teamInfo(team)?.name || 'Tap a logo for your profile badge'}</small></div>
          <button className="profile-link" type="button" disabled={busy} onClick={() => move('details')}>Edit</button>
        </div>
        <TeamPicker team={team} onChange={setTeam} disabled={busy} />
      </>}
      <div className="access-submit">
        {error && <p role="alert" className="profile-error">{error}</p>}
        <button className="profile-action" type="submit" disabled={busy || (step === 'team' && !team)}>
          {busy ? 'Please wait…' : step === 'code' ? 'Verify and continue' :
            step === 'team' ? 'Create account' : step === 'details' ? 'Continue to teams' : 'Email me a code'}
        </button>
      </div>
      {step === 'code' && <button type="button" className="profile-link" disabled={busy}
        onClick={() => move(origin.current)}>Change email or request a new code</button>}
      {(step === 'team' || step === 'details') &&
        <button type="button" className="profile-link" disabled={busy} onClick={cancel}>Cancel signup</button>}
      {initial && !adminEntry && <>
        <span className="landing-divider">or</span>
        <button type="button" className="profile-action secondary" disabled={busy} onClick={() => move('local')}>
          <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" fill="none"
            stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
            <rect x="2" y="3" width="20" height="14" rx="2.5" /><path d="M3 17h18M12 17v4m-5 0h10" />
          </svg>
          Use a browser-only profile
        </button>
        <small>We count active browsers using a temporary ID that expires after two minutes of inactivity.</small>
      </>}
    </form>
  </section>;
}
