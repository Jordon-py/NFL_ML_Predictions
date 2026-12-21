import { useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { getDashboardDestination, parseSlateLink } from '../utils/slateLinks';
import './LandingPage.css';

export default function LandingPage({ authSession, onSignIn, onSignOut }) {
  const navigate = useNavigate();
  const location = useLocation();
  const destination = getDashboardDestination(location.state?.from);
  const slate = parseSlateLink(destination.split('?')[1]);
  const [email, setEmail] = useState(authSession.user?.email || '');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [pendingEmail, setPendingEmail] = useState('');
  const [code, setCode] = useState('');
  const [busy, setBusy] = useState(false);

  function handleSubmit(event) {
    event.preventDefault();
    const result = onSignIn(email, password);
    if (!result.ok) {
      setError(result.message);
      return;
    }
    navigate(destination, { replace: true });
  }

  async function submitVerified(event) {
    event.preventDefault();
    if (busy) return;
    setBusy(true); setError('');
    try {
      const result = pendingEmail
        ? await authSession.verifyCode(pendingEmail, code)
        : await authSession.requestCode(email);
      if (!result.ok) { setError(result.message); return; }
      if (pendingEmail) navigate(destination, { replace: true });
      else setPendingEmail(email.trim().toLowerCase());
    } finally { setBusy(false); }
  }

  return (
    <main className="landing-shell">
      <header className="landing-brand">
        <span aria-hidden="true" />
        NFL Predict
      </header>

      <div className="landing-hero">
        <section className="landing-copy">
          <p className="landing-kicker">
            {slate ? `${slate.season} season · Week ${slate.week}` : 'Weekly matchup guide'}
          </p>
          <h1>Game forecasts.<br /><span>Week by week.</span></h1>
          <p>Compare projected scores and win probabilities for NFL matchups.
            Check your predictions against final scores in History.</p>
        </section>

        <section className="landing-panel" aria-labelledby="access-title">
          {authSession.isAuthenticated ? (
            <>
              <h2 id="access-title">Welcome back, {authSession.user?.name}</h2>
              <p>{authSession.user?.email}</p>
              <button type="button" onClick={() => navigate(destination)}>
                {slate ? `Open Week ${slate.week}` : 'Open dashboard'}
              </button>
              <button type="button" className="landing-signout" onClick={async () => {
                const result = await onSignOut?.();
                if (result?.ok === false) setError("Could not sign out. Try again.");
              }}>
                Sign out
              </button>
              {error && <p role="alert">{error}</p>}
            </>
          ) : authSession.authLoading ? (
            <p role="status">Checking your session…</p>
          ) : authSession.verified ? (
            <>
              <h2 id="access-title">{pendingEmail ? 'Check your email' : 'Sign in to your profile'}</h2>
              {!authSession.configured ? <p role="status">Verified accounts are not configured for this preview.</p> : (
                <form onSubmit={submitVerified}>
                  {!pendingEmail ? <label>Email
                    <input required type="email" value={email} autoComplete="email" onChange={(event) => setEmail(event.target.value)} />
                  </label> : <>
                    <p>Enter the sign-in code sent to {pendingEmail}.</p>
                    <label>Verification code
                      <input required value={code} inputMode="numeric" autoComplete="one-time-code" pattern="[0-9]{6,8}"
                        onChange={(event) => setCode(event.target.value)} />
                    </label>
                  </>}
                  {error && <p role="alert">{error}</p>}
                  <button type="submit" disabled={busy}>{busy ? 'Please wait…' : pendingEmail ? 'Verify and continue' : 'Email a sign-in code'}</button>
                  {pendingEmail && <button type="button" className="landing-signout" disabled={busy} onClick={() => {
                    setPendingEmail(''); setCode(''); setError('');
                  }}>Use a different email or request a new code</button>}
                </form>
              )}
            </>
          ) : (
            <>
              <h2 id="access-title">Sign in on this device</h2>
              <form onSubmit={handleSubmit} onChange={() => setError('')}>
                <label>
                  Email
                  <input required name="email" type="email" value={email}
                    onChange={(event) => setEmail(event.target.value)}
                    placeholder="you@example.com" autoComplete="email" />
                </label>
                <label>
                  Local passphrase
                  <input required name="passphrase" type="password" value={password}
                    onChange={(event) => setPassword(event.target.value)}
                    placeholder="At least 6 characters" autoComplete="new-password"
                    aria-describedby="session-note" />
                </label>
                <p id="session-note">
                  Use a throwaway phrase. This browser checks length only and remembers
                  your email. It doesn’t verify your identity.
                </p>
                {error && <p role="alert">{error}</p>}
                <button type="submit">
                  {slate ? `Continue to Week ${slate.week}` : 'Sign in'}
                </button>
              </form>
            </>
          )}
        </section>
      </div>
    </main>
  );
}
