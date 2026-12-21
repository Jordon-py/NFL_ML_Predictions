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
  const [code, setCode] = useState('');
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function openSample(id) {
    setBusy(true);
    const result = await onSignIn(id + '@example.test', 'demo');
    setBusy(false);
    if (result.ok) navigate(destination, { replace: true });
    else setError(result.message);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    const result = await onSignIn(email.trim(), sent ? code : undefined);
    setBusy(false);
    if (!result.ok) {
      setError(result.message);
      return;
    }
    if (!sent) { setSent(true); return; }
    navigate(destination, { replace: true });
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
              <button type="button" className="landing-signout" onClick={onSignOut}>
                Sign out
              </button>
            </>
          ) : __SAMPLE_PREVIEW__ ? (
            <>
              <h2 id="access-title">Explore the preview</h2>
              <p>Alex has two sample picks. Jordan starts with an empty history. Sign out to switch profiles.</p>
              <button disabled={busy} onClick={() => openSample('a')}>Try Alex’s profile</button>
              <button className="landing-signout" disabled={busy} onClick={() => openSample('b')}>Start fresh as Jordan</button>
              {error && <p role="alert">{error}</p>}
            </>
          ) : (
            <>
              <h2 id="access-title">{sent ? 'Check your email' : 'Your private playbook'}</h2>
              {authSession.message && <p role="status">{authSession.message}</p>}
              {authSession.retry && <button onClick={authSession.retry}>Retry session</button>}
              <form onSubmit={handleSubmit} onChange={() => setError('')}>
                {sent ? <>
                  <p>Enter the single-use code sent to {email}.</p>
                  <label>Verification code
                    <input autoFocus required pattern="[0-9]{6,10}" inputMode="numeric"
                      autoComplete="one-time-code" value={code} onChange={e => setCode(e.target.value)} />
                  </label>
                </> : <>
                  <p>Sign in or create your account with a one-time email code. Use the same email to recover access.</p>
                  <label>Email
                    <input required type="email" autoComplete="email" value={email}
                      placeholder="you@example.com" onChange={e => setEmail(e.target.value)} />
                  </label>
                </>}
                {error && <p role="alert">{error}</p>}
                <button type="submit" disabled={busy}>
                  {busy ? 'Please wait…' : !sent ? 'Email me a code' : slate ? `Continue to Week ${slate.week}` : 'Verify and continue'}
                </button>
                {sent && <button className="landing-signout" type="button" disabled={busy}
                  onClick={() => { setCode(''); setSent(false); setError(''); }}>Change email or resend</button>}
              </form>
            </>
          )}
        </section>
      </div>
    </main>
  );
}
