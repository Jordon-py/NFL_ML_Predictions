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

  function handleSubmit(event) {
    event.preventDefault();
    const result = onSignIn(email, password);
    if (!result.ok) {
      setError(result.message);
      return;
    }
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
