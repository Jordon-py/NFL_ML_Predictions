import { useLocation } from 'react-router-dom';
import Brand from '../components/Brand';
import CloudAccess from '../components/CloudAccess';
import { getDashboardDestination, parseSlateLink } from '../utils/slateLinks';
import './LandingPage.css';

export default function LandingPage({ authSession, adminEntry = false }) {
  const from = useLocation().state?.from;
  const destination = adminEntry || /^\/admin\/?(?:\?|$)/i.test(from || '') ? '/admin'
    : ['/history', '/stats', '/settings'].includes(from) ? from
    : from ? getDashboardDestination(from) : null;
  const slate = parseSlateLink(destination?.split('?')[1]);

  return (
    <main className="landing-shell">
      <section className="landing-feature" aria-labelledby="landing-title">
        <img className="landing-art" src="/gameday-night.webp" width="1536" height="1024"
          alt="" fetchpriority="high" />
        <Brand />
        <div className="landing-copy">
          <p className="landing-kicker">{slate ? `${slate.season} season · Week ${slate.week}` : 'Weekly NFL forecasts'}</p>
          <h1 id="landing-title">Your week.<br /><span>Your picks.</span></h1>
          <p className="landing-description">Compare win chances, save your picks and see how they match the final scores.</p>
        </div>
        <div className="landing-yardline" aria-hidden="true">
          {[10, 20, 30, 40, 50, 40, 30, 20, 10].map((yard, i) => <span key={i}>{yard}</span>)}
        </div>
      </section>
      <div className="landing-access">
        <CloudAccess session={authSession} destination={destination} />
      </div>
    </main>
  );
}
