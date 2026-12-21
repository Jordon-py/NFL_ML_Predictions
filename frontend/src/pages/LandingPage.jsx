import { useLocation } from 'react-router-dom';
import { ProfilePicker } from '../components/Profiles';
import { getDashboardDestination, parseSlateLink } from '../utils/slateLinks';
import './LandingPage.css';

export default function LandingPage({ authSession }) {
  const from = useLocation().state?.from;
  const destination = ['/history', '/stats', '/settings'].includes(from) ? from
    : from ? getDashboardDestination(from) : null;
  const slate = parseSlateLink(destination?.split('?')[1]);

  return (
    <main className="landing-shell">
      <header className="landing-brand">
        <svg width="37" height="37" aria-hidden="true" viewBox="0 0 40 40" fill="none">
          <path d="M5 32C3 14 12 4 33 5C37 25 24 36 5 32Z" fill="#85ddff" />
          <path d="M12 25 26 11m-11 2 8 8m-12-4 8 8m0-16 8 8" stroke="#06192b" strokeWidth="2.3" strokeLinecap="round" />
        </svg>
        NFL Predict
      </header>
      <div className="landing-hero">
        <section className="landing-copy">
          <p className="landing-kicker">{slate ? `${slate.season} season · Week ${slate.week}` : 'Weekly NFL forecasts'}</p>
          <h1>Your week.<br /><span>Your picks.</span></h1>
          <p>Compare matchups, save forecasts and see how your picks stack up against the final scores.</p>
          <svg className="landing-play" viewBox="0 0 320 86" fill="none" stroke="currentColor" strokeWidth="2.6"
            aria-hidden="true" strokeLinecap="round" strokeLinejoin="round">
            <g opacity=".5" strokeDasharray="2 9"><path d="M3 48h309" /></g>
            <path d="M18 62V32l24-21m-13 0h13v13M86 62V31l40-18m-15-5 15 5-5 13M231 62V31h57m-10-10 10 10-10 10"/>
            {[18, 86, 139, 160, 181, 231, 300].map((x) => <circle key={x} cx={x} cy="69" r="6.5" />)}
            <g stroke="#ffc98a"><path d="m54 32 9 9m0-9-9 9m113-25 9 9m0-9-9 9m34 4 9 9m0-9-9 9" /></g>
          </svg>
        </section>
        <ProfilePicker session={authSession} destination={destination} />
      </div>
    </main>
  );
}
