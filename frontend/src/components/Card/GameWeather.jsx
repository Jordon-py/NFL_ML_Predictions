import styles from './GameWeather.module.css';

const roofNames = { indoor: 'Indoor', covered: 'Covered', retractable: 'Retractable roof' };
const valid = Number.isFinite;

function conditionsFor({ code, summary }) {
  if (summary) {
    const label = /thunder/i.test(summary) ? 'Storms' : /snow|flurr/i.test(summary) ? 'Snow'
      : /shower|rain|drizzle/i.test(summary) ? 'Rain' : /fog|haze/i.test(summary) ? 'Fog'
        : /cloud|partly/i.test(summary) ? 'Cloudy' : /sun|clear/i.test(summary) ? 'Clear' : 'Weather';
    return [label, summary];
  }
  if (!valid(code)) return ['Weather', ''];
  if (code === 0) return ['Clear', 'Clear'];
  if (code <= 2) return ['Partly cloudy', code === 1 ? 'Mainly clear' : 'Partly cloudy'];
  if (code === 3) return ['Cloudy', 'Overcast'];
  if (code <= 48) return ['Fog', 'Fog'];
  if (code >= 95) return ['Storms', code >= 96 ? 'Thunderstorms with hail' : 'Thunderstorms'];
  if ([56, 57, 66, 67].includes(code)) return ['Ice', 'Freezing rain or drizzle'];
  if ((code >= 71 && code <= 77) || code >= 85) return ['Snow', code === 75 ? 'Heavy snow' : 'Snow'];
  if (code <= 55) return ['Drizzle', 'Drizzle'];
  return ['Rain', code === 65 || code === 82 ? 'Heavy rain' : code === 61 ? 'Light rain' : 'Rain'];
}

// Small, locally drawn symbols stay legible in both glass themes.
function Sky({ label, night }) {
  const sunny = label === 'Clear' || label === 'Partly cloudy';
  const drops = ['Rain', 'Drizzle', 'Ice'].includes(label);
  return (
    <svg className={styles.sky} aria-hidden="true" viewBox="0 0 32 32" fill="none" strokeWidth="1.75"
      stroke="currentColor" strokeLinecap="round" strokeLinejoin="round">
      {sunny && <g transform={label === 'Clear' ? '' : 'translate(0 -2) scale(.79)'}>
        {night ? <path className={styles.moon} fill="currentColor" d="M24.5 19A10.2 10.2 0 0 1 12 6a10.4 10.4 0 1 0 12.5 13Z" /> :
          <g className={styles.sun}><circle fill="currentColor" cx="16" cy="16" r="6.3" />
            <path d="M16 3v3m0 20v3M3 16h3m20 0h3M7 7l2 2m14 14 2 2M7 25l2-2M23 9l2-2" /></g>}
      </g>}
      {label !== 'Clear' && <path className={styles.cloud}
        transform={sunny || label === 'Cloudy' ? 'translate(1 4)' : ''}
        d="M8 20a5 5 0 1 1 1-10 7 7 0 0 1 13.5 1A4.5 4.5 0 1 1 23 20Z" />}
      {drops && <path d="m10 23-2 4m9-4-3 6m10-6-2 4" />}
      {label === 'Storms' && <path className={styles.sun} fill="currentColor" d="M16 18h4l-3 5h3l-7 7 2-6h-3Z" />}
      {label === 'Snow' && <path d="M9 24v4m-2-2h4m6-3v4m-2-2h4m5 0v4m-2-2h4" />}
      {label === 'Fog' && <path d="M5 24h16m-10 4h16" />}
    </svg>
  );
}

function Metric({ rain, children }) {
  return <span className={styles.metric}>
    <svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2"
      fill="none" strokeLinecap="round" strokeLinejoin="round">
      <path d={rain ? 'M12 2Q5 11 5 14a7 7 0 0 0 14 0Q19 11 12 2Z' :
        'M3 8h10a3 3 0 1 0-3-3M2 12h17a3 3 0 1 0-1-6M5 16h9a3 3 0 1 1-3 3'} />
    </svg>
    {children}
  </span>;
}

export default function GameWeather({ game, conditions, loading, started }) {
  // A flexed kickoff may reach the scoreboard before the hourly feed refreshes.
  const sameTime = !game?.kickoff || Date.parse(game.kickoff) === Date.parse(conditions?.kickoff);
  const sameVenue = !game?.venue || !conditions?.venue || game.venue === conditions.venue;
  const estimate = sameTime && sameVenue ? conditions : null;
  const observation = estimate?.weather || game?.weather;
  const venue = game?.venue || estimate?.venue;
  const roof = roofNames[game?.roof || estimate?.roof];
  if (!valid(observation?.temperature_f)) {
    const label = estimate?.availability === 'later' ? 'Forecast closer to kickoff'
      : estimate?.availability === 'tbd' ? 'Weather pending kickoff time'
        : loading ? 'Checking weather…' : 'Weather unavailable';
    return <div className={styles.unavailable}>{roof && roof + ' · '}{label}</div>;
  }

  const { temperature_f, wind_mph, precipitation_pct, daylight, source } = observation;
  const [label, full] = conditionsFor(observation);
  const title = label === 'Clear' && daylight === 1 ? 'Sunny' : label;
  const provider = source === 'open-meteo' ? 'Open-Meteo' : 'ESPN';
  const stale = estimate?.weather ? estimate.stale : game.stale;
  const when = started ? 'Kickoff estimate' : 'Kickoff forecast';
  const accessible = [when, venue, roof && 'Outside · ' + roof, temperature_f + '°F', full,
    valid(wind_mph) && 'Wind ' + wind_mph + ' mph',
    !started && valid(precipitation_pct) && precipitation_pct + '% chance of precipitation',
    stale && 'Last update'].filter(Boolean).join(', ');

  return (
    <details className={styles.weather}>
      <summary aria-label={accessible}>
        <span className={styles.main}>
          <Sky label={label} night={daylight === 0 || /clear/i.test(observation.summary || '')} />
          <strong>{temperature_f}°F</strong>
          <span>{stale ? 'Last update' : roof ? 'Outside' : title}</span>
        </span>
        {roof ? <span className={styles.roof}>{roof}</span> : <>
          {valid(wind_mph) && <Metric>{wind_mph} mph</Metric>}
          {!started && valid(precipitation_pct) && <Metric rain>{precipitation_pct}%</Metric>}
        </>}
        <svg className={styles.chevron} aria-hidden="true" viewBox="0 0 16 16"><path d="m3 6 5 5 5-5" /></svg>
      </summary>
      <div className={styles.report}>
        <strong>{venue || 'Stadium weather'}</strong>
        <span>{when}{full && ' · ' + full}{' · '}{temperature_f}°F</span>
        {(valid(wind_mph) || (!started && valid(precipitation_pct))) &&
          <span>{[valid(wind_mph) && 'Wind ' + wind_mph + ' mph',
            !started && valid(precipitation_pct) && 'Precipitation ' + precipitation_pct + '%'].filter(Boolean).join(' · ')}</span>}
        {roof && <span>Outside the stadium.{roof === 'Retractable roof' && ' Roof position unconfirmed.'}</span>}
        <span>{provider}{stale ? ' · Last available estimate' : ''}</span>
      </div>
    </details>
  );
}
