import { useId, useState } from 'react';
import { teams, teamInfo, teamAccent } from '../utils/teams';
import './TeamPicker.css';

export function TeamLogo({ code, badge = false }) {
  const [attempt, setAttempt] = useState(0);
  const team = teamInfo(code);
  if (!team) return null;
  if (attempt > 1) return badge ? <b className="team-code">{code}</b> : <span className="team-placeholder">★</span>;
  return <img src={attempt ? team.fallback : team.logo} alt="" width="48" height="48"
    referrerPolicy="no-referrer" draggable="false" onError={() => setAttempt(n => n + 1)} />;
}

export default function TeamPicker({ team, onChange, disabled = false, legend = "Favorite team" }) {
  const group = useId();
  return <fieldset className="team-picker" disabled={disabled}>
    <legend>{legend}</legend>
    <div className="team-grid-picks">
      {teams.map(code => {
        const { name } = teamInfo(code);
        return <label key={code} title={name} style={{ '--club': teamAccent(code) }}>
          <input type="radio" name={group} value={code} checked={code === team}
            aria-label={name + ' (' + code + ')'} onChange={() => onChange(code)} />
          <span className="team-tile" aria-hidden="true">
            <TeamLogo code={code} />
            <span>{code}</span>
            <svg viewBox="0 0 16 16" width="15" height="15">
              <circle cx="8" cy="8" r="8" /><path d="m4.6 8.4 2.2 2.2 4.7-5" />
            </svg>
          </span>
        </label>;
      })}
    </div>
  </fieldset>;
}
