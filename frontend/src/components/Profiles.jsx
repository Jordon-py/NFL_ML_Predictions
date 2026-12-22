import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { COLORS, NAME_LIMIT, cleanName, profileDestination } from '../utils/localProfiles';
import TeamPicker, { TeamLogo } from './TeamPicker';
import { isTeam, teamAccent, teamInfo } from '../utils/teams';
import './Profiles.css';

export function ProfileBadge({ name, color, team }) {
  if (isTeam(team)) return <span className="profile-badge profile-club" data-code={team} aria-hidden="true"
    style={{ '--club': teamAccent(team) }} title={teamInfo(team).name}>
    <TeamLogo key={team} code={team} badge />
  </span>;
  const initials = cleanName(name).split(' ').slice(0, 2).map((part) => [...part][0]).join('').toUpperCase();
  return <span aria-hidden="true" className="profile-badge" style={{ '--badge': COLORS[color] || COLORS.Sky }}>
    {initials || <svg viewBox="0 0 32 32" width="28" fill="none" stroke="currentColor" strokeWidth="2.6">
      <circle cx="16" cy="10" r="5" /><path d="M5 28v-2a11 8 0 0 1 22 0v2" />
    </svg>}
  </span>;
}

export function ProfileForm({ profile, onSubmit, onCancel, hasLegacy, action }) {
  const [name, setName] = useState(profile?.name || '');
  const [team, setTeam] = useState(profile?.team ?? null);
  const [choosing, setChoosing] = useState(false);
  const [color, setColor] = useState(profile?.color || 'Sky');
  const [error, setError] = useState('');
  const [email, setEmail] = useState('');
  const [recover, setRecover] = useState(false);

  function submit(event) {
    event.preventDefault();
    const result = onSubmit({ name, color, team }, recover ? email : '');
    if (result?.then) result.then(reply => setError(reply.ok ? '' : reply.message));
    else setError(result.ok ? '' : result.message);
  }

  return (
    <form className="profile-form" onSubmit={submit} onChange={() => setError('')}
      onKeyDown={(event) => { if (event.key === 'Escape') onCancel?.(); }}>
      <div className="profile-identity">
        <ProfileBadge name={name} color={color} team={team} />
        <label>Display name
          <input type="text" value={name} autoComplete="off" maxLength={NAME_LIMIT}
            required onChange={(event) => setName(event.target.value)} placeholder="Your name or nickname" />
        </label>
      </div>
      <details className="club-options" onToggle={e => setChoosing(e.currentTarget.open)}>
        <summary>Favorite team &nbsp; <strong>{teamInfo(team)?.name || 'Choose a team'}</strong></summary>
        {choosing && <TeamPicker team={team} onChange={setTeam} />}
        {team && <button type="button" className="profile-link" onClick={() => setTeam(null)}>Use initials instead</button>}
      </details>
      {!team && <fieldset>
        <legend>Profile color</legend>
        <div className="profile-palette">
          {Object.entries(COLORS).map(([key, value]) => (
            <label key={key} title={key}>
              <input type="radio" name="color" value={key} aria-label={key}
                checked={color === key} onChange={() => setColor(key)} />
              <span style={{ background: value }} aria-hidden="true">{color === key ? '✓' : ''}</span>
            </label>
          ))}
        </div>
      </fieldset>}
      {hasLegacy && !profile && <div>
        <button className="profile-link" type="button" aria-expanded={recover}
          onClick={() => { setRecover(!recover); setEmail(''); setError(''); }}>
          {recover ? 'Skip recovery' : 'Recover earlier forecasts'}
        </button>
        {recover && <label>Previous email on this browser
          <input type="email" autoComplete="off" required value={email} onChange={(event) => setEmail(event.target.value)} />
          <small>Used only to find the saved copy on this device.</small>
        </label>}
      </div>}
      {error && <p className="profile-error" role="alert">{error}</p>}
      <button className="profile-action" type="submit">{action}<span aria-hidden="true">→</span></button>
      {onCancel && <button className="profile-link" type="button" onClick={onCancel}>Cancel</button>}
    </form>
  );
}

export function ProfilePicker({ session, destination, account = false }) {
  const navigate = useNavigate();
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState('');
  const choices = session.profiles.filter((p) => !account || p.id !== session.userId);
  const creating = adding || (!account && !choices.length);
  const linkedWeek = destination?.startsWith('/app?') ? new URLSearchParams(destination.split('?')[1]).get('week') : null;

  function enter(result) {
    if (result.ok) navigate(profileDestination(result.profile, destination), { replace: true });
    else setError(result.message);
    return result;
  }

  return (
    <section className="profile-panel" aria-labelledby="profile-picker-title">
      <h2 id="profile-picker-title">{creating ? 'Create your profile' : account ? 'Switch profiles' : 'Who’s picking?'}</h2>
      {creating ? <>
        <p>Choose a display name and an optional team. No email or password needed.</p>
        <ProfileForm hasLegacy={session.hasLegacy}
          onSubmit={(fields, email) => enter(session.addProfile(fields, email))}
          onCancel={account || choices.length ? () => { setAdding(false); setError(''); } : null}
          action={linkedWeek ? `Create profile & open Week ${linkedWeek}` : 'Create profile'} />
      </> : <>
        {!account && <p>{linkedWeek ? `Choose a profile to open Week ${linkedWeek}.` : 'Choose a profile to pick up where you left off.'}</p>}
        {account && !choices.length && <p>Add another profile to keep everyone’s forecasts separate.</p>}
        <div className="profile-list">
          {choices.map((p) => (
            <button className="profile-choice" key={p.id} type="button" aria-label={`Open ${p.name}`}
              onClick={() => enter(session.openProfile(p.id))}>
              <ProfileBadge {...p} />
              <span className="profile-line"><strong>{p.name}</strong>
                <small>{p.slate ? `${p.slate.season} · Week ${p.slate.week} · ` : ''}
                  {p.history.length} saved</small>
              </span>
              <span className="profile-arrow" aria-hidden="true">→</span>
            </button>
          ))}
        </div>
        {error && <p className="profile-error" role="alert">{error}</p>}
        <button className="profile-action secondary" type="button"
          onClick={() => { setAdding(true); setError(''); }}><span aria-hidden="true">+</span>Add profile</button>
      </>}
      <p className="profile-privacy">
        <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.7">
          <rect x="2.5" y="4" width="19" height="13" rx="2" /><path d="M12 17v4m-5 0h10" />
        </svg>
        Profiles stay in this browser. Anyone using it can open them. Clearing site data removes them.
      </p>
    </section>
  );
}
