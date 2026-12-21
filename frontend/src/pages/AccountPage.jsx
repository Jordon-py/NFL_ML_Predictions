import { useState } from 'react';
import { Link } from 'react-router-dom';
import NavBar from '../components/NavBar/NavBar';
import './AccountPage.css';

export default function AccountPage({ authSession, onSignOut, health }) {
  const { user, rename } = authSession;
  const [name, setName] = useState(user.name);
  const [status, setStatus] = useState('');
  const saving = status === 'Saving…';
  async function save(event) {
    event.preventDefault();
    setStatus('Saving…');
    try {
      await rename(name.trim());
      setName(name.trim());
      setStatus('Display name saved.');
    } catch { setStatus('Could not save your name. Try again.'); }
  }

  return <>
    <NavBar state={{ health }} authSession={authSession} onSignOut={onSignOut} />
    <main className="fan-profile">
      <h1>Account</h1>
      <section>
        <span className="verified">{__SAMPLE_PREVIEW__ ? 'Sample email' : 'Verified email'}</span>
        <h2>{user.email}</h2>
        <form onSubmit={save}>
          <label htmlFor="display-name">Display name</label>
          <input id="display-name" autoComplete="nickname" required maxLength={48} value={name}
            onChange={e => { setName(e.target.value); setStatus(''); }} disabled={saving}/>
          <button disabled={saving || !name.trim() || name.trim() === user.name}>Save changes</button>
          <span role="status">{status}</span>
        </form>
      </section>
      <section>
        <h2>Private forecast history</h2>
        <p>{__SAMPLE_PREVIEW__ ? 'Your sample history is stored in this tab. Switch profiles with Sign out.' :
          'Use your verified email on another device to open the same forecasts. Request a new code whenever you need to sign in.'}</p>
        <Link to="/history">Manage saved predictions →</Link>
      </section>
    </main>
  </>;
}
