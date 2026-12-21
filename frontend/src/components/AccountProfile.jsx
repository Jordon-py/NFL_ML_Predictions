import { useEffect, useState } from 'react';
import { teams } from '../api/accounts';
import './AccountProfile.css';

export default function AccountProfile({ authSession, onSignOut, savedCount }) {
  const [name, setName] = useState('');
  const [team, setTeam] = useState('');
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setName(authSession.profile?.display_name || '');
    setTeam(authSession.profile?.favorite_team || '');
  }, [authSession.profile]);
  async function save(event) {
    event.preventDefault();
    setBusy(true); setNotice(null);
    try {
      await authSession.updateProfile(name, team);
      setNotice({ text: 'Profile saved. Your changes are available on other devices.' });
    } catch (error) {
      setNotice({ error: true, text: error.message || 'Could not save the profile.' });
    } finally { setBusy(false); }
  }
  return (
    <div className="settings-page__card profile-card">
      <p className="settings-page__eyebrow">Account</p>
      <h1>Your profile</h1>
      {authSession.verified ? (
        <>
          <div className="profile-identity">
            <p><strong>Verified email</strong><br />{authSession.user?.email}</p>
          </div>
          {Number.isInteger(savedCount) && <p><strong>{savedCount}</strong> {savedCount === 1 ? "saved forecast" : "saved forecasts"}.</p>}
          <p>Your saved forecasts belong to this account. Older local history is not imported automatically.</p>
          {authSession.profileStatus === 'loading' ? <p role="status">Loading your profile…</p> : (
            <form onSubmit={save}>
              {authSession.profileStatus === 'error' && <p role="alert">Your saved profile could not be loaded. Reload before editing.</p>}
              <label>Display name <input value={name} onChange={(e) => setName(e.target.value)} required maxLength={50} autoComplete="nickname" /></label>
              <label>Favorite team <select value={team} onChange={(e) => setTeam(e.target.value)}>
                <option value="">No favorite selected</option>
                {teams.map((code) => <option key={code} value={code}>{code}</option>)}
              </select></label>
              <button type="submit" disabled={busy || authSession.profileStatus === 'error'}>{busy ? 'Saving…' : 'Save profile'}</button>
            </form>
          )}
        </>
      ) : <p>You’re using a local session on this device. Your email is not verified and this is not a cross-device profile.</p>}
      <button type="button" className="profile-signout" onClick={async () => {
        const result = await onSignOut?.();
        if (result?.ok === false) setNotice({ error: true, text: 'Sign-out did not finish. Close this window and try again.' });
      }}>Sign out</button>
      {notice && <p role={notice.error ? 'alert' : 'status'}>{notice.text}</p>}
    </div>
  );
}
