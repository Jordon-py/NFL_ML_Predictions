import { useState } from 'react';
import { getPremiumExplanation } from '../../api/client.js';
import styles from './Card.module.css';

function readCommentary(prediction) {
  const notes = prediction?.expert_reasoning
    ?? prediction?.expert_prediction?.reasoning
    ?? prediction?.expert_prediction?.reasoning_sentences;
  if (Array.isArray(notes)) return notes.filter((line) => typeof line === 'string').join('\n').trim();
  return typeof notes === 'string' ? notes.trim() : '';
}

export default function ForecastNotes({ matchup, prediction }) {
  const [remoteNotes, setRemoteNotes] = useState('');
  const [status, setStatus] = useState('idle');
  const notes = readCommentary(prediction) || remoteNotes;
  const canRequest = Number.isInteger(Number(matchup.season)) && Number(matchup.season) >= 1900
    && Number.isInteger(Number(matchup.week)) && Number(matchup.week) > 0;
  const requestNotes = async () => {
    if (status === 'loading') return;
    setStatus('loading');
    try {
      const response = await getPremiumExplanation({
        home_team: matchup.home_team,
        away_team: matchup.away_team,
        season: Number(matchup.season),
        week: Number(matchup.week),
      });
      const reply = typeof response?.reply === 'string' ? response.reply.trim() : '';
      if (!reply) throw new Error('Empty commentary');
      setRemoteNotes(reply);
      setStatus('ready');
    } catch {
      setStatus('error');
    }
  };

  if (!notes && !canRequest) return null;

  return (
    <details className={styles.forecastNotes}>
      <summary>AI commentary</summary>
      <p className={styles.notesHint}>Commentary is separate from the score and win chances above.</p>
      {notes ? <p className={styles.notesText}>{notes}</p> : (
        <>
          <button type="button" className={styles.premiumButton} onClick={requestNotes} disabled={status === 'loading'}>
            {status === 'loading' ? 'Loading commentary…' : status === 'error' ? 'Retry commentary' : 'Load commentary'}
          </button>
          {status === 'error' && <p role="status">Commentary is unavailable. The forecast is unchanged.</p>}
        </>
      )}
    </details>
  );
}
