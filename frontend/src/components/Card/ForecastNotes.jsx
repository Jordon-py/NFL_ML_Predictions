import { useState } from 'react';
import { getPremiumExplanation } from '../../api/client.js';
import { buildMatchupKey } from '../../utils/gameUtils.js';
import CoachPrompt from '../../intelligence/CoachPrompt.jsx';
import styles from './Card.module.css';

function readCommentary(prediction) {
  if (prediction?.expert_prediction?.used_llm === false) return '';
  const notes = prediction?.expert_reasoning
    ?? prediction?.expert_prediction?.reasoning
    ?? prediction?.expert_prediction?.reasoning_sentences;
  if (Array.isArray(notes)) return notes.filter((line) => typeof line === 'string').join('\n').trim();
  return typeof notes === 'string' ? notes.trim() : '';
}

export default function ForecastNotes({ matchup, prediction, onRefresh }) {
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
      if (response?.used_llm === false && response.error_code === 'usage_required') {
        setStatus('quota');
        return;
      }
      if (!reply || response.used_llm !== true || !response.prediction || /^Premium AI analysis is temporarily unavailable/i.test(reply)) {
        throw new Error('No generated commentary');
      }
      const current = response.prediction;
      const model = prediction?.prediction_source ?? prediction?.insight?.model;
      if ((model && current.prediction_source !== model) || buildMatchupKey(current) !== buildMatchupKey(matchup)
        || ['home_score', 'away_score', 'home_win_probability'].some(key =>
          Number.isFinite(prediction?.[key])
          && (!Number.isFinite(current[key]) || Math.abs(prediction[key] - current[key]) > .0001))) {
        setStatus('changed');
        return;
      }
      setRemoteNotes(reply);
      setStatus('ready');
    } catch {
      setStatus('error');
    }
  };

  if (!notes && !canRequest) return null;

  return (
    <div className={styles.forecastNotes}>
      <h3>AI commentary</h3>
      <p className={styles.notesHint}>Commentary is separate from the score and win chances above.</p>
      <div role="status" aria-live="polite">{notes && <p className={styles.notesText}>{notes}</p>}</div>
      {!notes && (
        <>
          {status !== 'quota' && <button type="button" className={styles.premiumButton} onClick={requestNotes} disabled={status === 'loading'}>
            {status === 'loading' ? 'Loading commentary…' : status === 'error' ? 'Retry commentary' : 'Load commentary'}
          </button>}
          {status === 'changed' && (onRefresh
            ? <p role="status">The forecast changed. <button type="button" className={styles.textButton} onClick={onRefresh}>Refresh preview</button></p>
            : <p role="status">The current forecast differs from this saved game. Your original scores are unchanged.</p>)}
          {(status === 'quota' || status === 'error') && <>
            <p role="status">Commentary is unavailable. The forecast is unchanged.</p>
            <CoachPrompt season={Number(matchup.season)} week={Number(matchup.week)} matchup={matchup} />
          </>}
        </>
      )}
    </div>
  );
}
