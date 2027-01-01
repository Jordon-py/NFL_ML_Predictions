import { useEffect, useRef, useState } from "react";
import { getWeekForecasts, premiumChat } from "../../api/client.js";
import { coachReply, shortcuts } from "./coachReplies.js";
import { buildMatchupKey } from "../../utils/gameUtils.js";
import "./WeekCoach.css";

export default function WeekCoach({ season, week, userId, onForecast, concealed }) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(null);
  // The dashboard remounts this panel for each week and user.
  const weeklyResult = useRef(null);
  // Resolve follow-ups by team on the server. Never send a transcript or other users' turns.
  const lastMatchup = useRef(null);
  const trigger = useRef(null);
  const field = useRef(null);
  const log = useRef(null);

  useEffect(() => {
    if (open) field.current?.focus({ preventScroll: true });
  }, [open]);

  useEffect(() => {
    const feed = log.current;
    if (feed) feed.scrollTop = feed.scrollHeight;
  }, [messages, open, pending]);

  function close() {
    setOpen(false);
    trigger.current?.focus();
  }

  async function ask(request, retry = false) {
    const { rank } = request;
    const message = request.label || request.prompt;
    if (!message || pending) return;
    setFailed(null);
    setPending(true);
    if (!retry) setMessages((items) => [...items, { author: "You", text: message }]);
    try {
      const followUp = !rank && lastMatchup.current && /^(why\b|how (?:about|likely|close)\b|what (?:about|if|makes|could)\b|explain (?:that|it)\b)|\b(they|their|them|that game|this matchup)\b/i.test(message);
      const result = rank
        ? weeklyResult.current ?? await getWeekForecasts(season, week)
        : followUp
          ? await premiumChat(message, season, week, userId, lastMatchup.current.away_team)
          : await premiumChat(message, season, week, userId);
      const answer = coachReply(result, season, week, rank);
      if (!answer) {
        setFailed(request);
        return;
      }
      if (rank && result?.favorites?.length) weeklyResult.current = result;
      const game = !rank && result?.has_prediction ? result.prediction : null;
      const sameGame = game && lastMatchup.current?.away_team === game.away_team
        && lastMatchup.current?.home_team === game.home_team;
      // Let the score prompt take effect before the coach's live log can announce a winner.
      if (game && !sameGame) await onForecast?.(game);
      setMessages((items) => [...items, { ...answer, gameKey: game && buildMatchupKey(game) }]);
      lastMatchup.current = game;
    } catch {
      setFailed(request);
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="week-coach" onKeyDown={(event) => {
      if (open && event.key === "Escape") close();
    }}>
      <button type="button" ref={trigger} aria-expanded={open} aria-controls="coach-panel"
        className="dashboard__btn week-coach__toggle" onClick={() => open ? close() : setOpen(true)}>
        <svg aria-hidden="true" viewBox="0 0 24 24">
          <path d="M10 4c.7 6 2 8 8 9-6 1-7.3 3-8 9-.8-6-2-8-8-9 6-1 7.2-3 8-9ZM19 2v6m-3-3h6" />
        </svg>
        {open ? "Close coach" : "Ask AI Coach"}
      </button>
      <section id="coach-panel" hidden={!open} aria-labelledby="coach-title">
        <h2 id="coach-title">AI Coach · {season} Week {week}</h2>
        <div className="week-coach__suggestions">
          {shortcuts.map((shortcut) => (
            <button className="dashboard__btn" type="button" key={shortcut.rank}
              disabled={pending} onClick={() => ask(shortcut)}>{shortcut.label}</button>
          ))}
        </div>
        <div ref={log} className="week-coach__messages" role="log" aria-label="Coach conversation"
          tabIndex={messages.length ? 0 : -1}>
          {messages.map(({ author, text, gameKey }, index) => (
            <p key={index}><strong>{author}</strong>
              {concealed?.has(gameKey) ? 'Forecast ready' : text}
            </p>
          ))}
          {pending && <p>Checking Week {week}…</p>}
        </div>
        {failed && (
          <div role="alert">
            {failed.rank
              ? "Weekly rankings are unavailable. You can still forecast individual games below."
              : "AI commentary is unavailable. Try Week favorites or Closest games for model forecasts."}
            <button className="dashboard__btn" type="button" onClick={() => ask(failed, true)}>
              Retry question
            </button>
          </div>
        )}
        {!messages.length && <p className="week-coach__hint">
          Ask about a matchup or this week's favorites. Questions go to Ollama Cloud.
        </p>}
        <form onSubmit={(event) => {
          event.preventDefault();
          if (!pending && question.trim()) {
            void ask({ prompt: question.trim() });
            setQuestion("");
          }
        }}>
          <input ref={field} value={question} maxLength={2000} aria-label="Ask the AI Coach"
            placeholder="Ask about a team or game" onChange={(event) => setQuestion(event.target.value)} />
          <button className="dashboard__btn" type="submit" disabled={!question.trim() || pending}>
            Send
          </button>
        </form>
      </section>
    </div>
  );
}
