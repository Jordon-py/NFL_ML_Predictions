import { useEffect, useRef, useState } from "react";
import { premiumChat } from "../../api/client.js";
import "./WeekCoach.css";

const suggestions = [
  ["Week favorites", "Which teams are favorites on this slate, and why?"],
  ["Closest games", "Which games on this slate have the smallest projected margins?"],
];

export default function WeekCoach({ season, week, userId }) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState("");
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

  async function ask(raw, retry = false) {
    const message = raw.trim();
    if (!message || pending) return;
    setFailed("");
    setPending(true);
    if (!retry) setMessages((items) => [...items, { author: "You", text: message }]);
    try {
      const result = await premiumChat(message, season, week, userId);
      if (typeof result?.reply !== "string" || !result.reply.trim()) {
        throw new Error("Missing coach reply");
      }
      setMessages((items) => [...items, { author: "Coach", text: result.reply.trim() }]);
    } catch {
      setFailed(message);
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
        {open ? "Close coach" : "Ask AI Coach"}
      </button>
      <section id="coach-panel" hidden={!open} aria-labelledby="coach-title">
        <h2 id="coach-title">AI Coach · {season} Week {week}</h2>
        <div className="week-coach__suggestions">
          {suggestions.map(([label, prompt]) => (
            <button className="dashboard__btn" type="button" key={label}
              disabled={pending} onClick={() => ask(prompt)}>{label}</button>
          ))}
        </div>
        <div ref={log} className="week-coach__messages" role="log" aria-label="Coach conversation"
          tabIndex={messages.length ? 0 : -1}>
          {messages.map(({ author, text }, index) => (
            <p key={index}><strong>{author}</strong>{text}</p>
          ))}
          {pending && <p>Checking Week {week}…</p>}
        </div>
        {failed && (
          <div role="alert">
            Coach couldn’t answer. Your forecasts are still available.
            <button className="dashboard__btn" type="button" onClick={() => ask(failed, true)}>
              Retry question
            </button>
          </div>
        )}
        <form onSubmit={(event) => {
          event.preventDefault();
          if (!pending && question.trim()) {
            void ask(question);
            setQuestion("");
          }
        }}>
          <input ref={field} value={question} maxLength={2000} aria-label="Ask the AI Coach"
            placeholder="Ask about a matchup" onChange={(event) => setQuestion(event.target.value)} />
          <button className="dashboard__btn" type="submit" disabled={!question.trim() || pending}>
            Send
          </button>
        </form>
      </section>
    </div>
  );
}
