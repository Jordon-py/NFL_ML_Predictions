export default function IntelligenceLink({ compact = false }) {
  return (
    <a
      href="https://nfl-predict.fm-vegas.chatgpt.site/"
      target="_blank"
      rel="noopener noreferrer"
      aria-label="NFL Predict Intelligence (opens in a new tab)"
    >
      {compact ? 'Intelligence' : 'NFL Predict Intelligence'}{' '}
      <svg aria-hidden="true" width="0.85em" height="0.85em" viewBox="0 0 16 16"
        fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 13 13 3M4 3h9v9" />
      </svg>
    </a>
  );
}
