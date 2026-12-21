export default function Star({ filled }) {
  return (
    <svg width="19" height="19" viewBox="0 0 24 24" aria-hidden="true" fill={filled ? 'currentColor' : 'none'}
      stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round">
      <path d="m12 2 3.05 6.28L22 9.3l-5 4.9 1.18 6.9L12 17.84 5.82 21.1 7 14.2 2 9.3l6.95-1.02Z" />
    </svg>
  );
}
