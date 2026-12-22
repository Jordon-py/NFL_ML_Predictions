import { useId } from 'react';
import { TeamLogo } from '../TeamPicker';

// The jersey stripes curve behind the favorite club. The two matchup logos
// below still use their own colors, independent of the viewer's preference.
const ribbon = 'M-8 160 Q156 203 350 76 T771 -8 L771 28 Q610 -28 386 113 T-8 199Z';

export default function TeamLight({ team }) {
  const id = useId();
  return <div className="team-light" aria-hidden="true">
    <svg className="team-light__ribbon" viewBox="0 0 760 180" preserveAspectRatio="none">
      <defs>
        <linearGradient id={id + 'cloth'} x1="0" x2="1" y1="0" y2=".15">
          <stop stopColor="var(--fan-base)" />
          <stop offset=".26" stopColor="var(--cast)" />
          <stop offset=".47" stopColor="var(--fan-base)" />
          <stop offset=".75" stopColor="var(--fan-trim)" />
          <stop offset="1" stopColor="var(--fan-glow)" />
        </linearGradient>
        <linearGradient id={id + 'edge'} x1="0" x2=".18" y1="0" y2="1">
          <stop stopColor="white" stopOpacity=".95" />
          <stop offset=".22" stopColor="var(--fan-bright)" stopOpacity=".28" />
          <stop offset=".47" stopColor="white" stopOpacity=".85" />
          <stop offset=".66" stopColor="var(--fan-trim)" stopOpacity=".15" />
          <stop offset="1" stopColor="white" stopOpacity=".9" />
        </linearGradient>
        <linearGradient id={id + 'silk'} x1="0" x2=".2" y1="0" y2="1">
          <stop stopColor="white" stopOpacity=".6" />
          <stop offset=".35" stopColor="white" stopOpacity=".04" />
          <stop offset=".53" stopColor="white" stopOpacity=".42" />
          <stop offset=".6" stopColor="white" stopOpacity=".08" />
          <stop offset="1" stopColor="white" stopOpacity=".5" />
        </linearGradient>
      </defs>
      <g fill={'url(#' + id + 'cloth)'}>
        <path d={ribbon} />
        <path opacity=".26" d="M-40 226 Q166 128 359 55 T774 14 Q589 -20 374 84 T-40 226Z" />
        <path opacity=".34" d="M-15 44 Q181 42 350 116 T775 100 Q496 182 353 94 T-15 44Z" />
      </g>
      <path fill={'url(#' + id + 'silk)'} d={ribbon} />
      <g fill="none">
        <path d="M-8 147 Q156 190 350 63 T771 -21" stroke="var(--fan-trim)" strokeWidth="10" />
        <path d="M-8 204 Q162 257 387 123 T771 38" stroke="var(--fan-glow)" strokeWidth="3" />
        <path d="M-8 160 Q156 203 350 76 T771 -8 M-8 199 Q162 252 386 113 T771 28 M-15 44 Q181 42 350 116 T775 100"
          stroke={'url(#' + id + 'edge)'} strokeWidth="2" />
        <path d="M-10 152 Q190 194 368 86 T783 0 M-40 224 Q166 126 359 53 T774 12" stroke="white" opacity=".5" />
        <path className="team-light__trace" pathLength="1" stroke="white" strokeWidth="3"
          strokeDasharray=".22 1.2" strokeDashoffset="-1" d="M-8 160 Q156 203 350 76 T771 -8" />
      </g>
    </svg>
    <div className="team-light__crest"><TeamLogo code={team} key={team} badge /></div>
  </div>;
}
