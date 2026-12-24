// @vitest-environment jsdom
import React from 'react';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import MatchupHighlights from './MatchupHighlights.jsx';
import { getMatchupHighlights } from '../../api/client.js';
vi.mock('../../api/client.js',()=>({getMatchupHighlights:vi.fn()}));
const game={season:2026,week:15,away_team:'NE',home_team:'KC'};
const video={video_id:'twapPFezhe0',title:'Patriots vs Chiefs Game Highlights',embeddable:true};
afterEach(cleanup);
beforeEach(()=>vi.clearAllMocks());
it('requests metadata only for final cards',()=>{
  getMatchupHighlights.mockResolvedValue({...game,videos:[]});
  const {rerender}=render(<MatchupHighlights matchup={game} final={false}/>);
  expect(screen.queryByText('Official NFL')).toBeNull();
  expect(getMatchupHighlights).not.toHaveBeenCalled();
  rerender(<MatchupHighlights matchup={game} final/>);
  expect(screen.getByText('Official NFL')).toBeTruthy();
  expect(getMatchupHighlights).toHaveBeenCalledTimes(1);
});
it('shows the validated official video and mounts iframe only when requested',async()=>{
  getMatchupHighlights.mockResolvedValue({...game,videos:[video,{...video,video_id:'abcdefghijk'}]});
  const {container}=render(<MatchupHighlights matchup={game} final/>);
  await waitFor(()=>expect(screen.getByRole('button',{name:/Play Patriots/})).toBeTruthy());
  expect(screen.getAllByRole('button',{name:/Play Patriots/})).toHaveLength(1);
  expect(container.querySelector('iframe')).toBeNull();
  fireEvent.click(screen.getByRole('button',{name:/Play Patriots/}));
  expect(container.querySelector('iframe').getAttribute('src')).toBe('https://www.youtube-nocookie.com/embed/twapPFezhe0');
  expect(screen.getByRole('link',{name:/Watch on YouTube/}).href).toContain('watch?v=twapPFezhe0');
});
it('falls back to official channel on provider error or mismatch',async()=>{
  getMatchupHighlights.mockResolvedValue({...game,week:16,videos:[video]});
  const {container}=render(<MatchupHighlights matchup={game} final/>);
  await waitFor(()=>expect(screen.getByText(/No verified recap/)).toBeTruthy());
  expect(screen.getByRole('link',{name:/Find official/}).href).toContain('www.youtube.com/@NFL/search');
  expect(screen.queryByRole('button',{name:/Play/})).toBeNull();
});
it('provides a direct external link when embedding is prohibited',async()=>{
  getMatchupHighlights.mockResolvedValue({...game,videos:[{...video,embeddable:false}]});
  const {container}=render(<MatchupHighlights matchup={game} final/>);
  await waitFor(()=>expect(screen.getByRole('link',{name:/Watch on YouTube/})).toBeTruthy());
  expect(screen.queryByRole('button',{name:/Play/})).toBeNull();
});
