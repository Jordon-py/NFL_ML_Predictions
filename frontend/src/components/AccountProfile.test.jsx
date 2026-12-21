import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { it, expect, vi } from 'vitest';
import AccountProfile from './AccountProfile.jsx';
import { privateRecord } from '../api/accounts.js';

it('edits a profile without treating its email as a writable identity', async () => {
  const updateProfile=vi.fn().mockResolvedValue({});
  render(<AccountProfile authSession={{ verified:true, user:{email:'test@example.com'},
    profile:{display_name:'Chris',favorite_team:'SF'},profileStatus:'ready',updateProfile }} />);
  expect(screen.queryByDisplayValue('test@example.com')).toBeNull();
  fireEvent.change(screen.getByLabelText('Display name'),{target:{value:'Christopher'}});
  fireEvent.change(screen.getByLabelText('Favorite team'),{target:{value:'BUF'}});
  fireEvent.click(screen.getByRole('button',{name:'Save profile'}));
  await waitFor(()=>expect(screen.getByRole('status').textContent).toContain('Profile saved'));
  expect(updateProfile).toHaveBeenCalledWith('Christopher','BUF');
});

it('strips sensitive metadata and marks forecasts after kickoff as replays', () => {
  const row=privateRecord('user-one',{game_id:'WK1',home_team:'BUF',away_team:'KC',home_score:22,away_score:20,
    provider_token:'not-for-storage',explanation_fields:{secret:'not-for-storage'},user_id:'spoofed'},
  {kickoff:'2000-01-01T01:00:00Z'});
  expect(row.user_id).toBe('user-one');
  expect(row.prediction).not.toHaveProperty('provider_token');
  expect(row.prediction).not.toHaveProperty('user_id');
  expect(row.prediction.timing).toBe('replay');
});
