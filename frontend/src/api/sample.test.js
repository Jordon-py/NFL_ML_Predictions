import { expect, it } from 'vitest';
import { sample } from './sample';

it('isolates the two sample profiles without calling a real API', () => {
  const a = { headers: { Authorization:'Bearer a' } };
  const b = { headers: { Authorization:'Bearer b' } };
  expect(sample('/me/history',a).summary).toMatchObject({ total_predictions:2, graded:1, ties:1 });
  expect(sample('/me/history',b).entries).toHaveLength(0);
  const game = sample('/schedule/next-week',{})[0];
  const body = JSON.stringify(sample('/me/forecast',{...b, body: JSON.stringify(game)}));
  sample('/me/save',{...b,body});
  sample('/me/save',{...b,body});
  expect(sample('/me/history',b).summary.pending).toBe(1);
  sample('/history',{...b,method:'DELETE'});
  expect(sample('/me/history',a).entries).toHaveLength(2);
});
