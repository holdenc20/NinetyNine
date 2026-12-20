import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { Seat } from '../table.ts';
import { goalWords, listNames, resultWords, scoreWords, winnerWords } from '../wording.ts';

const you: Seat = { kind: 'human', name: 'You' };
const bot: Seat = { kind: 'bot', name: 'Olive', level: 'easy' };
const result = { trump: 0, bids: [3, 2, 0], won: [3, 4, 3], scores: [33, 4, 3], totals: [33, 4, 3] };

test('the goal follows the bid through a hand', () => {
  assert.equal(goalWords(4, 1, 3), 'Win 3 more of the last 7');
  assert.equal(goalWords(4, 1, 7), 'Win every trick from here');
  assert.equal(goalWords(4, 1, 8), 'You can’t reach 4 now');
  assert.equal(goalWords(0, 0, 0), 'Lose every trick');
  assert.equal(goalWords(3, 3, 5), 'You have your 3. Lose the rest');
  assert.equal(goalWords(2, 4, 8), 'You’re 2 over your bid of 2');
  assert.equal(goalWords(2, 2, 10), 'You made your 2');
});

test('results speak to one player, or name everyone', () => {
  assert.equal(resultWords([you, bot, bot], 0, result), 'You made your 3');
  assert.equal(resultWords([bot, you, bot], 1, result), 'You were 2 over');
  const named = ['Ana', 'Ben', 'Cy'].map((name): Seat => ({ kind: 'human', name }));
  assert.equal(resultWords(named, 1, result), 'Ana made it');
  assert.equal(resultWords(named, 1, { ...result, bids: [0, 0, 0] }), 'Nobody made it');
  assert.equal(scoreWords(result, 0), 'Bid 3, won 3. 3 tricks and a bonus of 30');
  assert.equal(scoreWords({ ...result, won: [1, 4, 5], scores: [1, 4, 5] }, 0), 'Bid 3, won 1. 1 trick, no bonus');
  assert.equal(winnerWords([you, bot, bot], 0, 0), 'You win the match');
  assert.equal(winnerWords([you, bot, bot], 0, 1), 'Olive wins the match');
  assert.equal(listNames(['Ana', 'Ben', 'Cy']), 'Ana, Ben and Cy');
});
