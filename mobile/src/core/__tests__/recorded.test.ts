/**
 * Matches recorded from the Python game by `scripts/record-games.py`. Given the
 * same seeds, this engine must deal, bid, play and score every one the same way.
 * Set RECORDED to another file to check a longer recording.
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { finish, makeBot, type Level } from '../bots.ts';
import { Match } from '../game.ts';
import { Network } from '../learned.ts';

type Recorded = { seed: number; levels: Level[]; target: number; hands: string[]; scores: number[] };

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';
const here = (name: string) => new URL(name, import.meta.url);
const bytes = (url: URL) => {
  const data = readFileSync(url);
  return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
};
const recorded: Recorded[] = JSON.parse(readFileSync(process.env.RECORDED ?? here('recorded-games.json'), 'utf8'));
const network = new Network(bytes(here('../../../assets/learned.bin')));

function replay({ seed, levels, target }: Recorded) {
  const match = new Match({ seed, target });
  const bots = levels.map((level, seat) => makeBot(level, network, 1000 * seed + seat));
  const hands: string[] = [];
  for (;;) {
    bots.forEach((bot, seat) => match.bid(seat, finish(bot.chooseBid(match.view(seat)))));
    const cards = match.state.discards.flat();
    while (match.state.phase === 'playing') {
      const { turn } = match.state;
      const card = finish(bots[turn].chooseCard(match.view(turn)));
      match.play(turn, card);
      cards.push(card);
    }
    hands.push(cards.map((card) => LETTERS[card]).join(''));
    if (match.winner !== null) return { hands, scores: match.state.scores };
    match.nextHand();
  }
}

for (const hard of [false, true]) {
  const games = recorded.filter(({ levels }) => levels.includes('hard') === hard);
  test(`${games.length} recorded matches ${hard ? 'with' : 'without'} the hard bot come out the same`, () => {
    assert.ok(games.length);
    for (const game of games)
      assert.deepEqual(replay(game), { hands: game.hands, scores: game.scores }, `seed ${game.seed}, ${game.levels}`);
  });
}

test('the network is the one the Python game uses', () => {
  const python = here('../../../../ninetynine/bots/learned.bin');
  assert.ok(Buffer.from(bytes(python)).equals(Buffer.from(bytes(here('../../../assets/learned.bin')))));
});
