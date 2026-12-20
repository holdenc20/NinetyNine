/** Whole games at one phone, driven the way the screens drive them. */
import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { Level } from '../bots.ts';
import { suitOf } from '../cards.ts';
import { IllegalMove, NUM_TRICKS } from '../game.ts';
import { Rng } from '../rng.ts';
import { parseSaved, Table, type SavedTable, type Seat } from '../table.ts';

const human = (name: string): Seat => ({ kind: 'human', name });
const bot = (level: Level): Seat => ({ kind: 'bot', name: level, level });
const NOW = { card: 0, trick: 0 };

/** Resolves when the table needs a person, or the hand or the match is over. */
function ready(table: Table): Promise<void> {
  const waiting = () => {
    const s = table.snapshot;
    return (s.covered && !s.finished) || (s.yourTurn && !s.covered) || (s.view.phase === 'over' && !s.finished);
  };
  return new Promise((resolve) => {
    const check = () => {
      if (waiting()) {
        stop();
        resolve();
      }
    };
    const stop = table.subscribe(check);
    setTimeout(check, 0);
  });
}

/** An independent reading of the rules, over what the table shows at the end of a hand. */
function referee(table: Table): void {
  const { view, revealed, results, scores } = table.snapshot;
  const result = results[results.length - 1];
  const seen = [...view.tricks.flatMap((t) => t.cards), ...revealed!.flat()];
  assert.equal(new Set(seen).size, 39);
  const won = [0, 0, 0];
  let leader = view.tricks[0].leader;
  for (const trick of view.tricks) {
    assert.equal(trick.leader, leader);
    const trumps = trick.cards.filter((c) => suitOf(c) === result.trump);
    const led = trick.cards.filter((c) => suitOf(c) === suitOf(trick.cards[0]));
    const best = Math.max(...(trumps.length ? trumps : led));
    leader = (trick.leader + trick.cards.indexOf(best)) % 3;
    assert.equal(trick.winner, leader);
    won[leader]++;
  }
  assert.deepEqual(result.won, won);
  const worth = { 0: 0, 1: 1, 2: 2, 3: 3 } as Record<number, number>;
  const bids = revealed!.map((cards) => cards.reduce((sum, c) => sum + worth[suitOf(c)], 0));
  assert.deepEqual(result.bids, bids);
  const made = bids.filter((b, i) => b === won[i]).length;
  const bonus = { 0: 0, 1: 30, 2: 20, 3: 10 }[made]!;
  assert.deepEqual(result.scores, won.map((w, i) => w + (w === bids[i] ? bonus : 0)));
  assert.deepEqual(result.totals, scores);
}

async function playThrough(table: Table, seed: number, onStep?: (table: Table) => void): Promise<void> {
  const rng = new Rng(seed);
  table.start();
  for (;;) {
    await ready(table);
    const s = table.snapshot;
    onStep?.(table);
    if (s.view.phase === 'over') {
      referee(table);
      if (s.winner !== null) return;
      table.nextHand();
    } else if (s.covered) {
      assert.deepEqual([s.view.hand, s.view.discards, s.view.legal], [[], [], []], 'a covered phone shows no cards');
      table.uncover();
    } else if (s.view.phase === 'bidding') table.bid(rng.sample(s.view.hand, 3));
    else table.play(rng.choice(s.view.legal));
  }
}

test('one person against bots, to the end of the match', async () => {
  for (const level of ['easy', 'medium'] as const) {
    const table = new Table({ seats: [human('You'), bot(level), bot(level)], seed: 5, pace: NOW });
    await playThrough(table, 1, () => assert.equal(table.snapshot.covered, false));
    assert.ok(Math.max(...table.snapshot.scores) >= 100);
  }
});

test('passing the phone always covers it before the next person sees their cards', async () => {
  for (const seats of [
    [human('Ana'), human('Ben'), human('Cy')],
    [human('Ana'), bot('medium'), human('Cy')],
  ]) {
    const table = new Table({ seats, seed: 9, target: 40, pace: NOW });
    let last = -1;
    let passes = 0;
    await playThrough(table, 2, () => {
      const { viewer, covered } = table.snapshot;
      if (viewer !== last && table.snapshot.view.phase !== 'over') {
        assert.ok(covered, 'the phone changed hands uncovered');
        passes++;
      }
      last = viewer;
    });
    assert.ok(passes > NUM_TRICKS);
  }
});

test('a game can be closed after any move and picked up again', async () => {
  const seats = [human('You'), bot('medium'), bot('easy')];
  let saved: SavedTable | undefined;
  const onSave = (s: SavedTable) => (saved = JSON.parse(JSON.stringify(s)));
  let table = new Table({ seats, seed: 3, target: 30, pace: NOW, onSave });
  const rng = new Rng(8);
  table.start();
  for (let step = 0; ; step++) {
    await ready(table);
    const s = table.snapshot;
    if (s.view.phase === 'over') {
      referee(table);
      if (s.winner !== null) break;
      table.nextHand();
    } else if (s.view.phase === 'bidding') table.bid(rng.sample(s.view.hand, 3));
    else table.play(rng.choice(s.view.legal));
    table.stop();
    const before = saved!;
    table = new Table({ seats, saved: parseSaved(JSON.stringify(before))!, pace: NOW, onSave });
    assert.deepEqual(table.snapshot.scores, before.match.scores);
    table.start();
  }
  assert.equal(parseSaved(JSON.stringify(saved)), null, 'a finished match is not offered again');
});

test('damaged saves are ignored', () => {
  for (const text of [null, '', '{', '{}', '{"version":2}', '{"version":1,"seats":[]}', '{"version":1,"seats":[1,2,3]}'])
    assert.equal(parseSaved(text), null);
});

test('moves out of turn and illegal moves are refused and change nothing', async () => {
  const table = new Table({ seats: [human('You'), bot('medium'), bot('medium')], seed: 4, pace: NOW });
  table.start();
  await ready(table);
  const { hand } = table.snapshot.view;
  assert.throws(() => table.play(hand[0]), IllegalMove);
  assert.throws(() => table.bid([hand[0], hand[0], hand[1]]), IllegalMove);
  assert.throws(() => table.bid(hand.slice(0, 2)), IllegalMove);
  assert.deepEqual(table.snapshot.view.hand, hand);
  table.bid(hand.slice(0, 3));
  assert.throws(() => table.bid(hand.slice(3, 6)), IllegalMove);
});

test('a hint is a legal move, and is dropped if you move first', async () => {
  const table = new Table({ seats: [human('You'), bot('medium'), bot('medium')], seed: 6, pace: NOW });
  table.start();
  await ready(table);
  await table.askHint();
  const { hint, view } = table.snapshot;
  assert.equal(hint!.length, 3);
  assert.ok(hint!.every((card) => view.hand.includes(card)));
  const late = table.askHint();
  table.bid(hint!);
  await late;
  assert.equal(table.snapshot.hint, null);
  await ready(table);
  await table.askHint();
  assert.ok(table.snapshot.view.legal.includes(table.snapshot.hint![0]));
});
