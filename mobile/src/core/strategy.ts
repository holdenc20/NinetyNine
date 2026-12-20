/**
 * Bidding and card-play rules of thumb, the same as the Python version's
 * `strategy.py`. The medium bot uses them directly and the hard bot runs them
 * thousands of times a move, so inside `playOut` a set of cards is four 13-bit
 * numbers, one per suit, and three players' sets are twelve in a row.
 */
import { rankOf, suitOf } from './cards.ts';

const POPCOUNT = new Uint8Array(1 << 13);
for (let i = 1; i < POPCOUNT.length; i++) POPCOUNT[i] = POPCOUNT[i >> 1] + (i & 1);

// Hundredths of a trick each kept card is worth, by rank from two to ace.
const TRUMP_WORTH = [52, 52, 52, 54, 58, 61, 66, 70, 75, 83, 92, 104, 126];
const PLAIN_WORTH = [-11, -12, -12, -8, -5, -2, 3, 12, 23, 37, 54, 73, 91];

// The chance a card wins a trick, by how many higher cards of its suit are still
// unseen: 0.92^n for trumps and 0.52 * 0.46^n for the rest. Written out as Python
// rounds them, because the last digit can decide between two cards.
const TRUMP_WIN = [
  1.0, 0.92, 0.8464, 0.778688, 0.7163929600000001, 0.6590815232000001, 0.6063550013440001, 0.5578466012364802,
  0.5132188731375618, 0.47216136328655683, 0.4343884542236323, 0.3996373778857418, 0.3676663876548824,
];
const PLAIN_WIN = [
  0.52, 0.23920000000000002, 0.110032, 0.05061472, 0.023282771200000003, 0.010710074752000002, 0.004926634385920001,
  0.002266251817523201, 0.0010424758360606723, 0.0004795388845879093, 0.0002205878869104383, 0.00010147042797880162,
  4.6676396870248746e-5,
];

const worthOf = (card: number, trump: number): number =>
  (suitOf(card) === trump ? TRUMP_WORTH : PLAIN_WORTH)[rankOf(card)];

/** Roughly how many tricks ten kept cards should take. */
export function estimateTricks(kept: readonly number[], trump: number): number {
  return kept.reduce((sum, card) => sum + worthOf(card, trump), 0) / 100;
}

/**
 * Every possible bid, the closest match between its value and the tricks the
 * remaining cards should take first. `hand` must be in order.
 */
export function rankBids(hand: readonly number[], trump: number): number[][] {
  const total = hand.reduce((sum, card) => sum + worthOf(card, trump), 0);
  const ranked: { miss: number; cards: number[] }[] = [];
  for (let i = 0; i < hand.length; i++)
    for (let j = i + 1; j < hand.length; j++)
      for (let k = j + 1; k < hand.length; k++) {
        const cards = [hand[i], hand[j], hand[k]];
        const kept = cards.reduce((sum, card) => sum - worthOf(card, trump), total);
        ranked.push({ miss: Math.abs(100 * cards.reduce((sum, card) => sum + suitOf(card), 0) - kept), cards });
      }
  // Combinations come out in order and sorting keeps ties as they were.
  return ranked.sort((a, b) => a.miss - b.miss).map(({ cards }) => cards);
}

/** The first of `rankBids`, without making the list. */
export function chooseBid(hand: readonly number[], trump: number): number[] {
  const n = hand.length;
  // What setting a card aside does to (bid value - tricks the rest should take).
  const shift = hand.map((card) => 100 * suitOf(card) + worthOf(card, trump));
  const total = hand.reduce((sum, card) => sum + worthOf(card, trump), 0);
  let best = Infinity;
  let a = 0;
  let b = 1;
  let c = 2;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const two = shift[i] + shift[j] - total;
      for (let k = j + 1; k < n; k++) {
        const miss = Math.abs(two + shift[k]);
        if (miss < best) {
          best = miss;
          a = i;
          b = j;
          c = k;
        }
      }
    }
  return [hand[a], hand[b], hand[c]];
}

/** Adds cards to the set starting at `at`. */
export function addCards(sets: Int32Array, at: number, cards: readonly number[]): void {
  for (const card of cards) sets[at + suitOf(card)] |= 1 << rankOf(card);
}

const chances = new Float64Array(52);

/**
 * Play towards taking exactly `need` more tricks. The player's hand is the four
 * suits of `hands` from `at`, and every card they can't account for is in `unseen`
 * from `at`.
 */
export function chooseCard(
  hands: Int32Array,
  unseen: Int32Array,
  at: number,
  trick: ArrayLike<number>,
  trickLength: number,
  trump: number,
  need: number,
): number {
  const led = trickLength ? (trick[0] / 13) | 0 : -1;
  const only = led >= 0 && hands[at + led] ? led : -1;

  let first = -1;
  let count = 0;
  let strength = 0;
  let left = 0;
  for (let suit = 0; suit < 4; suit++) {
    const held = hands[at + suit];
    if (!held) continue;
    const win = suit === trump ? TRUMP_WIN : PLAIN_WIN;
    const out = unseen[at + suit];
    const legal = only < 0 || only === suit;
    for (let rank = 0; rank < 13; rank++) {
      if (!((held >> rank) & 1)) continue;
      const chance = win[POPCOUNT[out >> (rank + 1)]];
      strength += chance;
      left++;
      if (legal) {
        const card = suit * 13 + rank;
        chances[card] = chance;
        if (first < 0) first = card;
        count++;
      }
    }
  }
  if (count === 1) return first;

  // Once the bid is lost, or needs every trick left, each trick is worth having.
  const want = need === 0 ? false : need < 0 || need >= left ? true : need > strength - 1.31;

  const from = only < 0 ? 0 : only;
  const to = only < 0 ? 3 : only;
  let best = -1;
  if (!trickLength) {
    for (let suit = from; suit <= to; suit++)
      for (let rank = 0, held = hands[at + suit]; held; rank++, held >>= 1)
        if (held & 1) {
          const card = suit * 13 + rank;
          if (best < 0 || (want ? chances[card] > chances[best] : chances[card] < chances[best])) best = card;
        }
    return best;
  }

  let top = trick[0];
  if (trickLength === 2) {
    const second = trick[1];
    const suit = (second / 13) | 0;
    if (suit === led ? second > top : suit === trump) top = second;
  }
  const topSuit = (top / 13) | 0;
  let lowWin = -1;
  let highWin = -1;
  let lowLose = -1;
  let highLose = -1;
  for (let suit = from; suit <= to; suit++)
    for (let rank = 0, held = hands[at + suit]; held; rank++, held >>= 1) {
      if (!(held & 1)) continue;
      const card = suit * 13 + rank;
      const chance = chances[card];
      if (suit === topSuit ? card > top : suit === trump) {
        if (lowWin < 0 || chance < chances[lowWin]) lowWin = card;
        if (highWin < 0 || chance > chances[highWin]) highWin = card;
      } else {
        if (lowLose < 0 || chance < chances[lowLose]) lowLose = card;
        if (highLose < 0 || chance > chances[highLose]) highLose = card;
      }
    }
  const last = trickLength === 2;
  if (want) {
    if (lowWin < 0) return lowLose;
    // Last to play: win as cheaply as possible. Otherwise make it stick.
    return last ? lowWin : highWin;
  }
  if (highLose >= 0) return highLose;
  // Forced to beat what's there: hope to be beaten, or spend a high card.
  return last ? highWin : lowWin;
}

const table = [0, 0, 0];

/**
 * Finish a hand with everyone playing `chooseCard`. Changes `hands`, `unseen` and
 * `won`, which ends up as the tricks each player takes.
 */
export function playOut(
  hands: Int32Array,
  unseen: Int32Array,
  bids: ArrayLike<number>,
  won: number[],
  trump: number,
  leader: number,
  trick: readonly number[],
): void {
  let length = trick.length;
  for (let i = 0; i < length; i++) table[i] = trick[i];
  for (;;) {
    if (length === 3) {
      let best = table[0];
      let taker = leader;
      for (let i = 1; i < 3; i++) {
        const card = table[i];
        const suit = (card / 13) | 0;
        if (suit === ((best / 13) | 0) ? card > best : suit === trump) {
          best = card;
          taker = (leader + i) % 3;
        }
      }
      won[taker]++;
      leader = taker;
      length = 0;
    }
    const seat = (leader + length) % 3;
    const at = seat * 4;
    if (!(hands[at] | hands[at + 1] | hands[at + 2] | hands[at + 3])) return;
    const card = chooseCard(hands, unseen, at, table, length, trump, bids[seat] - won[seat]);
    const suit = (card / 13) | 0;
    const gone = ~(1 << (card % 13));
    hands[at + suit] &= gone;
    unseen[suit] &= gone;
    unseen[4 + suit] &= gone;
    unseen[8 + suit] &= gone;
    table[length++] = card;
  }
}
