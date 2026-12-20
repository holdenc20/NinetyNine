/**
 * The bots. Each is given a `View`, so none of them can peek. They think in small
 * steps, so that the app can keep drawing while the hard bot works; `finish` runs
 * the steps at once and `think` spreads them out.
 */
import { rankOf, suitOf, bidValue } from './cards.ts';
import { BID_CARDS, NUM_TRICKS, playedCards, scoreHand, shownVoids, unseenCards, type View } from './game.ts';
import type { Network } from './learned.ts';
import { Rng } from './rng.ts';
import * as strategy from './strategy.ts';

export const LEVELS = ['easy', 'medium', 'hard', 'learned'] as const;
export type Level = (typeof LEVELS)[number];

export type Steps<T> = Generator<undefined, T, undefined>;

export interface Bot {
  chooseBid(view: View): Steps<number[]>;
  chooseCard(view: View): Steps<number>;
}

export function finish<T>(steps: Steps<T>): T {
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

/** Works for a few milliseconds at a time, letting the screen draw in between. */
export async function think<T>(steps: Steps<T>, slice = 8): Promise<T> {
  for (;;) {
    const until = Date.now() + slice;
    do {
      const step = steps.next();
      if (step.done) return step.value;
    } while (Date.now() < until);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/** Fills in one player's set of cards, after clearing it. */
function setCards(sets: Int32Array, seat: number, cards: readonly number[]): void {
  sets.fill(0, seat * 4, seat * 4 + 4);
  strategy.addCards(sets, seat * 4, cards);
}

function ruleOfThumb(view: View): number {
  const hands = new Int32Array(4);
  const unseen = new Int32Array(4);
  strategy.addCards(hands, 0, view.hand);
  strategy.addCards(unseen, 0, unseenCards(view));
  const need = bidValue(view.discards) - view.won[view.seat];
  return strategy.chooseCard(hands, unseen, 0, view.trick, view.trick.length, view.trump, need);
}

/** Bids sensibly but loosely, and often plays without thinking. */
export class EasyBot implements Bot {
  private readonly rng: Rng;
  private readonly carelessness = 0.35;

  constructor(seed?: number) {
    this.rng = new Rng(seed);
  }

  *chooseBid(view: View): Steps<number[]> {
    return this.rng.choice(strategy.rankBids(view.hand, view.trump).slice(0, 60));
  }

  *chooseCard(view: View): Steps<number> {
    if (this.rng.random() < this.carelessness) return this.rng.choice(view.legal);
    return ruleOfThumb(view);
  }
}

/** Counts cards and plays to its bid by rules of thumb. */
export class MediumBot implements Bot {
  *chooseBid(view: View): Steps<number[]> {
    return strategy.chooseBid(view.hand, view.trump);
  }

  *chooseCard(view: View): Steps<number> {
    return ruleOfThumb(view);
  }
}

export class LearnedBot implements Bot {
  private readonly network: Network;

  constructor(network: Network) {
    this.network = network;
  }

  *chooseBid(view: View): Steps<number[]> {
    return this.network.bid(view);
  }

  *chooseCard(view: View): Steps<number> {
    return this.network.best(view, view.legal);
  }
}

/** Keep this many of the best bids so far, then try each on this many more deals. */
export const BID_ROUNDS: readonly (readonly [number, number])[] = [[286, 6], [100, 10], [40, 24], [15, 60], [6, 150]];

/**
 * Deals out the unseen cards many ways and plays each option to the end. The
 * imagined deals respect every suit a player has shown out of, and lean towards
 * deals in which the other players' bids make sense.
 */
export class HardBot implements Bot {
  private readonly rng: Rng;
  private readonly bidRounds: readonly (readonly [number, number])[];
  private readonly playDeals: number;

  constructor(seed?: number, bidRounds = BID_ROUNDS, playDeals = 300) {
    this.rng = new Rng(seed);
    this.bidRounds = bidRounds;
    this.playDeals = playDeals;
  }

  *chooseBid(view: View): Steps<number[]> {
    const { seat, trump } = view;
    const unseen = unseenCards(view);
    let options = distinctBids(view).map((cards) => {
      const kept = new Int32Array(4);
      const aside = new Int32Array(4);
      strategy.addCards(kept, 0, view.hand.filter((card) => !cards.includes(card)));
      strategy.addCards(aside, 0, cards);
      return { cards, kept, aside, bid: bidValue(cards), total: 0 };
    });
    const hands = new Int32Array(12);
    const asides = new Int32Array(12);
    const bids = [0, 0, 0];
    for (const [keep, deals] of this.bidRounds) {
      options = options.slice().sort((a, b) => b.total - a.total).slice(0, keep);
      for (let n = 0; n < deals; n++) {
        const deal = this.rng.sample(unseen, 26);
        for (const i of [0, 1]) {
          const other = (seat + 1 + i) % 3;
          const cards = deal.slice(13 * i, 13 * i + 13).sort((a, b) => a - b);
          const aside = strategy.chooseBid(cards, trump);
          setCards(hands, other, cards.filter((card) => !aside.includes(card)));
          setCards(asides, other, aside);
          bids[other] = bidValue(aside);
        }
        for (const option of options) {
          hands.set(option.kept, seat * 4);
          asides.set(option.aside, seat * 4);
          bids[seat] = option.bid;
          option.total += outcome(view, hands, asides, bids, [], [0, 0, 0], NOTHING);
        }
        yield;
      }
    }
    return options.reduce((best, option) => (option.total > best.total ? option : best)).cards;
  }

  *chooseCard(view: View): Steps<number> {
    const options = distinctCards(view);
    if (options.length === 1) return options[0];
    const { seat } = view;
    const played = new Int32Array(4);
    strategy.addCards(played, 0, playedCards(view));
    const totals = options.map(() => 0);
    for (let n = 0; n < this.playDeals; n++) {
      const { hands, asides, bids } = this.imagine(view);
      options.forEach((card, i) => {
        const at = seat * 4 + suitOf(card);
        const bit = 1 << rankOf(card);
        hands[at] &= ~bit;
        played[suitOf(card)] |= bit;
        totals[i] += outcome(view, hands, asides, bids, [...view.trick, card], view.won.slice(), played);
        hands[at] |= bit;
        played[suitOf(card)] &= ~bit;
      });
      yield;
    }
    return options[totals.indexOf(Math.max(...totals))];
  }

  /** One way the unseen cards could lie. */
  private imagine(view: View) {
    const sizes = [0, 0, 0].map(() => NUM_TRICKS - view.tricks.length);
    view.trick.forEach((_, i) => (sizes[(view.leader + i) % 3] -= 1));
    const voids = shownVoids(view);
    // The player we know most about chooses first, so they rarely run short.
    const others = [(view.seat + 1) % 3, (view.seat + 2) % 3].sort((a, b) => voids[b].size - voids[a].size);
    const unseen = unseenCards(view);
    const held: number[][] = [[], [], []];
    let pool: number[] = [];
    for (let attempt = 0; attempt < 20; attempt++) {
      this.rng.shuffle(unseen);
      pool = unseen;
      for (const seat of others) {
        // A void can't contradict the real deal, so some layout always fits;
        // the last attempt gives up only on unlucky draws.
        const mine = pool
          .filter((card) => attempt === 19 || !voids[seat].has(suitOf(card)))
          .slice(0, sizes[seat]);
        held[seat] = mine;
        pool = pool.filter((card) => !mine.includes(card));
      }
      if (others.every((seat) => held[seat].length === sizes[seat])) break;
    }

    const hands = new Int32Array(12);
    const asides = new Int32Array(12);
    const bids = [0, 0, 0];
    strategy.addCards(hands, view.seat * 4, view.hand);
    strategy.addCards(asides, view.seat * 4, view.discards);
    bids[view.seat] = bidValue(view.discards);
    for (const seat of others) {
      const played = [...view.tricks, { leader: view.leader, cards: view.trick }].flatMap(({ leader, cards }) =>
        cards.filter((_, i) => (leader + i) % 3 === seat),
      );
      // Of a few possible bids, the one that suits the ten cards best.
      const worth = strategy.estimateTricks([...held[seat], ...played], view.trump);
      let best: number[] = [];
      let miss = Infinity;
      for (let i = 0; i < 4; i++) {
        const cards = this.rng.sample(pool, BID_CARDS);
        const off = Math.abs(bidValue(cards) - worth);
        if (off < miss) [best, miss] = [cards, off];
      }
      strategy.addCards(hands, seat * 4, held[seat]);
      strategy.addCards(asides, seat * 4, best);
      bids[seat] = bidValue(best);
      pool = pool.filter((card) => !best.includes(card));
    }
    return { hands, asides, bids };
  }
}

const NOTHING = new Int32Array(4);
const scratch = new Int32Array(12);
const unseenBy = new Int32Array(12);

/** This player's score less the others' average, playing on from here. */
function outcome(
  view: View,
  hands: Int32Array,
  asides: Int32Array,
  bids: number[],
  trick: number[],
  won: number[],
  played: Int32Array,
): number {
  scratch.set(hands);
  for (let i = 0; i < 12; i++) unseenBy[i] = 0x1fff & ~(hands[i] | asides[i] | played[i & 3]);
  strategy.playOut(scratch, unseenBy, bids, won, view.trump, view.leader, trick);
  const scores = scoreHand(bids, won);
  return 1.5 * scores[view.seat] - 0.5 * (scores[0] + scores[1] + scores[2]);
}

/** Every possible bid, likeliest first. Neighbours in a suit do the same job, so only one is kept. */
function distinctBids(view: View): number[][] {
  const group = new Map<number, number>();
  view.hand.forEach((card, i) => {
    const before = view.hand[i - 1];
    const joined = i > 0 && before + 1 === card && suitOf(before) === suitOf(card);
    group.set(card, joined ? group.get(before)! : card);
  });
  const bids = new Map<string, number[]>();
  for (const cards of strategy.rankBids(view.hand, view.trump)) {
    const key = cards.map((card) => group.get(card)).join();
    if (!bids.has(key)) bids.set(key, cards);
  }
  return [...bids.values()];
}

/** Legal cards, less those with nothing left between them and one already listed. */
function distinctCards(view: View): number[] {
  const between = new Set([...unseenCards(view), ...view.trick]);
  const options: number[] = [];
  for (const card of view.legal) {
    const last = options[options.length - 1];
    if (last !== undefined && suitOf(last) === suitOf(card)) {
      let gap = false;
      for (let c = last + 1; c < card; c++) gap ||= between.has(c);
      if (!gap) continue;
    }
    options.push(card);
  }
  return options;
}

export function makeBot(level: Level, network: Network | null, seed?: number): Bot {
  if (level === 'easy') return new EasyBot(seed);
  if (level === 'medium') return new MediumBot();
  if (level === 'learned' && network) return new LearnedBot(network);
  return new HardBot(seed);
}
