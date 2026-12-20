/**
 * The rules: a match of deals, played to a target. Every way of playing goes
 * through here, so nothing else decides what is legal. `game.py` in the Python
 * version is the reference; `__tests__/recorded.test.ts` checks that they agree.
 */
import { bidValue, cardWords, NUM_CARDS, suitOf } from './cards.ts';
import { Rng } from './rng.ts';

export const NUM_PLAYERS = 3;
export const HAND_SIZE = 13;
export const BID_CARDS = 3;
export const NUM_TRICKS = HAND_SIZE - BID_CARDS;
export const DEFAULT_TARGET = 100;
/** The bonus for making a bid, by how many players made theirs. */
export const BONUS = [0, 30, 20, 10] as const;

/** A move the rules don't allow. Nothing has changed when this is thrown. */
export class IllegalMove extends Error {}

export type Phase = 'bidding' | 'playing' | 'over';

/** A finished trick. `cards` is in the order played, from `leader`. */
export type Trick = { leader: number; cards: number[]; winner: number };

export type HandResult = { trump: number; bids: number[]; won: number[]; scores: number[]; totals: number[] };

/** Everything about a match, as plain data, so it can be saved as it is. */
export type MatchState = {
  target: number;
  scores: number[];
  results: HandResult[];
  firstLeader: number;
  trump: number;
  phase: Phase;
  hands: number[][];
  discards: number[][];
  leader: number;
  turn: number;
  trick: number[];
  tricks: Trick[];
  won: number[];
};

/** What one player may know. Bots and screens get this, so none of them can peek. */
export type View = {
  seat: number;
  hand: number[];
  discards: number[];
  trump: number;
  phase: Phase;
  turn: number;
  leader: number;
  trick: number[];
  tricks: Trick[];
  won: number[];
  legal: number[];
};

/** The position in `cards`, in the order played, that wins the trick. */
export function trickWinner(cards: readonly number[], trump: number): number {
  let best = 0;
  for (let i = 1; i < cards.length; i++) {
    if (suitOf(cards[i]) === suitOf(cards[best])) {
      if (cards[i] > cards[best]) best = i;
    } else if (suitOf(cards[i]) === trump) best = i;
  }
  return best;
}

/** The cards that may be played: follow suit if you can. */
export function legalCards(hand: readonly number[], trick: readonly number[]): number[] {
  const following = trick.length ? hand.filter((card) => suitOf(card) === suitOf(trick[0])) : [];
  return following.length ? following : hand.slice();
}

/** One point a trick, plus the bonus for everyone who made their bid. */
export function scoreHand(bids: readonly number[], won: readonly number[]): number[] {
  const bonus = BONUS[bids.filter((bid, i) => bid === won[i]).length];
  return won.map((tricks, i) => tricks + (bids[i] === tricks ? bonus : 0));
}

const sorted = (cards: number[]): number[] => cards.sort((a, b) => a - b);

export class Match {
  readonly state: MatchState;
  private readonly rng: Rng;

  constructor(options: { target?: number; seed?: number; saved?: MatchState } = {}) {
    this.rng = new Rng(options.seed);
    if (options.saved) {
      this.state = options.saved;
      return;
    }
    const target = options.target ?? DEFAULT_TARGET;
    if (!(target >= 1)) throw new Error('the target must be at least 1');
    const firstLeader = this.rng.below(NUM_PLAYERS);
    this.state = { target, scores: [0, 0, 0], results: [], firstLeader, ...this.deal(firstLeader) };
  }

  private deal(leader: number) {
    const deck = this.rng.sample(Array.from({ length: NUM_CARDS }, (_, i) => i), HAND_SIZE * NUM_PLAYERS);
    return {
      hands: [0, 1, 2].map((i) => sorted(deck.slice(i * HAND_SIZE, (i + 1) * HAND_SIZE))),
      trump: this.rng.below(4),
      phase: 'bidding' as Phase,
      discards: [[], [], []] as number[][],
      leader,
      turn: leader,
      trick: [] as number[],
      tricks: [] as Trick[],
      won: [0, 0, 0],
    };
  }

  hasBid(seat: number): boolean {
    return this.state.discards[seat].length > 0;
  }

  get bids(): number[] {
    return this.state.discards.map(bidValue);
  }

  /** Set three cards aside. Bids are secret, so they come in any order. */
  bid(seat: number, cards: readonly number[]): void {
    const s = this.state;
    if (s.phase !== 'bidding') throw new IllegalMove('The bidding is over.');
    if (this.hasBid(seat)) throw new IllegalMove('You have already bid.');
    if (new Set(cards).size !== BID_CARDS || cards.length !== BID_CARDS)
      throw new IllegalMove(`Bid with exactly ${BID_CARDS} different cards.`);
    for (const card of cards) this.checkHeld(seat, card);
    s.hands[seat] = s.hands[seat].filter((card) => !cards.includes(card));
    s.discards[seat] = sorted([...cards]);
    if (s.discards.every((d) => d.length)) s.phase = 'playing';
  }

  /** The cards this player may act with now. Empty if it isn't their turn. */
  legal(seat: number): number[] {
    const s = this.state;
    if (s.phase === 'bidding') return this.hasBid(seat) ? [] : s.hands[seat].slice();
    if (s.phase === 'over' || seat !== s.turn) return [];
    return legalCards(s.hands[seat], s.trick);
  }

  /** Play a card. Returns the trick if this card finished it. */
  play(seat: number, card: number): Trick | null {
    const s = this.state;
    if (s.phase === 'bidding') throw new IllegalMove('Everyone must bid before play starts.');
    if (s.phase === 'over') throw new IllegalMove('This hand is over.');
    if (seat !== s.turn) throw new IllegalMove("It isn't your turn.");
    this.checkHeld(seat, card);
    if (!legalCards(s.hands[seat], s.trick).includes(card)) throw new IllegalMove('You must follow suit.');

    s.hands[seat] = s.hands[seat].filter((held) => held !== card);
    s.trick.push(card);
    if (s.trick.length < NUM_PLAYERS) {
      s.turn = (seat + 1) % NUM_PLAYERS;
      return null;
    }
    const winner = (s.leader + trickWinner(s.trick, s.trump)) % NUM_PLAYERS;
    const trick: Trick = { leader: s.leader, cards: s.trick, winner };
    s.tricks.push(trick);
    s.won[winner] += 1;
    s.trick = [];
    s.leader = s.turn = winner;
    if (s.tricks.length === NUM_TRICKS) {
      s.phase = 'over';
      const scores = scoreHand(this.bids, s.won);
      s.scores = s.scores.map((total, i) => total + scores[i]);
      s.results.push({ trump: s.trump, bids: this.bids, won: s.won.slice(), scores, totals: s.scores.slice() });
    }
    return trick;
  }

  /** Whoever leads at the target. A tie for first is settled by another hand. */
  get winner(): number | null {
    const { phase, scores, target } = this.state;
    const best = Math.max(...scores);
    if (phase !== 'over' || best < target || scores.filter((score) => score === best).length > 1) return null;
    return scores.indexOf(best);
  }

  nextHand(): void {
    if (this.state.phase !== 'over') throw new IllegalMove('Finish this hand first.');
    if (this.winner !== null) throw new IllegalMove('The match is over.');
    const firstLeader = (this.state.firstLeader + 1) % NUM_PLAYERS;
    Object.assign(this.state, { firstLeader, ...this.deal(firstLeader) });
  }

  view(seat: number): View {
    const s = this.state;
    return {
      seat,
      hand: s.hands[seat].slice(),
      discards: s.discards[seat].slice(),
      trump: s.trump,
      phase: s.phase,
      turn: s.turn,
      leader: s.leader,
      trick: s.trick.slice(),
      tricks: s.tricks.slice(),
      won: s.won.slice(),
      legal: this.legal(seat),
    };
  }

  private checkHeld(seat: number, card: number): void {
    if (!Number.isInteger(card) || card < 0 || card >= NUM_CARDS) throw new IllegalMove("That isn't a card.");
    if (!this.state.hands[seat].includes(card)) throw new IllegalMove(`You don't hold the ${cardWords(card)}.`);
  }
}

/** Cards this player has seen played, in hand order. */
export function playedCards(view: View): number[] {
  return [...view.tricks.flatMap((trick) => trick.cards), ...view.trick];
}

/** Cards that could be anywhere: other hands, other bids or undealt. Lowest first. */
export function unseenCards(view: View): number[] {
  const seen = new Set([...view.hand, ...view.discards, ...playedCards(view)]);
  return Array.from({ length: NUM_CARDS }, (_, i) => i).filter((card) => !seen.has(card));
}

/** For each player, the suits they have shown they don't hold. */
export function shownVoids(view: View): Set<number>[] {
  const voids = [new Set<number>(), new Set<number>(), new Set<number>()];
  for (const { leader, cards } of [...view.tricks, { leader: view.leader, cards: view.trick }])
    for (let i = 1; i < cards.length; i++)
      if (suitOf(cards[i]) !== suitOf(cards[0])) voids[(leader + i) % NUM_PLAYERS].add(suitOf(cards[0]));
  return voids;
}
