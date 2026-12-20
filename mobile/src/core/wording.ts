/** The sentences the game says. Kept out of the screens so they can be tested. */
import { SUITS } from './cards.ts';
import type { Level } from './bots.ts';
import { NUM_TRICKS, type HandResult } from './game.ts';
import type { Seat, Snapshot } from './table.ts';

export const LEVEL_WORDS: Record<Level, { name: string; about: string }> = {
  easy: { name: 'Easy', about: 'Bids loosely and often plays without thinking.' },
  medium: { name: 'Medium', about: 'Counts cards and plays to its bid.' },
  hard: { name: 'Hard', about: 'Imagines hundreds of ways the hidden cards could lie.' },
  learned: { name: 'Learned', about: 'Taught itself by playing millions of hands. The toughest.' },
};

const tricks = (n: number): string => (n === 1 ? '1 trick' : `${n} tricks`);

export function listNames(names: string[]): string {
  return names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

export const trumpWords = (trump: number): string =>
  `${SUITS[trump][0].toUpperCase()}${SUITS[trump].slice(1)} are trumps`;

/** How the person holding the phone stands against their bid. */
export function goalWords(bid: number, won: number, played: number): string {
  const left = NUM_TRICKS - played;
  if (won > bid) return `You’re ${won - bid} over your bid of ${bid}`;
  if (bid === 0 && won === 0 && left) return 'Lose every trick';
  if (won === bid) return left ? `You have your ${bid}. Lose the rest` : `You made your ${bid}`;
  if (bid - won > left) return `You can’t reach ${bid} now`;
  if (bid - won === left) return 'Win every trick from here';
  return `Win ${bid - won} more of the last ${left}`;
}

/** What is happening now, for the line above the hand. */
export function turnWords({ seats, viewer, view, finished, yourTurn }: Snapshot): string {
  const who = (seat: number) => (seat === viewer ? 'You' : seats[seat].name);
  if (finished) return `${who(finished.winner)} won the trick`;
  if (!yourTurn) return view.phase === 'bidding' ? 'Waiting for the other bids' : `${who(view.turn)} to play`;
  if (view.phase === 'bidding') return 'Set three cards aside as your bid';
  if (!view.trick.length) return 'Your lead';
  return view.legal.length < view.hand.length ? 'Your turn. Follow suit' : 'Your turn. Play anything';
}

const isPerson = (seat: Seat) => seat.kind === 'human';

/** The headline when a hand ends. Speaks to "you" only when one person is playing. */
export function resultWords(seats: Seat[], viewer: number, { bids, won }: HandResult): string {
  if (seats.filter(isPerson).length === 1) {
    const off = won[viewer] - bids[viewer];
    if (off === 0) return `You made your ${bids[viewer]}`;
    return `You were ${Math.abs(off)} ${off > 0 ? 'over' : 'short'}`;
  }
  const made = seats.filter((_, i) => bids[i] === won[i]).map((seat) => seat.name);
  return made.length ? `${listNames(made)} made it` : 'Nobody made it';
}

/** Where the points in a hand came from. */
export function scoreWords(result: HandResult, seat: number): string {
  const { bids, won, scores } = result;
  const bonus = scores[seat] - won[seat];
  return `Bid ${bids[seat]}, won ${won[seat]}. ${tricks(won[seat])}${bonus ? ` and a bonus of ${bonus}` : ', no bonus'}`;
}

export const winnerWords = (seats: Seat[], viewer: number, winner: number): string =>
  seats.filter(isPerson).length === 1 && winner === viewer ? 'You win the match' : `${seats[winner].name} wins the match`;
