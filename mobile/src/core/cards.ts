/**
 * Cards are the numbers 0 to 51, as in the Python version: `suitOf` is the suit
 * and `rankOf` the rank (0 is the two, 12 the ace). A suit's number is also what
 * a card of that suit is worth in a bid: diamonds 0, spades 1, hearts 2, clubs 3.
 */
export const SUITS = ['diamonds', 'spades', 'hearts', 'clubs'] as const;
export const SUIT_SINGULAR = ['diamond', 'spade', 'heart', 'club'] as const;
export const RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'] as const;
const RANK_WORDS = ['two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'jack', 'queen', 'king', 'ace'];
export const NUM_CARDS = 52;

export const suitOf = (card: number): number => Math.floor(card / 13);
export const rankOf = (card: number): number => card % 13;

/** A card as VoiceOver should say it, such as "ten of hearts". */
export const cardWords = (card: number): string => `${RANK_WORDS[rankOf(card)]} of ${SUITS[suitOf(card)]}`;

/** What a set of set-aside cards bids. */
export const bidValue = (cards: readonly number[]): number => cards.reduce((sum, card) => sum + suitOf(card), 0);
