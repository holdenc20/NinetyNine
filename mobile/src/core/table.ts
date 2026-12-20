/**
 * One phone's table: who sits where, whose move it is, and who may look at the
 * screen. It moves the bots, hides each hand while the phone is passed, and can be
 * saved and picked up again. It has no screens in it; they draw its `snapshot`.
 */
import { HardBot, makeBot, think, type Bot, type Level } from './bots.ts';
import { DEFAULT_TARGET, IllegalMove, Match, type HandResult, type MatchState, type Trick, type View } from './game.ts';
import type { Network } from './learned.ts';

export type Seat = { kind: 'human'; name: string } | { kind: 'bot'; name: string; level: Level };

export type SavedTable = { version: 1; seats: Seat[]; viewer: number; match: MatchState };

export type Pace = { card: number; trick: number };
export const PACES = { quick: { card: 220, trick: 600 }, normal: { card: 550, trick: 1200 } } as const;

export type Snapshot = {
  seats: Seat[];
  /** The person holding the phone. Everything else here is only what they may see. */
  viewer: number;
  /** The phone is being passed: nothing secret may be drawn until `uncover`. */
  covered: boolean;
  /** Empty hand and bid while covered. */
  view: View;
  /** The last trick, while it stays on the table to be seen. */
  finished: Trick | null;
  yourTurn: boolean;
  scores: number[];
  target: number;
  handNumber: number;
  results: HandResult[];
  /** Everyone's set-aside cards, once the hand is over. */
  revealed: number[][] | null;
  winner: number | null;
  hint: number[] | null;
};

type Options = {
  seats: Seat[];
  target?: number;
  seed?: number;
  saved?: SavedTable;
  network?: Network | null;
  pace?: Pace;
  /** Called after every move with something that can be given back as `saved`. */
  onSave?: (saved: SavedTable) => void;
};

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

let made = 0;

export class Table {
  /** Tells one match from the next. */
  readonly id = ++made;
  pace: Pace;
  snapshot: Snapshot;
  private readonly seats: Seat[];
  private readonly match: Match;
  private readonly bots: (Bot | null)[];
  private readonly onSave?: (saved: SavedTable) => void;
  private readonly listeners = new Set<() => void>();
  private viewer: number;
  private covered: boolean;
  private finished: Trick | null = null;
  private hint: number[] | null = null;
  private moves = 0;
  private running = false;
  private stopped = true;

  constructor({ seats, target = DEFAULT_TARGET, seed, saved, network = null, pace = PACES.normal, onSave }: Options) {
    this.seats = saved?.seats ?? seats;
    if (this.seats.length !== 3 || !this.seats.some((seat) => seat.kind === 'human'))
      throw new Error('A table has three seats and at least one person');
    this.match = new Match({ target, seed, saved: saved && copyOf(saved.match) });
    this.bots = this.seats.map((seat, i) =>
      seat.kind === 'bot' ? makeBot(seat.level, network, seed === undefined ? undefined : seed + i + 1) : null,
    );
    this.pace = pace;
    this.onSave = onSave;
    this.viewer = saved?.viewer ?? this.seats.findIndex((seat) => seat.kind === 'human');
    this.covered = this.shared;
    this.snapshot = this.look();
  }

  /** More than one person is using this phone. */
  get shared(): boolean {
    return this.seats.filter((seat) => seat.kind === 'human').length > 1;
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): Snapshot => this.snapshot;

  /** Start, or carry on after `stop`. */
  start(): void {
    this.stopped = false;
    void this.run();
  }

  /** Nothing moves until `start`. A bot that is thinking has its move thrown away. */
  stop(): void {
    this.stopped = true;
  }

  uncover(): void {
    this.covered = false;
    this.changed();
  }

  bid(cards: number[]): void {
    this.checkTurn();
    this.match.bid(this.viewer, cards);
    this.moved();
  }

  play(card: number): void {
    this.checkTurn();
    this.finished = this.match.play(this.viewer, card);
    this.moved();
  }

  nextHand(): void {
    this.match.nextHand();
    this.moved();
  }

  /** What the hard bot would do, knowing only what this player knows. */
  async askHint(): Promise<void> {
    this.checkTurn();
    const before = this.moves;
    const view = this.match.view(this.viewer);
    const bot = new HardBot();
    const cards = view.phase === 'bidding' ? await think(bot.chooseBid(view)) : [await think(bot.chooseCard(view))];
    if (this.moves !== before) return; // They moved while it was thinking.
    this.hint = cards;
    this.changed();
  }

  private checkTurn(): void {
    if (this.covered || !this.snapshot.yourTurn) throw new IllegalMove("It isn't your turn.");
  }

  /** Whoever has to act next, or null if the hand is over. People bid before bots. */
  private get actor(): number | null {
    const { phase, turn } = this.match.state;
    if (phase === 'over') return null;
    if (phase === 'playing') return turn;
    const waiting = [0, 1, 2].filter((seat) => !this.match.hasBid(seat));
    return waiting.find((seat) => this.seats[seat].kind === 'human') ?? waiting[0];
  }

  private moved(): void {
    this.moves++;
    this.hint = null;
    this.changed();
    this.onSave?.({ version: 1, seats: this.seats, viewer: this.viewer, match: copyOf(this.match.state) });
    void this.run();
  }

  /** Moves bots, and hands the phone over, until a person has something to do. */
  private async run(): Promise<void> {
    if (this.running) return;
    this.running = true;
    try {
      while (!this.stopped) {
        if (this.finished) {
          await wait(this.pace.trick);
          this.finished = null;
          this.changed();
          continue;
        }
        const seat = this.actor;
        if (seat === null) return;
        const bot = this.bots[seat];
        if (!bot) {
          if (seat !== this.viewer) {
            this.viewer = seat;
            this.covered = true;
          }
          this.changed();
          return;
        }
        const view = this.match.view(seat);
        if (view.phase === 'bidding') {
          const cards = await think(bot.chooseBid(view));
          if (this.stopped) return;
          this.match.bid(seat, cards);
        } else {
          const [card] = await Promise.all([think(bot.chooseCard(view)), wait(this.pace.card)]);
          if (this.stopped) return;
          this.finished = this.match.play(seat, card);
        }
        this.moved();
      }
    } finally {
      this.running = false;
    }
  }

  private changed(): void {
    this.snapshot = this.look();
    for (const listener of this.listeners) listener();
  }

  private look(): Snapshot {
    const { state } = this.match;
    const view = this.match.view(this.viewer);
    const over = state.phase === 'over';
    return {
      seats: this.seats,
      viewer: this.viewer,
      covered: this.covered && !over,
      view: this.covered && !over ? { ...view, hand: [], discards: [], legal: [] } : view,
      finished: this.finished,
      yourTurn: !this.finished && this.actor === this.viewer,
      scores: state.scores.slice(),
      target: state.target,
      handNumber: state.results.length + (over ? 0 : 1),
      results: state.results.slice(),
      revealed: over ? state.discards.map((cards) => cards.slice()) : null,
      winner: this.match.winner,
      hint: this.hint,
    };
  }
}

/** A deep copy of plain data. Hermes has no `structuredClone`. */
function copyOf<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

/** Reads a saved table, or gives null if it isn't one this version can use. */
export function parseSaved(text: string | null, network: Network | null = null): SavedTable | null {
  try {
    const saved = JSON.parse(text ?? 'null') as SavedTable | null;
    if (saved?.version !== 1 || saved.seats.length !== 3) return null;
    // Building it checks that nothing is missing.
    const table = new Table({ seats: saved.seats, saved, network });
    return table.snapshot.winner === null ? saved : null;
  } catch {
    return null;
  }
}

