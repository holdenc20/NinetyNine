/**
 * The bot that learned by playing itself. Same network and same inputs as the
 * Python version's `learned.py`; the weights are its `learned.bin`, unchanged.
 */
import { bidValue, suitOf } from './cards.ts';
import { BID_CARDS, NUM_TRICKS, shownVoids, unseenCards, type View } from './game.ts';

const TRUMP = 5 * 52;
const BIDDING = TRUMP + 4;
const NEED = BIDDING + 1;
const LEFT = NEED + 11;
const WON = LEFT + NUM_TRICKS + 1;
const VOIDS = WON + 2 * (NUM_TRICKS + 1);
const LEADER = VOIDS + 2 * 4;
const NUM_FEATURES = LEADER + 3;

/** What a player knows, as the numbers of the inputs that are on, in order. */
export function encode(view: View): number[] {
  const { seat } = view;
  const on = [...view.hand, ...view.discards.map((c) => 52 + c), ...unseenCards(view).map((c) => 104 + c)];
  if (view.trick.length) on.push(156 + view.trick[0]);
  if (view.trick.length > 1) on.push(208 + view.trick[1]);
  on.push(TRUMP + view.trump);
  if (view.phase === 'bidding') on.push(BIDDING);
  // One value stands for every bid that has been overshot.
  on.push(NEED + 1 + Math.max(bidValue(view.discards) - view.won[seat], -1));
  on.push(LEFT + NUM_TRICKS - view.tricks.length);
  const voids = shownVoids(view);
  for (const i of [1, 2]) {
    const other = (seat + i) % 3;
    on.push(WON + (i - 1) * (NUM_TRICKS + 1) + view.won[other]);
    for (const suit of voids[other]) on.push(VOIDS + (i - 1) * 4 + suit);
  }
  on.push(LEADER + ((view.leader - seat + 3) % 3));
  return on.sort((a, b) => a - b);
}

type Layer = { inputs: number; outputs: number; weights: Float32Array; biases: Float32Array };

export class Network {
  private readonly layers: Layer[] = [];

  constructor(file: ArrayBuffer) {
    const data = new DataView(file);
    const magic = [0x4e, 0x4e, 0x39, 0x39, 0x01]; // "NN99", version 1
    if (file.byteLength < 6 || magic.some((byte, i) => data.getUint8(i) !== byte)) throw new Error('Not a 99 network');
    const count = data.getUint8(5);
    const sizes = Array.from({ length: count }, (_, i) => data.getUint32(6 + 4 * i, true));
    let at = 6 + 4 * count;
    const read = (length: number) => {
      const values = new Float32Array(length);
      for (let i = 0; i < length; i++, at += 4) values[i] = data.getFloat32(at, true);
      return values;
    };
    for (let i = 0; i + 1 < count; i++) {
      const [inputs, outputs] = [sizes[i], sizes[i + 1]];
      this.layers.push({ inputs, outputs, weights: read(inputs * outputs), biases: read(outputs) });
    }
    if (sizes[0] !== NUM_FEATURES || sizes[count - 1] !== 52 || at !== file.byteLength)
      throw new Error("This network doesn't fit this version of the game");
  }

  /** The value of acting with each card, given which inputs are on. */
  private values(on: number[]): Float64Array {
    const [first, ...rest] = this.layers;
    // Every input is 0 or 1, so the first layer is a sum of the columns that are on.
    let x = Float64Array.from(first.biases, (bias, row) => {
      let sum = bias;
      for (const input of on) sum += first.weights[row * first.inputs + input];
      return sum;
    });
    for (const { inputs, weights, biases } of rest) {
      const before = x;
      x = Float64Array.from(biases, (bias, row) => {
        let sum = 0;
        for (let i = 0; i < inputs; i++) if (before[i] > 0) sum += weights[row * inputs + i] * before[i];
        return sum + bias;
      });
    }
    return x;
  }

  best(view: View, allowed: readonly number[]): number {
    const values = this.values(encode(view));
    return allowed.reduce((best, card) => (values[card] > values[best] ? card : best));
  }

  /** Sets cards aside one at a time, each chosen knowing the ones before. */
  bid(view: View): number[] {
    const chosen: number[] = [];
    let now = view;
    while (chosen.length < BID_CARDS) {
      const card = this.best(now, now.hand);
      chosen.push(card);
      now = { ...now, hand: now.hand.filter((held) => held !== card), discards: [...now.discards, card].sort((a, b) => a - b) };
    }
    return chosen.sort((a, b) => suitOf(a) - suitOf(b) || a - b);
  }
}
