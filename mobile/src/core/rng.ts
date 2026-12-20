/**
 * Python's random number generator (Mersenne Twister) and the few of its
 * methods the game uses. With the same seed it makes the same choices as the
 * Python version, which is how whole recorded matches can be checked card by card.
 */
export class Rng {
  private state = new Uint32Array(624);
  private at = 624;

  constructor(seed: number = Math.floor(Math.random() * 2 ** 32)) {
    const key: number[] = [];
    for (let rest = Math.abs(Math.trunc(seed)); rest > 0; rest = Math.floor(rest / 2 ** 32)) key.push(rest >>> 0);
    if (!key.length) key.push(0);
    const s = this.state;
    s[0] = 19650218;
    for (let i = 1; i < 624; i++) s[i] = Math.imul(1812433253, s[i - 1] ^ (s[i - 1] >>> 30)) + i;
    let i = 1;
    let j = 0;
    for (let k = Math.max(624, key.length); k; k--) {
      s[i] = (s[i] ^ Math.imul(s[i - 1] ^ (s[i - 1] >>> 30), 1664525)) + key[j] + j;
      if (++i >= 624) {
        s[0] = s[623];
        i = 1;
      }
      if (++j >= key.length) j = 0;
    }
    for (let k = 623; k; k--) {
      s[i] = (s[i] ^ Math.imul(s[i - 1] ^ (s[i - 1] >>> 30), 1566083941)) - i;
      if (++i >= 624) {
        s[0] = s[623];
        i = 1;
      }
    }
    s[0] = 0x80000000;
  }

  private next32(): number {
    const s = this.state;
    if (this.at >= 624) {
      for (let k = 0; k < 624; k++) {
        const y = (s[k] & 0x80000000) | (s[(k + 1) % 624] & 0x7fffffff);
        s[k] = s[(k + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.at = 0;
    }
    let y = s[this.at++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    return (y ^ (y >>> 18)) >>> 0;
  }

  /** From 0 up to, but not including, 1. */
  random(): number {
    const a = this.next32() >>> 5;
    const b = this.next32() >>> 6;
    return (a * 67108864 + b) / 9007199254740992;
  }

  /** A whole number from 0 up to, but not including, `n`. */
  below(n: number): number {
    const shift = Math.clz32(n);
    let r = this.next32() >>> shift;
    while (r >= n) r = this.next32() >>> shift;
    return r;
  }

  choice<T>(items: readonly T[]): T {
    return items[this.below(items.length)];
  }

  shuffle(items: unknown[]): void {
    for (let i = items.length - 1; i > 0; i--) {
      const j = this.below(i + 1);
      [items[i], items[j]] = [items[j], items[i]];
    }
  }

  /** `k` different items, in random order. */
  sample<T>(items: readonly T[], k: number): T[] {
    const n = items.length;
    let setSize = 21;
    if (k > 5) setSize += 4 ** Math.ceil(Math.log(k * 3) / Math.log(4));
    const out: T[] = [];
    if (n <= setSize) {
      const pool = items.slice();
      for (let i = 0; i < k; i++) {
        const j = this.below(n - i);
        out.push(pool[j]);
        pool[j] = pool[n - i - 1];
      }
    } else {
      const taken = new Set<number>();
      for (let i = 0; i < k; i++) {
        let j = this.below(n);
        while (taken.has(j)) j = this.below(n);
        taken.add(j);
        out.push(items[j]);
      }
    }
    return out;
  }
}
