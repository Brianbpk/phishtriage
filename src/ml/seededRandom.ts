/**
 * Deterministic Mulberry32 PRNG for reproducible dataset splits,
 * TF.js weight seeds, and holdout benchmark sampling.
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function next(): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Non-mutating seeded Fisher-Yates shuffle.
 */
export function seededShuffle<T>(items: readonly T[], seed: number): T[] {
  const arr = [...items];
  const rng = mulberry32(seed);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

/**
 * Deterministic 70% Train / 15% Validation / 15% Holdout Test split.
 */
export function splitTrainValTest<T>(
  items: readonly T[],
  seed: number
): { train: T[]; val: T[]; test: T[] } {
  const shuffled = seededShuffle(items, seed);
  const total = shuffled.length;
  const trainEnd = Math.floor(total * 0.7);
  const valEnd = Math.floor(total * 0.85);

  return {
    train: shuffled.slice(0, trainEnd),
    val: shuffled.slice(trainEnd, valEnd),
    test: shuffled.slice(valEnd),
  };
}

/**
 * Draws a deterministic random sample of up to maxCount items.
 */
export function sampleSeeded<T>(items: readonly T[], maxCount: number, seed: number): T[] {
  if (items.length <= maxCount) return seededShuffle(items, seed);
  return seededShuffle(items, seed).slice(0, maxCount);
}
