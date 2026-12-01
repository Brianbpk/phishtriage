import type {
  ThresholdCandidate,
  ThresholdConfig,
  TrainingMetrics,
  ValidationPrediction,
} from '../types/model';

const MIN_CUTOFF_GAP = 0.05;

export interface ThresholdTuningReport {
  recommended: ThresholdConfig;
  recommendedCandidate: ThresholdCandidate;
  targetPhishingPrecision: number;
  targetSafeNpv: number;
  maxNeedsReviewPercent: number;
  meetsPhishingTarget: boolean;
  meetsSafeTarget: boolean;
  meetsBothTargets: boolean;
  targetReachable: boolean;
  validationCount: number;
  safeCandidates: ThresholdCandidate[];
  phishingCandidates: ThresholdCandidate[];
}

export function computeBinaryMetrics(
  yTrue: readonly number[],
  yPred: readonly number[]
): TrainingMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  const n = Math.min(yTrue.length, yPred.length);
  for (let i = 0; i < n; i++) {
    const actual = yTrue[i] === 1 ? 1 : 0;
    const pred = yPred[i] === 1 ? 1 : 0;
    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 0 && pred === 0) tn++;
    else fn++;
  }

  const accuracy = n > 0 ? (tp + tn) / n : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    accuracy,
    precision,
    recall,
    f1,
    confusion: { tp, fp, tn, fn },
    sampleCount: n,
    positiveCount: tp + fn,
    negativeCount: tn + fp,
  };
}

export function evaluateThresholds(
  valPredictions: readonly ValidationPrediction[],
  safeMax: number,
  phishingMin: number
): ThresholdCandidate {
  let phishTP = 0;
  let phishFP = 0;
  let safeTN = 0;
  let safeFN = 0;
  let totalPositives = 0;
  let totalNegatives = 0;
  let needsReviewCount = 0;

  for (const item of valPredictions) {
    if (item.yTrue === 1) totalPositives++;
    else totalNegatives++;

    if (item.prob > phishingMin) {
      if (item.yTrue === 1) phishTP++;
      else phishFP++;
    } else if (item.prob < safeMax) {
      if (item.yTrue === 0) safeTN++;
      else safeFN++;
    } else {
      needsReviewCount++;
    }
  }

  const phishingCount = phishTP + phishFP;
  const safeCount = safeTN + safeFN;
  const total = valPredictions.length || 1;

  return {
    phishingMin: Number(phishingMin.toFixed(2)),
    safeMax: Number(safeMax.toFixed(2)),
    phishingPrecision: phishingCount > 0 ? phishTP / phishingCount : 0,
    phishingRecall: totalPositives > 0 ? phishTP / totalPositives : 0,
    phishingFalsePositives: phishFP,
    safeNegativePredictiveValue: safeCount > 0 ? safeTN / safeCount : 0,
    safeRecall: totalNegatives > 0 ? safeTN / totalNegatives : 0,
    safeFalseNegatives: safeFN,
    needsReviewCount,
    needsReviewPercent: (needsReviewCount / total) * 100,
    phishingCount,
    safeCount,
  };
}

/**
 * Builds the Safe cutoff trade-off table (holding phishingMin fixed) and
 * the Phishing cutoff trade-off table (holding safeMax fixed).
 */
export function buildCutoffTradeoffTables(
  valPredictions: readonly ValidationPrediction[],
  anchorSafeMax: number,
  anchorPhishingMin: number,
  extraSafeCutoff?: number,
  extraPhishingCutoff?: number
): {
  safeCandidates: ThresholdCandidate[];
  phishingCandidates: ThresholdCandidate[];
} {
  const safeGrid = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5];
  const safeSet = new Set<number>(
    safeGrid.filter((s) => s <= Number((anchorPhishingMin - MIN_CUTOFF_GAP).toFixed(2)))
  );
  safeSet.add(Number(anchorSafeMax.toFixed(2)));
  if (
    extraSafeCutoff !== undefined &&
    extraSafeCutoff <= Number((anchorPhishingMin - MIN_CUTOFF_GAP).toFixed(2))
  ) {
    safeSet.add(Number(extraSafeCutoff.toFixed(2)));
  }

  const safeCandidates = [...safeSet]
    .sort((a, b) => a - b)
    .map((s) => evaluateThresholds(valPredictions, s, anchorPhishingMin));

  const phishGrid = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98];
  const phishSet = new Set<number>(
    phishGrid.filter((p) => p >= Number((anchorSafeMax + MIN_CUTOFF_GAP).toFixed(2)))
  );
  phishSet.add(Number(anchorPhishingMin.toFixed(2)));
  if (
    extraPhishingCutoff !== undefined &&
    extraPhishingCutoff >= Number((anchorSafeMax + MIN_CUTOFF_GAP).toFixed(2))
  ) {
    phishSet.add(Number(extraPhishingCutoff.toFixed(2)));
  }

  const phishingCandidates = [...phishSet]
    .sort((a, b) => a - b)
    .map((p) => evaluateThresholds(valPredictions, anchorSafeMax, p));

  return { safeCandidates, phishingCandidates };
}

/**
 * Jointly sweeps both Not Flagged (< safeMax) and Phishing (> phishingMin) cutoffs across
 * the validation set to find the pair meeting:
 *   - Phishing precision >= targetPhishingPrecision (~95%)
 *   - Not Flagged NPV >= targetSafeNpv (user-adjustable, default 90%)
 *   - Needs Review queue < maxNeedsReviewPercent (default 20%)
 * with the smallest Needs Review queue.
 */
export function tuneThresholdsFromValidation(
  valPredictions: readonly ValidationPrediction[],
  targetPhishingPrecision = 0.95,
  targetSafeNpv = 0.9,
  maxNeedsReviewPercent = 20
): ThresholdTuningReport {
  if (valPredictions.length === 0) {
    const fallback: ThresholdConfig = { safeMax: 0.3, phishingMin: 0.75 };
    return {
      recommended: fallback,
      recommendedCandidate: evaluateThresholds([], 0.3, 0.75),
      targetPhishingPrecision,
      targetSafeNpv,
      maxNeedsReviewPercent,
      meetsPhishingTarget: false,
      meetsSafeTarget: false,
      meetsBothTargets: false,
      targetReachable: false,
      validationCount: 0,
      safeCandidates: [],
      phishingCandidates: [],
    };
  }

  const total = valPredictions.length;
  let totalPositives = 0;
  let totalNegatives = 0;
  for (const item of valPredictions) {
    if (item.yTrue === 1) totalPositives++;
    else totalNegatives++;
  }

  // Precompute exact 1D stats for every 0.01 safeMax (0.02..0.85) and phishingMin (0.15..0.98)
  const safeSliceStats: Array<{
    sInt: number;
    safeMax: number;
    safeTN: number;
    safeFN: number;
    safeCount: number;
    safeNpv: number;
    safeRecall: number;
  }> = [];

  for (let sInt = 2; sInt <= 85; sInt++) {
    const safeMax = sInt / 100;
    let safeTN = 0;
    let safeFN = 0;
    for (const item of valPredictions) {
      if (item.prob < safeMax) {
        if (item.yTrue === 0) safeTN++;
        else safeFN++;
      }
    }
    const safeCount = safeTN + safeFN;
    safeSliceStats.push({
      sInt,
      safeMax,
      safeTN,
      safeFN,
      safeCount,
      safeNpv: safeCount > 0 ? safeTN / safeCount : 0,
      safeRecall: totalNegatives > 0 ? safeTN / totalNegatives : 0,
    });
  }

  const phishSliceStats: Array<{
    pInt: number;
    phishingMin: number;
    phishTP: number;
    phishFP: number;
    phishCount: number;
    phishingPrecision: number;
    phishingRecall: number;
  }> = [];

  for (let pInt = 15; pInt <= 98; pInt++) {
    const phishingMin = pInt / 100;
    let phishTP = 0;
    let phishFP = 0;
    for (const item of valPredictions) {
      if (item.prob > phishingMin) {
        if (item.yTrue === 1) phishTP++;
        else phishFP++;
      }
    }
    const phishCount = phishTP + phishFP;
    phishSliceStats.push({
      pInt,
      phishingMin,
      phishTP,
      phishFP,
      phishCount,
      phishingPrecision: phishCount > 0 ? phishTP / phishCount : 0,
      phishingRecall: totalPositives > 0 ? phishTP / totalPositives : 0,
    });
  }

  // Joint 2D sweep over all valid (safeMax, phishingMin) pairs with phishingMin - safeMax >= 0.05
  let bestReachablePair: {
    safeMax: number;
    phishingMin: number;
    needsReviewCount: number;
    combinedRecall: number;
  } | null = null;

  let bestFallbackPair: {
    safeMax: number;
    phishingMin: number;
    penalty: number;
    needsReviewCount: number;
  } | null = null;

  for (const s of safeSliceStats) {
    for (const p of phishSliceStats) {
      if (p.pInt < s.sInt + 5) continue; // enforce >= 0.05 separation

      const needsReviewCount = total - s.safeCount - p.phishCount;
      const needsReviewPercent = (needsReviewCount / total) * 100;
      const meetsSafe = s.safeCount > 0 && s.safeNpv >= targetSafeNpv;
      const meetsPhish = p.phishCount > 0 && p.phishingPrecision >= targetPhishingPrecision;
      const withinReviewCap = needsReviewPercent < maxNeedsReviewPercent;

      if (meetsSafe && meetsPhish && withinReviewCap) {
        const combinedRecall = s.safeRecall + p.phishingRecall;
        if (
          !bestReachablePair ||
          needsReviewCount < bestReachablePair.needsReviewCount ||
          (needsReviewCount === bestReachablePair.needsReviewCount &&
            combinedRecall > bestReachablePair.combinedRecall)
        ) {
          bestReachablePair = {
            safeMax: s.safeMax,
            phishingMin: p.phishingMin,
            needsReviewCount,
            combinedRecall,
          };
        }
      } else if (s.safeCount > 0 && p.phishCount > 0) {
        // Fallback objective: balance NPV shortfall, precision shortfall, and Needs Review cap excess
        const safeShortfall = Math.max(0, targetSafeNpv - s.safeNpv);
        const phishShortfall = Math.max(0, targetPhishingPrecision - p.phishingPrecision);
        const reviewExcess = Math.max(0, needsReviewPercent - maxNeedsReviewPercent) / 100;
        const penalty =
          safeShortfall * 3 +
          phishShortfall * 2 +
          reviewExcess * 3 +
          (needsReviewCount / total) * 0.25;
        if (
          !bestFallbackPair ||
          penalty < bestFallbackPair.penalty ||
          (Math.abs(penalty - bestFallbackPair.penalty) < 1e-6 &&
            needsReviewCount < bestFallbackPair.needsReviewCount)
        ) {
          bestFallbackPair = {
            safeMax: s.safeMax,
            phishingMin: p.phishingMin,
            penalty,
            needsReviewCount,
          };
        }
      }
    }
  }

  const targetReachable = bestReachablePair !== null;
  const chosenSafeMax = bestReachablePair?.safeMax ?? bestFallbackPair?.safeMax ?? 0.3;
  const chosenPhishingMin = bestReachablePair?.phishingMin ?? bestFallbackPair?.phishingMin ?? 0.75;

  const recommended: ThresholdConfig = {
    safeMax: Number(chosenSafeMax.toFixed(2)),
    phishingMin: Number(chosenPhishingMin.toFixed(2)),
  };

  const recommendedCandidate = evaluateThresholds(
    valPredictions,
    recommended.safeMax,
    recommended.phishingMin
  );

  const meetsPhishingTarget =
    recommendedCandidate.phishingCount > 0 &&
    recommendedCandidate.phishingPrecision >= targetPhishingPrecision;
  const meetsSafeTarget =
    recommendedCandidate.safeCount > 0 &&
    recommendedCandidate.safeNegativePredictiveValue >= targetSafeNpv;

  const { safeCandidates, phishingCandidates } = buildCutoffTradeoffTables(
    valPredictions,
    recommended.safeMax,
    recommended.phishingMin
  );

  return {
    recommended,
    recommendedCandidate,
    targetPhishingPrecision,
    targetSafeNpv,
    maxNeedsReviewPercent,
    meetsPhishingTarget,
    meetsSafeTarget,
    meetsBothTargets: meetsPhishingTarget && meetsSafeTarget,
    targetReachable,
    validationCount: total,
    safeCandidates,
    phishingCandidates,
  };
}
