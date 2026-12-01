import * as tf from '@tensorflow/tfjs';
import type { FeatureDefinition } from '../types/features';
import type {
  AblationResult,
  FeatureContribution,
  ModelBundle,
  ScalerParams,
} from '../types/model';
import { getFeatureDefinitions, transformFeatureForScaling } from './featureExtractor';

/**
 * Reconstructs a compiled TF.js Sequential model from a serialized ModelBundle
 * with input shape strictly derived from bundle.featureNames.length.
 */
export function reconstructModelFromBundle(bundle: ModelBundle): tf.Sequential {
  const inputDim = bundle.featureNames.length;
  const model = tf.sequential();

  if (bundle.architecture === 'logistic') {
    model.add(
      tf.layers.dense({
        inputShape: [inputDim],
        units: 1,
        activation: 'sigmoid',
      })
    );
  } else {
    model.add(
      tf.layers.dense({
        inputShape: [inputDim],
        units: 32,
        activation: 'relu',
      })
    );
    model.add(tf.layers.dropout({ rate: 0.2 }));
    model.add(
      tf.layers.dense({
        units: 16,
        activation: 'relu',
      })
    );
    model.add(
      tf.layers.dense({
        units: 1,
        activation: 'sigmoid',
      })
    );
  }

  const tensors = bundle.weights.map((w) => tf.tensor(w.data, w.shape, 'float32'));
  try {
    model.setWeights(tensors);
  } finally {
    for (const t of tensors) t.dispose();
  }

  return model;
}

/**
 * Applies log1p() to count/length features and standardizes a raw feature vector using the training scaler.
 */
export function standardizeVector(rawValues: number[], scaler: ScalerParams): number[] {
  const n = scaler.mean.length;
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const std = scaler.std[i] === 0 ? 1 : scaler.std[i];
    const val = transformFeatureForScaling(scaler.featureNames[i] ?? '', rawValues[i]);
    out[i] = (val - scaler.mean[i]) / std;
  }
  return out;
}

/**
 * Runs batch inference for a matrix of raw feature vectors (applying log1p + training scaler).
 */
export function predictBatchProbabilities(
  model: tf.LayersModel,
  rawMatrix: number[][],
  scaler: ScalerParams
): number[] {
  if (rawMatrix.length === 0) return [];
  const n = scaler.mean.length;
  const rows = rawMatrix.length;
  const buffer = new Float32Array(rows * n);

  for (let r = 0; r < rows; r++) {
    const row = rawMatrix[r];
    const offset = r * n;
    for (let c = 0; c < n; c++) {
      const std = scaler.std[c] === 0 ? 1 : scaler.std[c];
      const val = transformFeatureForScaling(scaler.featureNames[c] ?? '', row[c]);
      buffer[offset + c] = (val - scaler.mean[c]) / std;
    }
  }

  return tf.tidy(() => {
    const input = tf.tensor2d(buffer, [rows, n]);
    const preds = model.predict(input) as tf.Tensor;
    return Array.from(preds.dataSync());
  });
}

const LOGIT_EPS = 1e-6;

/**
 * Converts a probability p to log-odds (logit), clamping p to [1e-6, 1 - 1e-6]
 * so impacts remain finite and informative even near 0% or 100% confidence.
 */
export function probToLogit(p: number): number {
  const clamped = Math.min(1 - LOGIT_EPS, Math.max(LOGIT_EPS, p));
  return Math.log(clamped / (1 - clamped));
}

/**
 * Single-pass batched baseline ablation in log-odds space.
 * Let N = featureDefs.length (derived from FEATURE_DEFINITIONS, never hardcoded).
 * Builds one tensor of shape [N + 1, N]:
 *   - row 0: standardized vector z unchanged -> p0
 *   - row j (j = 1..N): z with feature (j - 1) replaced by 0.0 (training mean) -> pj
 * impact(j - 1) = logit(p0) - logit(pj) (positive pushed toward phishing; negative pushed toward safe).
 */
export function runBatchedAblation(
  model: tf.LayersModel,
  rawValues: number[],
  scaler: ScalerParams,
  includeProtocol = false,
  customDefs?: FeatureDefinition[]
): AblationResult {
  const featureDefs = customDefs ?? getFeatureDefinitions(includeProtocol);
  const N = featureDefs.length;
  const z = standardizeVector(rawValues, scaler);

  // Single contiguous Float32Array for shape [N + 1, N]
  const batchData = new Float32Array((N + 1) * N);

  // Row 0: unchanged z
  for (let c = 0; c < N; c++) {
    batchData[c] = z[c];
  }

  // Rows 1..N: ablate feature (j - 1) to 0.0 (the training split mean)
  for (let j = 1; j <= N; j++) {
    const rowOffset = j * N;
    for (let c = 0; c < N; c++) {
      batchData[rowOffset + c] = c === j - 1 ? 0.0 : z[c];
    }
  }

  const probs = tf.tidy(() => {
    const batchTensor = tf.tensor2d(batchData, [N + 1, N]);
    const prediction = model.predict(batchTensor) as tf.Tensor;
    return Array.from(prediction.dataSync());
  });

  const baseProbability = probs[0] ?? 0;
  const baseLogit = probToLogit(baseProbability);

  const contributions: FeatureContribution[] = featureDefs.map((def, idx) => {
    const ablatedProb = probs[idx + 1] ?? baseProbability;
    const ablatedLogit = probToLogit(ablatedProb);
    return {
      name: def.name,
      label: def.label,
      value: rawValues[idx] ?? 0,
      standardizedValue: z[idx] ?? 0,
      impact: baseLogit - ablatedLogit,
    };
  });

  const sortedByAbs = [...contributions].sort(
    (a, b) => Math.abs(b.impact) - Math.abs(a.impact)
  );

  return {
    baseProbability,
    baseLogit,
    contributions,
    top3: sortedByAbs.slice(0, 3),
  };
}
