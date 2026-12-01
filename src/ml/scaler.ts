import type { ScalerParams } from '../types/model';
import { transformFeatureForScaling } from '../core/featureExtractor';

/**
 * Fits StandardScaler (mean & population std) strictly on the 70% training split,
 * applying log1p() to count and length features beforehand so the model cannot
 * carve brittle step thresholds on exact character counts.
 * Zero-variance guard: if std === 0 for any feature, sets std = 1 to avoid NaN
 * and records the feature name in constantFeatures.
 */
export function fitScaler(trainMatrix: number[][], featureNames: string[]): ScalerParams {
  const numFeatures = featureNames.length;
  const numRows = trainMatrix.length;

  const mean = new Array<number>(numFeatures).fill(0);
  const std = new Array<number>(numFeatures).fill(1);
  const constantFeatures: string[] = [];

  if (numRows === 0) {
    return { mean, std, featureNames: [...featureNames], constantFeatures: [...featureNames] };
  }

  for (let r = 0; r < numRows; r++) {
    const row = trainMatrix[r];
    for (let c = 0; c < numFeatures; c++) {
      mean[c] += transformFeatureForScaling(featureNames[c], row[c]);
    }
  }

  for (let c = 0; c < numFeatures; c++) {
    mean[c] /= numRows;
  }

  const variance = new Array<number>(numFeatures).fill(0);
  for (let r = 0; r < numRows; r++) {
    const row = trainMatrix[r];
    for (let c = 0; c < numFeatures; c++) {
      const val = transformFeatureForScaling(featureNames[c], row[c]);
      const diff = val - mean[c];
      variance[c] += diff * diff;
    }
  }

  for (let c = 0; c < numFeatures; c++) {
    const s = Math.sqrt(variance[c] / numRows);
    if (!Number.isFinite(s) || s === 0 || s < 1e-12) {
      std[c] = 1;
      constantFeatures.push(featureNames[c]);
    } else {
      std[c] = s;
    }
  }

  return {
    mean,
    std,
    featureNames: [...featureNames],
    constantFeatures,
  };
}

/**
 * Applies log1p() (for count/length features) and a fitted StandardScaler to a 2D
 * feature matrix, returning a flat Float32Array suitable for tf.tensor2d([rows, cols]).
 */
export function transformMatrixToFloat32(
  matrix: number[][],
  scaler: ScalerParams
): Float32Array {
  const rows = matrix.length;
  const cols = scaler.mean.length;
  const out = new Float32Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const row = matrix[r];
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      const s = scaler.std[c] === 0 ? 1 : scaler.std[c];
      const val = transformFeatureForScaling(scaler.featureNames[c] ?? '', row[c]);
      out[offset + c] = (val - scaler.mean[c]) / s;
    }
  }

  return out;
}
