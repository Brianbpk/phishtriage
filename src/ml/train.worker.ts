import * as tf from '@tensorflow/tfjs';
import type { FeatureConfig } from '../types/features';
import type {
  EpochLog,
  HoldoutSample,
  ModelBundle,
  SerializedWeight,
  ThresholdConfig,
  ValidationPrediction,
} from '../types/model';
import {
  extractFeatures,
  FEATURE_VERSION,
  getFeatureDefinitions,
} from '../core/featureExtractor';
import { splitTrainValTest } from './seededRandom';
import { fitScaler, transformMatrixToFloat32 } from './scaler';
import { computeBinaryMetrics } from './thresholdTuner';
import { buildLogisticRegressionModel } from './logisticBaseline';

export interface RawTrainingRow {
  url: string;
  label: 0 | 1; // already mapped: 1 = phishing, 0 = safe
}

export interface TrainWorkerRequest {
  jobId: string;
  modelName: string;
  sourceName: string;
  rows: RawTrainingRow[];
  featureConfig: FeatureConfig;
  thresholds: ThresholdConfig;
  seed: number;
  maxEpochs: number;
  batchSize: number;
  patience: number;
  includeProtocol: boolean;
  architecture: 'mlp' | 'logistic';
  isDemo: boolean;
}

export type TrainWorkerIncoming =
  | { type: 'start'; payload: TrainWorkerRequest }
  | { type: 'stop' };

export type TrainWorkerOutgoing =
  | { type: 'log'; jobId: string; message: string }
  | { type: 'progress'; jobId: string; epochLog: EpochLog }
  | { type: 'complete'; jobId: string; bundle: ModelBundle; stoppedEarly: boolean; trainingTimeMs: number }
  | { type: 'error'; jobId: string; error: string };

let stopRequested = false;

function post(msg: TrainWorkerOutgoing) {
  (self as unknown as Worker).postMessage(msg);
}

function serializeWeights(model: tf.LayersModel): SerializedWeight[] {
  return model.getWeights().map((tensor, idx) => ({
    name: `w_${idx}`,
    shape: [...tensor.shape],
    data: Array.from(tensor.dataSync()),
  }));
}

function restoreSerializedWeights(model: tf.LayersModel, weights: SerializedWeight[]) {
  const tensors = weights.map((w) => tf.tensor(w.data, w.shape, 'float32'));
  try {
    model.setWeights(tensors);
  } finally {
    for (const t of tensors) t.dispose();
  }
}

function buildMlpModel(inputDim: number, seed: number): tf.Sequential {
  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      inputShape: [inputDim],
      units: 32,
      activation: 'relu',
      kernelInitializer: tf.initializers.glorotUniform({ seed }),
      kernelRegularizer: tf.regularizers.l2({ l2: 0.001 }),
      biasInitializer: 'zeros',
    })
  );
  model.add(tf.layers.dropout({ rate: 0.2, seed: seed + 1 }));
  model.add(
    tf.layers.dense({
      units: 16,
      activation: 'relu',
      kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 2 }),
      kernelRegularizer: tf.regularizers.l2({ l2: 0.001 }),
      biasInitializer: 'zeros',
    })
  );
  model.add(
    tf.layers.dense({
      units: 1,
      activation: 'sigmoid',
      kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 3 }),
      biasInitializer: 'zeros',
    })
  );

  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
}

async function runTrainingJob(req: TrainWorkerRequest) {
  const startTime = performance.now();
  stopRequested = false;

  try {
    // Use CPU backend inside Web Worker for deterministic execution & cross-browser stability
    await tf.setBackend('cpu');
    await tf.ready();

    const defs = getFeatureDefinitions(req.includeProtocol);
    const featureNames = defs.map((d) => d.name);
    const N = featureNames.length;

    post({
      type: 'log',
      jobId: req.jobId,
      message: `Extracting ${N} lexical features${req.includeProtocol ? ' (including isHttps protocol)' : ' (protocol excluded)'} from ${req.rows.length.toLocaleString()} rows...`,
    });

    interface ExtractedRow {
      url: string;
      label: 0 | 1;
      values: number[];
    }

    const extracted: ExtractedRow[] = [];
    let skipped = 0;

    for (const row of req.rows) {
      const fv = extractFeatures(row.url, req.featureConfig, req.includeProtocol);
      if (!fv) {
        skipped++;
        continue;
      }
      extracted.push({
        url: row.url,
        label: row.label,
        values: fv.values,
      });
    }

    if (extracted.length < 30) {
      throw new Error(
        `Only ${extracted.length} valid web URLs found after parsing (${skipped} skipped). At least 30 valid rows are required to train.`
      );
    }

    if (skipped > 0) {
      post({
        type: 'log',
        jobId: req.jobId,
        message: `Skipped ${skipped.toLocaleString()} invalid or non-web rows during feature extraction.`,
      });
    }

    // Deterministic 70 / 15 / 15 split
    const { train, val, test } = splitTrainValTest(extracted, req.seed);
    post({
      type: 'log',
      jobId: req.jobId,
      message: `Seeded split (seed=${req.seed}): Train=${train.length}, Validation=${val.length}, Holdout Test=${test.length}.`,
    });

    // Fit StandardScaler ONLY on the 70% training split
    const trainMatrix = train.map((r) => r.values);
    const scaler = fitScaler(trainMatrix, featureNames);

    if (scaler.constantFeatures.length > 0) {
      post({
        type: 'log',
        jobId: req.jobId,
        message: `Zero-variance guard applied (std=1) to constant features on training split: ${scaler.constantFeatures.join(', ')}.`,
      });
    } else {
      post({
        type: 'log',
        jobId: req.jobId,
        message: `StandardScaler fit on ${train.length} training rows (0 constant features).`,
      });
    }

    // Class balance check & class weights
    const trainPos = train.filter((r) => r.label === 1).length;
    const trainNeg = train.length - trainPos;
    const phishingRatio = train.length > 0 ? trainPos / train.length : 0.5;
    const needsClassWeight = phishingRatio < 0.35 || phishingRatio > 0.65;
    const classWeight =
      needsClassWeight && trainPos > 0 && trainNeg > 0
        ? {
            0: train.length / (2 * trainNeg),
            1: train.length / (2 * trainPos),
          }
        : undefined;

    if (classWeight) {
      post({
        type: 'log',
        jobId: req.jobId,
        message: `Class imbalance detected (${(phishingRatio * 100).toFixed(1)}% phishing). Applying balanced class weights: Safe=${classWeight[0].toFixed(2)}, Phishing=${classWeight[1].toFixed(2)}.`,
      });
    }

    // Build standardized tensors
    const xTrainBuf = transformMatrixToFloat32(trainMatrix, scaler);
    const xValBuf = transformMatrixToFloat32(
      val.map((r) => r.values),
      scaler
    );
    const xTestBuf = transformMatrixToFloat32(
      test.map((r) => r.values),
      scaler
    );

    const xTrain = tf.tensor2d(xTrainBuf, [train.length, N]);
    const yTrain = tf.tensor2d(
      Float32Array.from(train.map((r) => r.label)),
      [train.length, 1]
    );
    const xVal = tf.tensor2d(xValBuf, [val.length, N]);
    const yVal = tf.tensor2d(
      Float32Array.from(val.map((r) => r.label)),
      [val.length, 1]
    );
    const xTest = tf.tensor2d(xTestBuf, [test.length, N]);

    const model =
      req.architecture === 'logistic'
        ? buildLogisticRegressionModel(N, req.seed)
        : buildMlpModel(N, req.seed);

    let bestValLoss = Number.POSITIVE_INFINITY;
    let bestWeights: SerializedWeight[] | null = null;
    let epochsWithoutImprovement = 0;
    let stoppedEarly = false;

    try {
      await model.fit(xTrain, yTrain, {
        epochs: req.maxEpochs,
        batchSize: Math.min(req.batchSize, Math.max(8, Math.floor(train.length / 4))),
        validationData: [xVal, yVal],
        shuffle: true,
        classWeight,
        callbacks: {
          onEpochEnd: async (epochIdx, logs) => {
            const loss = Number(logs?.loss ?? 0);
            const acc = Number(logs?.acc ?? logs?.accuracy ?? 0);
            const valLoss = Number(logs?.val_loss ?? 0);
            const valAcc = Number(logs?.val_acc ?? logs?.val_accuracy ?? 0);

            let isBest = false;
            if (valLoss < bestValLoss - 1e-5) {
              bestValLoss = valLoss;
              bestWeights = serializeWeights(model);
              epochsWithoutImprovement = 0;
              isBest = true;
            } else {
              epochsWithoutImprovement++;
            }

            post({
              type: 'progress',
              jobId: req.jobId,
              epochLog: {
                epoch: epochIdx + 1,
                maxEpochs: req.maxEpochs,
                loss,
                acc,
                valLoss,
                valAcc,
                elapsedMs: performance.now() - startTime,
                bestValLoss,
                isBest,
              },
            });

            if (stopRequested) {
              model.stopTraining = true;
              stoppedEarly = true;
              post({
                type: 'log',
                jobId: req.jobId,
                message: `Training stopped by analyst at epoch ${epochIdx + 1}. Restoring best validation checkpoint (val_loss=${bestValLoss.toFixed(4)}).`,
              });
            } else if (epochsWithoutImprovement >= req.patience) {
              model.stopTraining = true;
              stoppedEarly = true;
              post({
                type: 'log',
                jobId: req.jobId,
                message: `Early stopping triggered after ${req.patience} epochs without validation loss improvement (best val_loss=${bestValLoss.toFixed(4)}).`,
              });
            }

            // Yield to worker event loop so stop messages can be processed promptly
            await new Promise((resolve) => setTimeout(resolve, 0));
          },
        },
      });

      // Restore best validation weights before validation/test evaluation
      const finalWeights = bestWeights ?? serializeWeights(model);
      restoreSerializedWeights(model, finalWeights);

      // Compute validation predictions for threshold auto-tuner
      const valProbs = tf.tidy(() => {
        const pred = model.predict(xVal) as tf.Tensor;
        return Array.from(pred.dataSync());
      });

      const valPredictions: ValidationPrediction[] = val.map((r, idx) => ({
        yTrue: r.label,
        prob: Number((valProbs[idx] ?? 0).toFixed(5)),
      }));

      // Evaluate ONCE on the untouched 15% holdout test set
      const testProbs = tf.tidy(() => {
        const pred = model.predict(xTest) as tf.Tensor;
        return Array.from(pred.dataSync());
      });

      const yTestTrue = test.map((r) => r.label);
      const yTestPred = testProbs.map((p) => (p >= 0.5 ? 1 : 0));
      const testMetrics = computeBinaryMetrics(yTestTrue, yTestPred);

      post({
        type: 'log',
        jobId: req.jobId,
        message: `Holdout Test (${test.length} URLs): Acc ${(testMetrics.accuracy * 100).toFixed(1)}% · Prec ${(testMetrics.precision * 100).toFixed(1)}% · Rec ${(testMetrics.recall * 100).toFixed(1)}% · F1 ${(testMetrics.f1 * 100).toFixed(1)}%.`,
      });

      // Keep up to 2,000 holdout rows in bundle for Scheme Invariance Check & Gemini benchmark sampling
      const holdoutSample: HoldoutSample[] = test.slice(0, 2000).map((r) => ({
        url: r.url,
        label: r.label,
      }));

      const totalPos = extracted.filter((r) => r.label === 1).length;
      const bundle: ModelBundle = {
        id: `model_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
        name: req.modelName,
        createdAt: new Date().toISOString(),
        featureVersion: FEATURE_VERSION,
        featureNames,
        includeProtocol: req.includeProtocol,
        architecture: req.architecture,
        weights: finalWeights,
        scaler,
        featureConfig: req.featureConfig,
        thresholds: req.thresholds,
        seed: req.seed,
        datasetSummary: {
          totalRows: extracted.length,
          trainRows: train.length,
          valRows: val.length,
          testRows: test.length,
          phishingRatio: extracted.length > 0 ? totalPos / extracted.length : 0,
          usedClassWeights: Boolean(classWeight),
          sourceName: req.sourceName,
        },
        testMetrics,
        valPredictions,
        holdoutSample,
        isDemo: req.isDemo,
      };

      post({
        type: 'complete',
        jobId: req.jobId,
        bundle,
        stoppedEarly,
        trainingTimeMs: performance.now() - startTime,
      });
    } finally {
      xTrain.dispose();
      yTrain.dispose();
      xVal.dispose();
      yVal.dispose();
      xTest.dispose();
      model.dispose();
    }
  } catch (err) {
    post({
      type: 'error',
      jobId: req.jobId,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

self.onmessage = (event: MessageEvent<TrainWorkerIncoming>) => {
  const msg = event.data;
  if (msg.type === 'stop') {
    stopRequested = true;
  } else if (msg.type === 'start') {
    void runTrainingJob(msg.payload);
  }
};
