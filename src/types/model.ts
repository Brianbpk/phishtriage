import type { FeatureConfig } from './features';

export interface ThresholdConfig {
  safeMax: number;      // below safeMax => Safe (default 0.30)
  phishingMin: number;  // above phishingMin => Phishing (default 0.75); in between => Needs Review
}

export interface ScalerParams {
  mean: number[];
  std: number[];
  featureNames: string[];
  constantFeatures: string[];
}

export interface SerializedWeight {
  name: string;
  shape: number[];
  data: number[];
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface TrainingMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusion: ConfusionMatrix;
  sampleCount: number;
  positiveCount: number;
  negativeCount: number;
}

export interface EpochLog {
  epoch: number;
  maxEpochs: number;
  loss: number;
  acc: number;
  valLoss: number;
  valAcc: number;
  elapsedMs: number;
  bestValLoss: number;
  isBest: boolean;
}

export interface HoldoutSample {
  url: string;
  label: 0 | 1; // 1 = phishing, 0 = safe
}

export interface ValidationPrediction {
  yTrue: 0 | 1;
  prob: number;
}

export interface ModelBundle {
  id: string;
  name: string;
  createdAt: string;
  featureVersion: string;
  featureNames: string[];
  includeProtocol: boolean;
  architecture: 'mlp' | 'logistic';
  weights: SerializedWeight[];
  scaler: ScalerParams;
  featureConfig: FeatureConfig;
  thresholds: ThresholdConfig;
  seed: number;
  datasetSummary: {
    totalRows: number;
    trainRows: number;
    valRows: number;
    testRows: number;
    phishingRatio: number;
    usedClassWeights: boolean;
    sourceName: string;
  };
  testMetrics: TrainingMetrics;
  valPredictions?: ValidationPrediction[];
  holdoutSample?: HoldoutSample[];
  isDemo: boolean;
}

export interface FeatureContribution {
  name: string;
  label: string;
  value: number;
  standardizedValue: number;
  impact: number; // logit(p0) - logit(pj): positive pushes toward phishing, negative toward safe
}

export interface AblationResult {
  baseProbability: number;
  baseLogit?: number;
  contributions: FeatureContribution[];
  top3: FeatureContribution[];
}

export interface ThresholdCandidate {
  phishingMin: number;
  safeMax: number;
  phishingPrecision: number;
  phishingRecall: number;
  phishingFalsePositives: number;
  safeNegativePredictiveValue: number;
  safeRecall: number;
  safeFalseNegatives: number;
  needsReviewCount: number;
  needsReviewPercent: number;
  phishingCount: number;
  safeCount: number;
}

export interface AblationStudyEntry {
  modelLabel: string;
  architecture: 'mlp' | 'logistic';
  featureCount: number;
  includeProtocol: boolean;
  metrics: TrainingMetrics;
  trainingTimeMs: number;
}

export interface GeminiBenchmarkResult {
  sampleSize: number;
  scoredByBothCount: number;
  seed: number;
  geminiModel: string;
  timestamp: string;
  localMetrics: TrainingMetrics;
  localAvgMsPerUrl: number;
  geminiMetrics: TrainingMetrics;
  geminiAvgMsPerUrl: number;
  disagreementCount: number;
  failedCount: number;
  rows: Array<{
    url: string;
    trueLabel: 0 | 1;
    localProb: number;
    localPred: 0 | 1;
    geminiPred: 0 | 1 | null;
  }>;
}
