import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronRight,
  FileUp,
  Loader2,
  PauseCircle,
  Play,
  RotateCcw,
  Sparkles,
  Square,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { FeatureConfig } from '../types/features';
import type {
  AblationStudyEntry,
  GeminiBenchmarkResult,
  ModelBundle,
  ThresholdConfig,
} from '../types/model';
import { extractFeatures, FEATURE_DEFINITIONS } from '../core/featureExtractor';
import { predictBatchProbabilities, reconstructModelFromBundle } from '../core/ablation';
import { defangUrl } from '../core/defang';
import {
  applyLabelMapping,
  fetchStarterDatasetCsv,
  parseTrainingCsv,
  type LabelMapping,
  type ParsedCsvDataset,
} from '../ml/csvDataset';
import { sampleSeeded } from '../ml/seededRandom';
import { computeBinaryMetrics } from '../ml/thresholdTuner';
import { startTrainingInWorker, type ActiveTrainingHandle } from '../ml/workerRunner';
import { fetchBenchmarkBatched, type BenchmarkProgressInfo } from '../services/geminiClient';
import {
  deleteBenchmarkCheckpoint,
  getBenchmarkCheckpoint,
  saveBenchmarkCheckpoint,
  type BenchmarkCheckpoint,
} from '../storage/db';

function formatEta(ms: number | null): string {
  if (ms === null) return 'Estimating time remaining...';
  if (ms < 1000) return 'Est. <1s remaining';
  const totalSec = Math.ceil(ms / 1000);
  if (totalSec < 60) return `Est. ~${totalSec}s remaining`;
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `Est. ~${mins}m ${secs}s remaining`;
}

interface BenchmarkTabProps {
  activeModel: ModelBundle | null;
  featureConfig: FeatureConfig;
  defaultThresholds: ThresholdConfig;
}

export function BenchmarkTab({
  activeModel,
  featureConfig,
  defaultThresholds,
}: BenchmarkTabProps) {
  // --- Section A state: Feature & Model Ablation Study ---
  const [ablationDataset, setAblationDataset] = useState<ParsedCsvDataset | null>(null);
  const [ablationMapping, setAblationMapping] = useState<LabelMapping>('one_is_phishing');
  const [ablationSeed, setAblationSeed] = useState(42);
  const [includeLogistic, setIncludeLogistic] = useState(true);
  const [ablationRunning, setAblationRunning] = useState(false);
  const [ablationStepLabel, setAblationStepLabel] = useState('');
  const [ablationResults, setAblationResults] = useState<AblationStudyEntry[]>([]);
  const [ablationError, setAblationError] = useState<string | null>(null);

  const ablationHandleRef = useRef<ActiveTrainingHandle | null>(null);
  const ablationFileRef = useRef<HTMLInputElement | null>(null);

  // --- Section B state: Local Model vs. Gemini ---
  const [geminiSampleSize, setGeminiSampleSize] = useState(50);
  const [geminiSeed, setGeminiSeed] = useState(101);
  const [geminiRunning, setGeminiRunning] = useState(false);
  const [geminiProgress, setGeminiProgress] = useState<BenchmarkProgressInfo | null>(null);
  const [geminiResult, setGeminiResult] = useState<GeminiBenchmarkResult | null>(null);
  const [geminiError, setGeminiError] = useState<string | null>(null);
  const [savedCheckpoint, setSavedCheckpoint] = useState<BenchmarkCheckpoint | null>(null);
  const [geminiPausedQuota, setGeminiPausedQuota] = useState<{
    scored: number;
    total: number;
    rateLimitError: string | null;
  } | null>(null);

  const geminiAbortRef = useRef<AbortController | null>(null);

  // --- Section C state: Scheme Invariance Check ---
  interface SchemeInvarianceRow {
    bareUrl: string;
    pHttp: number;
    pHttps: number;
    pNone: number;
    maxSpread: number;
  }

  interface SchemeInvarianceResult {
    modelId: string;
    modelName: string;
    includeProtocol: boolean;
    featureVersion: string;
    testedCount: number;
    skippedCount: number;
    avgDiff: number;
    maxDiff: number;
    avgHttpVsHttps: number;
    maxHttpVsHttps: number;
    avgHttpVsNone: number;
    maxHttpVsNone: number;
    topDiffRows: SchemeInvarianceRow[];
  }

  const [invarianceRunning, setInvarianceRunning] = useState(false);
  const [invarianceResult, setInvarianceResult] = useState<SchemeInvarianceResult | null>(null);
  const [invarianceError, setInvarianceError] = useState<string | null>(null);

  const handleLoadAblationCsv = async (file: File) => {
    setAblationError(null);
    try {
      const parsed = await parseTrainingCsv(file, file.name);
      setAblationDataset(parsed);
      setAblationMapping(parsed.recommendedMapping);
    } catch (err) {
      setAblationError(err instanceof Error ? err.message : 'Failed to parse CSV');
    }
  };

  const handleLoadStarterForAblation = async () => {
    setAblationError(null);
    const csvText = await fetchStarterDatasetCsv();
    if (!csvText) {
      setAblationError(
        'Starter file /starter-data/phiusiil-sample-2000.csv not found. Upload a labeled CSV file instead.'
      );
      return;
    }
    try {
      const parsed = await parseTrainingCsv(csvText, 'phiusiil-sample-2000.csv');
      setAblationDataset(parsed);
      setAblationMapping('one_is_phishing');
    } catch (err) {
      setAblationError(err instanceof Error ? err.message : 'Failed to parse starter CSV');
    }
  };

  const handleRunSectionA = async () => {
    if (!ablationDataset || ablationDataset.rows.length < 30) {
      setAblationError('Load a labeled CSV dataset (at least 30 rows) to run the ablation study.');
      return;
    }

    setAblationError(null);
    setAblationResults([]);
    setAblationRunning(true);

    const mapped = applyLabelMapping(ablationDataset.rows, ablationMapping);
    const primaryCount = FEATURE_DEFINITIONS.length;
    const configs: Array<{
      label: string;
      includeProtocol: boolean;
      architecture: 'mlp' | 'logistic';
    }> = [
      { label: `Primary MLP (${primaryCount} features, no protocol)`, includeProtocol: false, architecture: 'mlp' },
      { label: `Protocol-Included MLP (${primaryCount + 1} features, +isHttps)`, includeProtocol: true, architecture: 'mlp' },
    ];

    if (includeLogistic) {
      configs.push({
        label: `Logistic Regression Baseline (${primaryCount} features)`,
        includeProtocol: false,
        architecture: 'logistic',
      });
    }

    const entries: AblationStudyEntry[] = [];

    try {
      for (const cfg of configs) {
        setAblationStepLabel(`Training ${cfg.label} on seed ${ablationSeed}...`);
        const handle = startTrainingInWorker(
          {
            jobId: `bench_${Date.now()}_${cfg.architecture}_${cfg.includeProtocol}`,
            modelName: cfg.label,
            sourceName: ablationDataset.fileName,
            rows: mapped,
            featureConfig,
            thresholds: defaultThresholds,
            seed: ablationSeed,
            maxEpochs: 25,
            batchSize: 64,
            patience: 5,
            includeProtocol: cfg.includeProtocol,
            architecture: cfg.architecture,
            isDemo: false,
          },
          {
            onProgress: (ep) => {
              setAblationStepLabel(
                `${cfg.label} — Epoch ${ep.epoch}/${ep.maxEpochs} (val_loss ${ep.valLoss.toFixed(4)})`
              );
            },
          }
        );
        ablationHandleRef.current = handle;

        const out = await handle.promise;
        entries.push({
          modelLabel: cfg.label,
          architecture: cfg.architecture,
          featureCount: out.bundle.featureNames.length,
          includeProtocol: cfg.includeProtocol,
          metrics: out.bundle.testMetrics,
          trainingTimeMs: out.trainingTimeMs,
        });
        setAblationResults([...entries]);
      }
    } catch (err) {
      setAblationError(err instanceof Error ? err.message : 'Ablation study failed');
    } finally {
      ablationHandleRef.current = null;
      setAblationRunning(false);
      setAblationStepLabel('');
    }
  };

  const handleStopSectionA = () => {
    ablationHandleRef.current?.stop();
  };

  // --- Section B: Active Local Model vs. Gemini on Holdout Test Set (Resumable via IndexedDB) ---
  const holdoutPool = activeModel?.holdoutSample ?? [];
  const effectiveSampleCap = Math.min(200, holdoutPool.length);

  const evaluateLocalOnHoldoutSample = useCallback(
    (model: ModelBundle, count: number, seed: number) => {
      const pool = model.holdoutSample ?? [];
      const sampled = sampleSeeded(pool, Math.max(1, Math.min(200, count, pool.length)), seed);
      const modelCfg = model.featureConfig ?? featureConfig;
      const validSampled: Array<{ id: string; url: string; label: 0 | 1; values: number[] }> = [];

      for (let i = 0; i < sampled.length; i++) {
        const s = sampled[i];
        const fv = extractFeatures(s.url, modelCfg, model.includeProtocol);
        if (fv) {
          validSampled.push({
            id: `b_${i}`,
            url: s.url,
            label: s.label,
            values: fv.values,
          });
        }
      }

      const tfModel = reconstructModelFromBundle(model);
      let localProbs: number[] = [];
      let localElapsedMs = 0;
      try {
        const t0 = performance.now();
        localProbs = predictBatchProbabilities(
          tfModel,
          validSampled.map((v) => v.values),
          model.scaler
        );
        localElapsedMs = performance.now() - t0;
      } finally {
        tfModel.dispose();
      }

      const localAvgMsPerUrl = validSampled.length > 0 ? localElapsedMs / validSampled.length : 0;
      return { validSampled, localProbs, localAvgMsPerUrl };
    },
    [featureConfig]
  );

  const buildMatchedBenchmarkResult = useCallback(
    (
      validSampled: Array<{ id: string; url: string; label: 0 | 1 }>,
      localProbs: number[],
      localAvgMsPerUrl: number,
      predByUrl: Map<string, 'phishing' | 'safe'>,
      totalGemElapsedMs: number,
      geminiModel: string,
      seed: number
    ): GeminiBenchmarkResult | null => {
      // Compute BOTH evaluators' metrics strictly on the exact same subset scored by Gemini
      const yTrueBoth: number[] = [];
      const yLocalBoth: number[] = [];
      const yGemBoth: number[] = [];
      let disagreementCount = 0;
      let failedCount = 0;

      const rows = validSampled.map((item, idx) => {
        const localProb = localProbs[idx] ?? 0;
        const localPred: 0 | 1 = localProb >= 0.5 ? 1 : 0;
        const gemStr = predByUrl.get(item.url);
        const geminiPred: 0 | 1 | null =
          gemStr === 'phishing' ? 1 : gemStr === 'safe' ? 0 : null;

        if (geminiPred !== null) {
          yTrueBoth.push(item.label);
          yLocalBoth.push(localPred);
          yGemBoth.push(geminiPred);
          if (geminiPred !== localPred) disagreementCount++;
        } else {
          failedCount++;
        }

        return {
          url: item.url,
          trueLabel: item.label,
          localProb,
          localPred,
          geminiPred,
        };
      });

      const scoredByBothCount = yTrueBoth.length;
      if (scoredByBothCount === 0) return null;

      return {
        sampleSize: validSampled.length,
        scoredByBothCount,
        seed,
        geminiModel,
        timestamp: new Date().toISOString(),
        localMetrics: computeBinaryMetrics(yTrueBoth, yLocalBoth),
        localAvgMsPerUrl,
        geminiMetrics: computeBinaryMetrics(yTrueBoth, yGemBoth),
        geminiAvgMsPerUrl: totalGemElapsedMs / scoredByBothCount,
        disagreementCount,
        failedCount,
        rows,
      };
    },
    []
  );

  // Auto-restore saved IndexedDB benchmark checkpoint for (activeModel.id, geminiSeed)
  useEffect(() => {
    let cancelled = false;

    async function loadCheckpoint() {
      if (!activeModel || (activeModel.holdoutSample?.length ?? 0) === 0) {
        setSavedCheckpoint(null);
        setGeminiPausedQuota(null);
        setGeminiResult(null);
        return;
      }

      const cp = await getBenchmarkCheckpoint(activeModel.id, geminiSeed);
      if (cancelled) return;

      if (!cp) {
        setSavedCheckpoint(null);
        setGeminiPausedQuota(null);
        setGeminiResult(null);
        setGeminiError(null);
        return;
      }

      setSavedCheckpoint(cp);
      const cap = Math.min(200, activeModel.holdoutSample?.length ?? 0);
      const restoredCount = Math.max(1, Math.min(cap, cp.sampleSize));
      setGeminiSampleSize(restoredCount);

      const { validSampled, localProbs, localAvgMsPerUrl } = evaluateLocalOnHoldoutSample(
        activeModel,
        restoredCount,
        geminiSeed
      );
      const predMap = new Map<string, 'phishing' | 'safe'>(Object.entries(cp.predictions));
      const matched = buildMatchedBenchmarkResult(
        validSampled,
        localProbs,
        localAvgMsPerUrl,
        predMap,
        cp.elapsedMs,
        cp.geminiModel,
        geminiSeed
      );

      setGeminiResult(matched);
      setGeminiError(null);

      const scoredCount = validSampled.filter((v) => predMap.has(v.url)).length;
      if (cp.status === 'paused_quota' && scoredCount < validSampled.length) {
        setGeminiPausedQuota({
          scored: scoredCount,
          total: validSampled.length,
          rateLimitError: cp.rateLimitError,
        });
      } else {
        setGeminiPausedQuota(null);
      }
    }

    void loadCheckpoint();
    return () => {
      cancelled = true;
    };
  }, [activeModel, geminiSeed, evaluateLocalOnHoldoutSample, buildMatchedBenchmarkResult]);

  const handleResetSavedBenchmark = async () => {
    if (!activeModel || geminiRunning) return;
    await deleteBenchmarkCheckpoint(activeModel.id, geminiSeed);
    setSavedCheckpoint(null);
    setGeminiPausedQuota(null);
    setGeminiResult(null);
    setGeminiError(null);
  };

  const handleRunSectionB = async (mode: 'start' | 'resume' = 'start') => {
    if (!activeModel || holdoutPool.length === 0) {
      setGeminiError(
        'Active model has no stored holdout test URLs. Train a model in Train & Models first.'
      );
      return;
    }

    const isResume = mode === 'resume' && savedCheckpoint !== null;
    const requestedSize = isResume
      ? Math.max(geminiSampleSize, savedCheckpoint.sampleSize)
      : geminiSampleSize;
    const count = Math.max(1, Math.min(200, requestedSize, holdoutPool.length));

    setGeminiError(null);
    setGeminiPausedQuota(null);
    if (!isResume) {
      await deleteBenchmarkCheckpoint(activeModel.id, geminiSeed);
      setSavedCheckpoint(null);
      setGeminiResult(null);
    }
    setGeminiRunning(true);

    // 1. Evaluate Local TF.js model & time inference on the full seeded sample
    const { validSampled, localProbs, localAvgMsPerUrl } = evaluateLocalOnHoldoutSample(
      activeModel,
      count,
      geminiSeed
    );

    const predByUrl = new Map<string, 'phishing' | 'safe'>(
      isResume ? Object.entries(savedCheckpoint.predictions) : []
    );
    let accumElapsedMs = isResume ? savedCheckpoint.elapsedMs : 0;
    let latestGeminiModel = isResume ? savedCheckpoint.geminiModel : 'gemini-4-hydrogen';

    // Map batch item id -> url for quick lookup during onBatchScored
    const idToUrl = new Map<string, string>(validSampled.map((v) => [v.id, v.url]));
    const unscoredItems = validSampled
      .filter((v) => !predByUrl.has(v.url))
      .map((v) => ({ id: v.id, url: v.url }));
    const alreadyScoredCount = validSampled.length - unscoredItems.length;

    // Show existing partial results immediately when resuming
    if (alreadyScoredCount > 0) {
      const existingResult = buildMatchedBenchmarkResult(
        validSampled,
        localProbs,
        localAvgMsPerUrl,
        predByUrl,
        accumElapsedMs,
        latestGeminiModel,
        geminiSeed
      );
      setGeminiResult(existingResult);
    }

    if (unscoredItems.length === 0) {
      const completedCp = await saveBenchmarkCheckpoint({
        modelId: activeModel.id,
        seed: geminiSeed,
        sampleSize: validSampled.length,
        geminiModel: latestGeminiModel,
        elapsedMs: accumElapsedMs,
        predictions: Object.fromEntries(predByUrl.entries()),
        status: 'completed',
        rateLimitError: null,
      });
      setSavedCheckpoint(completedCp);
      setGeminiRunning(false);
      return;
    }

    const totalRemainingBatches = Math.max(1, Math.ceil(unscoredItems.length / 10));
    setGeminiProgress({
      completed: alreadyScoredCount,
      total: validSampled.length,
      batchIndex: 1,
      totalBatches: totalRemainingBatches,
      phase: 'requesting',
      statusDetail: isResume
        ? `Resuming from ${alreadyScoredCount}/${validSampled.length} scored URLs...`
        : 'Preparing local inference and batch 1...',
      estimatedRemainingMs:
        totalRemainingBatches * 3500 + Math.max(0, totalRemainingBatches - 1) * 5000,
    });

    // 2. Evaluate unscored URLs via POST /api/benchmark (batched by 10, paced 5s, 3x 429 backoff)
    const controller = new AbortController();
    geminiAbortRef.current = controller;

    try {
      const gemOutcome = await fetchBenchmarkBatched(unscoredItems, {
        alreadyScoredCount,
        totalSampleSize: validSampled.length,
        signal: controller.signal,
        onProgress: (info) => setGeminiProgress(info),
        onBatchScored: async (batch) => {
          for (const entry of batch.predictions) {
            const url = idToUrl.get(entry.id);
            if (url) predByUrl.set(url, entry.label);
          }
          accumElapsedMs += batch.elapsedMs;
          latestGeminiModel = batch.model || latestGeminiModel;

          // Persist every completed batch immediately to IndexedDB
          const cp = await saveBenchmarkCheckpoint({
            modelId: activeModel.id,
            seed: geminiSeed,
            sampleSize: validSampled.length,
            geminiModel: latestGeminiModel,
            elapsedMs: accumElapsedMs,
            predictions: Object.fromEntries(predByUrl.entries()),
            status: 'in_progress',
            rateLimitError: null,
          });
          setSavedCheckpoint(cp);

          // Update results so far live as each batch finishes
          const liveResult = buildMatchedBenchmarkResult(
            validSampled,
            localProbs,
            localAvgMsPerUrl,
            predByUrl,
            accumElapsedMs,
            latestGeminiModel,
            geminiSeed
          );
          if (liveResult) {
            setGeminiResult(liveResult);
          }
        },
      });

      const finalScoredCount = validSampled.filter((v) => predByUrl.has(v.url)).length;
      const finalResult = buildMatchedBenchmarkResult(
        validSampled,
        localProbs,
        localAvgMsPerUrl,
        predByUrl,
        accumElapsedMs,
        latestGeminiModel,
        geminiSeed
      );
      if (finalResult) {
        setGeminiResult(finalResult);
      }

      if (gemOutcome.pausedByQuota) {
        const fullDetails =
          gemOutcome.rateLimitDetails ||
          gemOutcome.errorMessage ||
          'HTTP 429: Gemini API quota reached.';
        const pausedCp = await saveBenchmarkCheckpoint({
          modelId: activeModel.id,
          seed: geminiSeed,
          sampleSize: validSampled.length,
          geminiModel: latestGeminiModel,
          elapsedMs: accumElapsedMs,
          predictions: Object.fromEntries(predByUrl.entries()),
          status: 'paused_quota',
          rateLimitError: fullDetails,
        });
        setSavedCheckpoint(pausedCp);
        setGeminiPausedQuota({
          scored: finalScoredCount,
          total: validSampled.length,
          rateLimitError: fullDetails,
        });
      } else if (controller.signal.aborted) {
        if (finalScoredCount > 0) {
          const partialCp = await saveBenchmarkCheckpoint({
            modelId: activeModel.id,
            seed: geminiSeed,
            sampleSize: validSampled.length,
            geminiModel: latestGeminiModel,
            elapsedMs: accumElapsedMs,
            predictions: Object.fromEntries(predByUrl.entries()),
            status: 'in_progress',
            rateLimitError: null,
          });
          setSavedCheckpoint(partialCp);
        }
      } else if (finalScoredCount >= validSampled.length) {
        const completedCp = await saveBenchmarkCheckpoint({
          modelId: activeModel.id,
          seed: geminiSeed,
          sampleSize: validSampled.length,
          geminiModel: latestGeminiModel,
          elapsedMs: accumElapsedMs,
          predictions: Object.fromEntries(predByUrl.entries()),
          status: 'completed',
          rateLimitError: null,
        });
        setSavedCheckpoint(completedCp);
      } else if (finalScoredCount === 0) {
        setGeminiError(
          `Gemini benchmark unavailable: ${gemOutcome.errorMessage || 'No URLs were scored by Gemini'}.`
        );
      } else if (gemOutcome.unavailable && gemOutcome.errorMessage) {
        const partialCp = await saveBenchmarkCheckpoint({
          modelId: activeModel.id,
          seed: geminiSeed,
          sampleSize: validSampled.length,
          geminiModel: latestGeminiModel,
          elapsedMs: accumElapsedMs,
          predictions: Object.fromEntries(predByUrl.entries()),
          status: 'in_progress',
          rateLimitError: null,
        });
        setSavedCheckpoint(partialCp);
        setGeminiError(
          `Partial benchmark saved: ${finalScoredCount} of ${validSampled.length} URLs scored by both (${gemOutcome.errorMessage}).`
        );
      }
    } finally {
      geminiAbortRef.current = null;
      setGeminiRunning(false);
    }
  };

  // --- Section C: Scheme Invariance Check on Full Holdout Test Set ---
  const handleRunSectionC = () => {
    if (!activeModel || holdoutPool.length === 0) {
      setInvarianceError(
        'Active model has no stored holdout test URLs. Train a model in Train & Models first.'
      );
      return;
    }

    setInvarianceError(null);
    setInvarianceRunning(true);

    try {
      const modelCfg = activeModel.featureConfig ?? featureConfig;
      const items: Array<{
        bareUrl: string;
        httpValues: number[];
        httpsValues: number[];
        noneValues: number[];
      }> = [];
      let skippedCount = 0;

      for (const entry of holdoutPool) {
        const trimmed = entry.url.trim();
        const bare = trimmed.replace(/^https?:\/\//i, '');
        if (!bare) {
          skippedCount++;
          continue;
        }
        const httpFv = extractFeatures(`http://${bare}`, modelCfg, activeModel.includeProtocol);
        const httpsFv = extractFeatures(`https://${bare}`, modelCfg, activeModel.includeProtocol);
        const noneFv = extractFeatures(bare, modelCfg, activeModel.includeProtocol);

        if (!httpFv || !httpsFv || !noneFv) {
          skippedCount++;
          continue;
        }

        items.push({
          bareUrl: bare,
          httpValues: httpFv.values,
          httpsValues: httpsFv.values,
          noneValues: noneFv.values,
        });
      }

      if (items.length === 0) {
        setInvarianceError('No valid web URLs found in the holdout test set.');
        return;
      }

      const tfModel = reconstructModelFromBundle(activeModel);
      let probsHttp: number[] = [];
      let probsHttps: number[] = [];
      let probsNone: number[] = [];
      try {
        probsHttp = predictBatchProbabilities(
          tfModel,
          items.map((it) => it.httpValues),
          activeModel.scaler
        );
        probsHttps = predictBatchProbabilities(
          tfModel,
          items.map((it) => it.httpsValues),
          activeModel.scaler
        );
        probsNone = predictBatchProbabilities(
          tfModel,
          items.map((it) => it.noneValues),
          activeModel.scaler
        );
      } finally {
        tfModel.dispose();
      }

      let sumDiff = 0;
      let maxDiff = 0;
      let sumHttpVsHttps = 0;
      let maxHttpVsHttps = 0;
      let sumHttpVsNone = 0;
      let maxHttpVsNone = 0;

      const allRows: SchemeInvarianceRow[] = items.map((item, i) => {
        const pHttp = probsHttp[i] ?? 0;
        const pHttps = probsHttps[i] ?? 0;
        const pNone = probsNone[i] ?? 0;
        const spread = Math.max(pHttp, pHttps, pNone) - Math.min(pHttp, pHttps, pNone);
        const dHttpHttps = Math.abs(pHttp - pHttps);
        const dHttpNone = Math.abs(pHttp - pNone);

        sumDiff += spread;
        if (spread > maxDiff) maxDiff = spread;
        sumHttpVsHttps += dHttpHttps;
        if (dHttpHttps > maxHttpVsHttps) maxHttpVsHttps = dHttpHttps;
        sumHttpVsNone += dHttpNone;
        if (dHttpNone > maxHttpVsNone) maxHttpVsNone = dHttpNone;

        return {
          bareUrl: item.bareUrl,
          pHttp,
          pHttps,
          pNone,
          maxSpread: spread,
        };
      });

      const topDiffRows = [...allRows]
        .sort((a, b) => b.maxSpread - a.maxSpread)
        .slice(0, 8);

      setInvarianceResult({
        modelId: activeModel.id,
        modelName: activeModel.name,
        includeProtocol: activeModel.includeProtocol,
        featureVersion: activeModel.featureVersion,
        testedCount: items.length,
        skippedCount,
        avgDiff: sumDiff / items.length,
        maxDiff,
        avgHttpVsHttps: sumHttpVsHttps / items.length,
        maxHttpVsHttps,
        avgHttpVsNone: sumHttpVsNone / items.length,
        maxHttpVsNone,
        topDiffRows,
      });
    } catch (err) {
      setInvarianceError(
        err instanceof Error ? err.message : 'Scheme invariance check failed'
      );
    } finally {
      setInvarianceRunning(false);
    }
  };

  const sectionAChartData = useMemo(
    () =>
      ablationResults.map((r) => ({
        name:
          r.architecture === 'logistic'
            ? `Logistic (${r.featureCount})`
            : r.includeProtocol
              ? `MLP + Protocol (${r.featureCount})`
              : `Primary MLP (${r.featureCount})`,
        Accuracy: Number((r.metrics.accuracy * 100).toFixed(1)),
        Precision: Number((r.metrics.precision * 100).toFixed(1)),
        Recall: Number((r.metrics.recall * 100).toFixed(1)),
        F1: Number((r.metrics.f1 * 100).toFixed(1)),
      })),
    [ablationResults]
  );

  const protocolDeltaF1 = useMemo(() => {
    const primary = ablationResults.find((r) => r.architecture === 'mlp' && !r.includeProtocol);
    const withProto = ablationResults.find((r) => r.architecture === 'mlp' && r.includeProtocol);
    if (!primary || !withProto) return null;
    return (withProto.metrics.f1 - primary.metrics.f1) * 100;
  }, [ablationResults]);

  const sectionBChartData = useMemo(() => {
    if (!geminiResult) return [];
    return [
      {
        metric: 'Accuracy',
        Local: Number((geminiResult.localMetrics.accuracy * 100).toFixed(1)),
        Gemini: Number((geminiResult.geminiMetrics.accuracy * 100).toFixed(1)),
      },
      {
        metric: 'Precision',
        Local: Number((geminiResult.localMetrics.precision * 100).toFixed(1)),
        Gemini: Number((geminiResult.geminiMetrics.precision * 100).toFixed(1)),
      },
      {
        metric: 'Recall',
        Local: Number((geminiResult.localMetrics.recall * 100).toFixed(1)),
        Gemini: Number((geminiResult.geminiMetrics.recall * 100).toFixed(1)),
      },
      {
        metric: 'F1 Score',
        Local: Number((geminiResult.localMetrics.f1 * 100).toFixed(1)),
        Gemini: Number((geminiResult.geminiMetrics.f1 * 100).toFixed(1)),
      },
    ];
  }, [geminiResult]);

  return (
    <div className="space-y-6">
      {/* Section A: Feature & Model Ablation Study */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold text-slate-100">
              Section A. Protocol Ablation &amp; Architecture Study
            </h1>
            <p className="text-xs text-slate-400">
              Compares Primary MLP ({FEATURE_DEFINITIONS.length} features, no protocol) vs. Protocol-Included MLP ({FEATURE_DEFINITIONS.length + 1} features, +isHttps) vs. Logistic Regression baseline on the exact same seeded 70/15/15 split to measure <span className="font-mono">https://</span> shortcut reliance.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={ablationFileRef}
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleLoadAblationCsv(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => void handleLoadStarterForAblation()}
              disabled={ablationRunning}
              className="rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              Use Starter CSV
            </button>
            <button
              type="button"
              onClick={() => ablationFileRef.current?.click()}
              disabled={ablationRunning}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              <FileUp className="h-3.5 w-3.5" />
              Upload Dataset CSV
            </button>
          </div>
        </div>

        {ablationDataset && (
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-slate-800 bg-[#0B1120] px-4 py-3 text-xs">
            <div className="flex flex-wrap items-center gap-3 text-slate-300">
              <span className="font-mono text-slate-100">{ablationDataset.fileName}</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="font-mono tabular-nums">
                {ablationDataset.rows.length.toLocaleString()} rows
              </span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="radio"
                  name="ablationMapping"
                  checked={ablationMapping === 'one_is_phishing'}
                  onChange={() => setAblationMapping('one_is_phishing')}
                />
                1 = phishing
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="radio"
                  name="ablationMapping"
                  checked={ablationMapping === 'one_is_safe'}
                  onChange={() => setAblationMapping('one_is_safe')}
                />
                1 = safe
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeLogistic}
                  onChange={(e) => setIncludeLogistic(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-sky-500"
                />
                Include Logistic Regression baseline
              </label>
              <label className="inline-flex items-center gap-1.5 text-slate-400">
                Seed:
                <input
                  type="number"
                  value={ablationSeed}
                  onChange={(e) => setAblationSeed(Number(e.target.value) || 42)}
                  className="w-20 rounded border border-slate-700 bg-[#0F172A] px-2 py-1 font-mono text-xs text-slate-100"
                />
              </label>
              {ablationRunning ? (
                <button
                  type="button"
                  onClick={handleStopSectionA}
                  className="inline-flex items-center gap-1.5 rounded-md bg-amber-500 px-3 py-1.5 font-semibold text-slate-950"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleRunSectionA()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-3.5 py-1.5 font-semibold text-slate-950 hover:bg-sky-400"
                >
                  <Play className="h-3.5 w-3.5" />
                  Run Ablation Study
                </button>
              )}
            </div>
          </div>
        )}

        {ablationRunning && ablationStepLabel && (
          <div className="flex items-center gap-2 text-xs text-sky-300 font-mono">
            <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
            <span>{ablationStepLabel}</span>
          </div>
        )}

        {ablationError && (
          <div className="flex items-center gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-4 py-2.5 text-xs text-red-200">
            <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
            <span>{ablationError}</span>
          </div>
        )}

        {ablationResults.length > 0 && (
          <div className="space-y-4">
            {protocolDeltaF1 !== null && (
              <div className="rounded-md border border-slate-800 bg-[#0B1120] px-4 py-3 text-xs text-slate-300">
                <span className="font-semibold text-slate-100">Protocol Shortcut Reliance Delta:</span>{' '}
                Adding <span className="font-mono text-sky-300">isHttps</span> shifted holdout F1 by{' '}
                <span
                  className={`font-mono font-semibold ${
                    protocolDeltaF1 > 3 ? 'text-amber-400' : 'text-emerald-400'
                  }`}
                >
                  {protocolDeltaF1 >= 0 ? '+' : ''}
                  {protocolDeltaF1.toFixed(2)}%
                </span>
                .{' '}
                {protocolDeltaF1 > 3
                  ? 'A large jump indicates the dataset has strong HTTP/HTTPS class skew; keeping protocol excluded in the primary model prevents false confidence on HTTPS phishing.'
                  : `Small delta suggests the ${FEATURE_DEFINITIONS.length} lexical features capture most signal without relying on HTTP/HTTPS scheme shortcuts.`}
              </div>
            )}

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-7 overflow-x-auto rounded-md border border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                      <th className="px-3 py-2 font-medium">Model Variant</th>
                      <th className="px-3 py-2 text-right font-medium">Acc</th>
                      <th className="px-3 py-2 text-right font-medium">Prec</th>
                      <th className="px-3 py-2 text-right font-medium">Rec</th>
                      <th className="px-3 py-2 text-right font-medium">F1</th>
                      <th className="px-3 py-2 text-right font-medium">Train Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {ablationResults.map((entry) => (
                      <tr key={entry.modelLabel}>
                        <td className="px-3 py-2.5 text-slate-100 font-medium">
                          {entry.modelLabel}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                          {(entry.metrics.accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                          {(entry.metrics.precision * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                          {(entry.metrics.recall * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-sky-300">
                          {(entry.metrics.f1 * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-400">
                          {(entry.trainingTimeMs / 1000).toFixed(1)}s
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="lg:col-span-5 h-56 rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sectionAChartData}>
                    <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                    <XAxis dataKey="name" stroke="#64748B" fontSize={10} />
                    <YAxis domain={[0, 100]} stroke="#64748B" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Precision" fill="#38BDF8" />
                    <Bar dataKey="Recall" fill="#34D399" />
                    <Bar dataKey="F1" fill="#F59E0B" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Section B: Active Local Model vs. Gemini */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              Section B. Local TF.js Model vs. Gemini Holdout Benchmark
            </h2>
            <p className="text-xs text-slate-400">
              Draws a seeded random sample of up to 200 untouched holdout test URLs from the active model and evaluates both client-side TF.js inference and <span className="font-mono">POST /api/benchmark</span> (batches of 10, paced 5s apart with 429 backoff). Both evaluators are scored on the exact same subset of URLs scored by Gemini.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <BarChart3 className="h-4 w-4 text-sky-400" />
            <span>
              Available holdout URLs:{' '}
              <strong className="font-mono tabular-nums text-slate-200">
                {holdoutPool.length}
              </strong>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-4 rounded-md border border-slate-800 bg-[#0B1120] p-4">
          <div className="flex flex-wrap items-end gap-4 text-xs">
            <label className="space-y-1 text-slate-400">
              <span className="block">Sample Size (max 200)</span>
              <input
                type="number"
                min={1}
                max={Math.max(1, effectiveSampleCap)}
                value={geminiSampleSize}
                onChange={(e) =>
                  setGeminiSampleSize(
                    Math.max(1, Math.min(200, Number(e.target.value) || 20))
                  )
                }
                className="w-28 rounded border border-slate-700 bg-[#0F172A] px-2.5 py-1.5 font-mono text-xs text-slate-100"
              />
            </label>
            <label className="space-y-1 text-slate-400">
              <span className="block">Sample Seed</span>
              <input
                type="number"
                value={geminiSeed}
                onChange={(e) => setGeminiSeed(Number(e.target.value) || 101)}
                className="w-28 rounded border border-slate-700 bg-[#0F172A] px-2.5 py-1.5 font-mono text-xs text-slate-100"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {geminiRunning ? (
              <button
                type="button"
                onClick={() => geminiAbortRef.current?.abort()}
                className="inline-flex items-center gap-1.5 rounded-md bg-amber-500 px-3.5 py-2 text-xs font-semibold text-slate-950"
              >
                <Square className="h-3.5 w-3.5" />
                Pause ({geminiProgress?.completed ?? 0}/{geminiProgress?.total ?? 0})
              </button>
            ) : (
              <>
                {savedCheckpoint &&
                  savedCheckpoint.status !== 'completed' &&
                  Object.keys(savedCheckpoint.predictions).length <
                    Math.max(geminiSampleSize, savedCheckpoint.sampleSize) && (
                    <button
                      type="button"
                      disabled={!activeModel || holdoutPool.length === 0}
                      onClick={() => void handleRunSectionB('resume')}
                      className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-40 transition-colors"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Resume ({Object.keys(savedCheckpoint.predictions).length}/
                      {Math.min(
                        effectiveSampleCap,
                        Math.max(geminiSampleSize, savedCheckpoint.sampleSize)
                      )}
                      )
                    </button>
                  )}
                <button
                  type="button"
                  disabled={!activeModel || holdoutPool.length === 0}
                  onClick={() => void handleRunSectionB('start')}
                  className="inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40 transition-colors"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {savedCheckpoint ? 'Restart Fresh' : 'Run Model vs. Gemini Benchmark'}
                </button>
                {savedCheckpoint && (
                  <button
                    type="button"
                    onClick={() => void handleResetSavedBenchmark()}
                    title="Clear saved benchmark progress for this model and seed"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-700 transition-colors"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Clear Saved
                  </button>
                )}
              </>
            )}
          </div>
        </div>

        {geminiRunning && geminiProgress && (
          <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
              <span
                className={
                  geminiProgress.phase === 'retrying'
                    ? 'text-amber-300'
                    : geminiProgress.phase === 'pacing'
                      ? 'text-slate-300'
                      : 'text-sky-300'
                }
              >
                {geminiProgress.statusDetail ||
                  `Batch ${geminiProgress.batchIndex}/${geminiProgress.totalBatches}...`}
              </span>
              <span className="tabular-nums text-slate-300">
                {geminiProgress.completed} / {geminiProgress.total} URLs (
                {geminiProgress.total > 0
                  ? Math.round((geminiProgress.completed / geminiProgress.total) * 100)
                  : 0}
                %) · {formatEta(geminiProgress.estimatedRemainingMs)}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full transition-all duration-300 ${
                  geminiProgress.phase === 'retrying' ? 'bg-amber-400' : 'bg-sky-500'
                }`}
                style={{
                  width: `${
                    geminiProgress.total > 0
                      ? (geminiProgress.completed / geminiProgress.total) * 100
                      : 0
                  }%`,
                }}
              />
            </div>
          </div>
        )}

        {!geminiRunning && geminiPausedQuota && (
          <div className="rounded-md border border-amber-500/40 bg-amber-950/30 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 text-xs text-amber-100">
                <PauseCircle className="h-4 w-4 text-amber-400 shrink-0" aria-hidden="true" />
                <span className="font-medium">
                  Paused: Gemini quota reached. {geminiPausedQuota.scored} of{' '}
                  {geminiPausedQuota.total} scored. Resume later.
                </span>
              </div>
              <button
                type="button"
                disabled={!activeModel || holdoutPool.length === 0}
                onClick={() => void handleRunSectionB('resume')}
                className="inline-flex items-center gap-1.5 rounded-md bg-amber-400 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-300 disabled:opacity-40 transition-colors shrink-0"
              >
                <Play className="h-3.5 w-3.5" />
                Resume
              </button>
            </div>

            {geminiPausedQuota.rateLimitError && (
              <details className="group rounded border border-amber-500/25 bg-[#0B1120]/90">
                <summary className="flex cursor-pointer list-none items-center gap-1.5 px-3 py-2 text-xs font-medium text-amber-200/90 hover:text-amber-100 select-none">
                  <ChevronRight className="h-3.5 w-3.5 text-amber-400 transition-transform group-open:rotate-90 shrink-0" />
                  <span>Full 429 API error details (check per-minute vs. daily limit)</span>
                </summary>
                <pre className="max-h-56 overflow-auto border-t border-amber-500/20 px-3 py-2.5 font-mono text-[11px] leading-relaxed text-amber-100/90 whitespace-pre-wrap break-words">
                  {geminiPausedQuota.rateLimitError}
                </pre>
              </details>
            )}
          </div>
        )}

        {geminiError && (
          <div className="flex items-center gap-2 rounded-md border border-amber-500/30 bg-amber-950/25 px-4 py-2.5 text-xs text-amber-200">
            <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
            <span>{geminiError}</span>
          </div>
        )}

        {geminiResult && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="lg:col-span-7 overflow-x-auto rounded-md border border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                      <th className="px-3 py-2 font-medium">Evaluator</th>
                      <th className="px-3 py-2 text-right font-medium">Accuracy</th>
                      <th className="px-3 py-2 text-right font-medium">Precision</th>
                      <th className="px-3 py-2 text-right font-medium">Recall</th>
                      <th className="px-3 py-2 text-right font-medium">F1 Score</th>
                      <th className="px-3 py-2 text-right font-medium">Avg ms / URL</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    <tr>
                      <td className="px-3 py-2.5 font-medium text-slate-100">
                        Local TF.js ({activeModel?.name})
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(geminiResult.localMetrics.accuracy * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(geminiResult.localMetrics.precision * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(geminiResult.localMetrics.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-sky-300">
                        {(geminiResult.localMetrics.f1 * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-emerald-400">
                        {geminiResult.localAvgMsPerUrl.toFixed(2)} ms
                      </td>
                    </tr>
                    <tr>
                      <td className="px-3 py-2.5 font-medium text-slate-100">
                        Gemini ({geminiResult.geminiModel})
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(geminiResult.geminiMetrics.accuracy * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(geminiResult.geminiMetrics.precision * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(geminiResult.geminiMetrics.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-amber-300">
                        {(geminiResult.geminiMetrics.f1 * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-300">
                        {geminiResult.geminiAvgMsPerUrl.toFixed(1)} ms
                      </td>
                    </tr>
                  </tbody>
                </table>
                <div className="border-t border-slate-800 bg-[#0B1120] px-3 py-2 text-[11px] text-slate-400 font-mono tabular-nums flex flex-wrap items-center gap-x-2 gap-y-1">
                  <span className="font-semibold text-slate-200">
                    n = {geminiResult.scoredByBothCount} URLs scored by both
                  </span>
                  <span aria-hidden="true" className="text-slate-600">·</span>
                  <span>Seed {geminiResult.seed}</span>
                  <span aria-hidden="true" className="text-slate-600">·</span>
                  <span>Local/Gemini disagreements: {geminiResult.disagreementCount}</span>
                  {geminiResult.failedCount > 0 && (
                    <>
                      <span aria-hidden="true" className="text-slate-600">·</span>
                      <span className="text-amber-300">
                        {geminiResult.failedCount} of {geminiResult.sampleSize} unscored by Gemini (excluded from both)
                      </span>
                    </>
                  )}
                </div>
              </div>

              <div className="lg:col-span-5 h-56 rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sectionBChartData}>
                    <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                    <XAxis dataKey="metric" stroke="#64748B" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#64748B" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Local" name="Local TF.js" fill="#38BDF8" />
                    <Bar dataKey="Gemini" name="Gemini" fill="#F59E0B" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Disagreement samples preview */}
            {geminiResult.disagreementCount > 0 && (
              <div className="space-y-2">
                <h3 className="text-xs font-semibold text-slate-300">
                  Sample Disagreements (showing up to 15)
                </h3>
                <div className="overflow-x-auto rounded-md border border-slate-800">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                        <th className="px-3 py-2 font-medium">Defanged URL</th>
                        <th className="px-3 py-2 font-medium">Ground Truth</th>
                        <th className="px-3 py-2 font-medium">Local TF.js</th>
                        <th className="px-3 py-2 font-medium">Gemini</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {geminiResult.rows
                        .filter((r) => r.geminiPred !== null && r.geminiPred !== r.localPred)
                        .slice(0, 15)
                        .map((r, i) => (
                          <tr key={i}>
                            <td className="max-w-[420px] truncate px-3 py-1.5 font-mono text-slate-200">
                              {defangUrl(r.url)}
                            </td>
                            <td className="px-3 py-1.5">
                              <span
                                className={
                                  r.trueLabel === 1 ? 'text-red-400' : 'text-emerald-400'
                                }
                              >
                                {r.trueLabel === 1 ? 'Phishing' : 'Safe'}
                              </span>
                            </td>
                            <td className="px-3 py-1.5 font-mono tabular-nums text-slate-300">
                              {r.localPred === 1 ? 'Phishing' : 'Safe'} (
                              {(r.localProb * 100).toFixed(0)}%)
                            </td>
                            <td className="px-3 py-1.5 text-slate-300">
                              {r.geminiPred === 1 ? 'Phishing' : 'Safe'}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Section C: Scheme Invariance Check */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              Section C. Scheme Invariance Check
            </h2>
            <p className="text-xs text-slate-400">
              Scores every URL in the active model&apos;s holdout test set three ways — with{' '}
              <span className="font-mono text-slate-300">http://</span>,{' '}
              <span className="font-mono text-slate-300">https://</span>, and with no scheme — and measures the average and maximum score difference. For the primary model, both should be near 0.
            </p>
          </div>
          <button
            type="button"
            disabled={!activeModel || holdoutPool.length === 0 || invarianceRunning}
            onClick={handleRunSectionC}
            className="inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40 transition-colors"
          >
            {invarianceRunning ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Checking {holdoutPool.length} URLs...
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" />
                Run Scheme Invariance Check ({holdoutPool.length} URLs)
              </>
            )}
          </button>
        </div>

        {invarianceError && (
          <div className="flex items-center gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-4 py-2.5 text-xs text-red-200">
            <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
            <span>{invarianceError}</span>
          </div>
        )}

        {invarianceResult && invarianceResult.modelId === activeModel?.id && (
          <div className="space-y-4">
            {/* Pass/Fail Verdict Banner */}
            {invarianceResult.maxDiff < 1e-4 ? (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-emerald-500/30 bg-emerald-950/25 px-4 py-3 text-xs text-emerald-200">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" aria-hidden="true" />
                  <span>
                    <strong className="font-semibold text-emerald-300">Scheme Invariant</strong> —{' '}
                    <span className="font-mono">{invarianceResult.modelName}</span> (v{invarianceResult.featureVersion}) produced identical predictions across{' '}
                    <span className="font-mono">http://</span>,{' '}
                    <span className="font-mono">https://</span>, and schemeless inputs on all{' '}
                    <span className="font-mono tabular-nums">{invarianceResult.testedCount}</span> holdout URLs.
                  </span>
                </div>
                <span className="font-mono tabular-nums text-emerald-300">
                  Max diff: {(invarianceResult.maxDiff * 100).toFixed(4)}%
                </span>
              </div>
            ) : (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-red-500/30 bg-red-950/30 px-4 py-3 text-xs text-red-200">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" aria-hidden="true" />
                  <span>
                    <strong className="font-semibold text-red-300">Scheme Leakage Detected</strong> —{' '}
                    Scores shifted by up to{' '}
                    <span className="font-mono tabular-nums font-semibold">
                      {(invarianceResult.maxDiff * 100).toFixed(2)}%
                    </span>{' '}
                    when changing only the URL scheme.
                    {invarianceResult.includeProtocol
                      ? ' This model explicitly includes the isHttps feature.'
                      : ' Retrain with v1.2.0 schemeless features to eliminate scheme leakage.'}
                  </span>
                </div>
                <span className="font-mono tabular-nums text-red-300">
                  Avg diff: {(invarianceResult.avgDiff * 100).toFixed(4)}%
                </span>
              </div>
            )}

            {/* Summary Metric Cards */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <div className="text-[11px] text-slate-400">Holdout URLs Tested</div>
                <div className="mt-1 font-mono text-base font-semibold tabular-nums text-slate-100">
                  {invarianceResult.testedCount.toLocaleString()}
                </div>
                {invarianceResult.skippedCount > 0 && (
                  <div className="mt-0.5 text-[11px] text-slate-500 font-mono">
                    {invarianceResult.skippedCount} non-web skipped
                  </div>
                )}
              </div>
              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <div className="text-[11px] text-slate-400">Average Score Diff</div>
                <div
                  className={`mt-1 font-mono text-base font-semibold tabular-nums ${
                    invarianceResult.avgDiff < 1e-4 ? 'text-emerald-400' : 'text-amber-400'
                  }`}
                >
                  {(invarianceResult.avgDiff * 100).toFixed(4)}%
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500 font-mono tabular-nums">
                  {invarianceResult.avgDiff.toFixed(6)} prob
                </div>
              </div>
              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <div className="text-[11px] text-slate-400">Maximum Score Diff</div>
                <div
                  className={`mt-1 font-mono text-base font-semibold tabular-nums ${
                    invarianceResult.maxDiff < 1e-4 ? 'text-emerald-400' : 'text-red-400'
                  }`}
                >
                  {(invarianceResult.maxDiff * 100).toFixed(4)}%
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500 font-mono tabular-nums">
                  {invarianceResult.maxDiff.toFixed(6)} prob
                </div>
              </div>
              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <div className="text-[11px] text-slate-400">Max |http − https| / |http − none|</div>
                <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-slate-200">
                  {(invarianceResult.maxHttpVsHttps * 100).toFixed(4)}% /{' '}
                  {(invarianceResult.maxHttpVsNone * 100).toFixed(4)}%
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500">
                  Pairwise max spread
                </div>
              </div>
            </div>

            {/* Top Diff Inspection Table */}
            <div className="space-y-2">
              <h3 className="text-xs font-semibold text-slate-300">
                Holdout Sample Verification (top {invarianceResult.topDiffRows.length} rows sorted by max spread)
              </h3>
              <div className="overflow-x-auto rounded-md border border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                      <th className="px-3 py-2 font-medium">Schemeless URL (defanged)</th>
                      <th className="px-3 py-2 text-right font-medium">http://</th>
                      <th className="px-3 py-2 text-right font-medium">https://</th>
                      <th className="px-3 py-2 text-right font-medium">No Scheme</th>
                      <th className="px-3 py-2 text-right font-medium">Max Diff</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {invarianceResult.topDiffRows.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-900/50">
                        <td className="max-w-[380px] truncate px-3 py-1.5 font-mono text-slate-200">
                          {defangUrl(r.bareUrl)}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono tabular-nums text-slate-300">
                          {(r.pHttp * 100).toFixed(2)}%
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono tabular-nums text-slate-300">
                          {(r.pHttps * 100).toFixed(2)}%
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono tabular-nums text-slate-300">
                          {(r.pNone * 100).toFixed(2)}%
                        </td>
                        <td
                          className={`px-3 py-1.5 text-right font-mono tabular-nums font-medium ${
                            r.maxSpread < 1e-4 ? 'text-emerald-400' : 'text-red-400'
                          }`}
                        >
                          {(r.maxSpread * 100).toFixed(4)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
