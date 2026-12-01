import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  FileUp,
  Info,
  Play,
  Sliders,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { FeatureConfig } from '../types/features';
import type { EpochLog, ModelBundle, ThresholdConfig } from '../types/model';
import type { ReviewedTrainingRecord } from '../types/triage';
import { FEATURE_DEFINITIONS, FEATURE_VERSION } from '../core/featureExtractor';
import {
  applyLabelMapping,
  computeDatasetHealth,
  parseTrainingCsv,
  type LabelMapping,
  type ParsedCsvDataset,
} from '../ml/csvDataset';
import { startTrainingInWorker, type ActiveTrainingHandle } from '../ml/workerRunner';
import {
  buildCutoffTradeoffTables,
  evaluateThresholds,
  tuneThresholdsFromValidation,
} from '../ml/thresholdTuner';
import { clearReviewedTrainingPool, deleteModel, saveModel } from '../storage/db';
import { NOT_FLAGGED_TOOLTIP } from './RowDrawer';

interface TrainTabProps {
  models: ModelBundle[];
  activeModel: ModelBundle | null;
  featureConfig: FeatureConfig;
  defaultThresholds: ThresholdConfig;
  reviewedPool: ReviewedTrainingRecord[];
  onModelTrained: (bundle: ModelBundle) => Promise<void>;
  onSelectActiveModel: (id: string) => Promise<void>;
  onModelsChanged: () => Promise<void>;
  onReviewedPoolUpdated: () => Promise<void>;
}

export function TrainTab({
  models,
  activeModel,
  featureConfig,
  defaultThresholds,
  reviewedPool,
  onModelTrained,
  onSelectActiveModel,
  onModelsChanged,
  onReviewedPoolUpdated,
}: TrainTabProps) {
  const [dataset, setDataset] = useState<ParsedCsvDataset | null>(null);
  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [labelMapping, setLabelMapping] = useState<LabelMapping>('one_is_phishing');
  const [includeReviewedPool, setIncludeReviewedPool] = useState(true);

  const [modelName, setModelName] = useState('Custom Lexical MLP');
  const [seed, setSeed] = useState(42);
  const [maxEpochs, setMaxEpochs] = useState(30);

  const [isParsingCsv, setIsParsingCsv] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [epochLogs, setEpochLogs] = useState<EpochLog[]>([]);
  const [trainingLogs, setTrainingLogs] = useState<string[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [importNotice, setImportNotice] = useState<{ type: 'ok' | 'error'; text: string } | null>(
    null
  );

  const [tunerModelId, setTunerModelId] = useState<string | null>(null);
  const [tunerSavedMsg, setTunerSavedMsg] = useState<string | null>(null);
  const [targetSafeNpvPct, setTargetSafeNpvPct] = useState<number>(90);

  const workerHandleRef = useRef<ActiveTrainingHandle | null>(null);
  const csvInputRef = useRef<HTMLInputElement | null>(null);
  const bundleInputRef = useRef<HTMLInputElement | null>(null);

  const handleCsvSelected = async (
    file: File,
    overrideColumns?: { urlColumn?: string; labelColumn?: string }
  ) => {
    setIsParsingCsv(true);
    setErrorBanner(null);
    try {
      const parsed = await parseTrainingCsv(file, file.name, overrideColumns);
      setSourceFile(file);
      setDataset(parsed);
      setLabelMapping(parsed.recommendedMapping);
      const cleanName = file.name.replace(/\.csv$/i, '').slice(0, 36);
      setModelName(`Lexical MLP — ${cleanName}`);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to parse CSV');
    } finally {
      setIsParsingCsv(false);
    }
  };

  // Mapped rows (dataset + optional reviewed triage URLs)
  const combinedMappedRows = useMemo(() => {
    const base = dataset ? applyLabelMapping(dataset.rows, labelMapping) : [];
    if (includeReviewedPool && reviewedPool.length > 0) {
      const extra = reviewedPool.map((r) => ({ url: r.rawUrl, label: r.label }));
      return [...base, ...extra];
    }
    return base;
  }, [dataset, includeReviewedPool, labelMapping, reviewedPool]);

  const previewRows = useMemo(() => {
    if (!dataset) return [];
    return dataset.rows.slice(0, 5).map((r) => ({
      url: r.url,
      rawLabel: r.rawLabel,
      mappedClass:
        (labelMapping === 'one_is_phishing' ? r.numericLabel : r.numericLabel === 1 ? 0 : 1) === 1
          ? 'Phishing'
          : 'Safe',
    }));
  }, [dataset, labelMapping]);

  const health = useMemo(() => {
    if (combinedMappedRows.length === 0) return null;
    return computeDatasetHealth(combinedMappedRows);
  }, [combinedMappedRows]);

  const handleStartTraining = async () => {
    if (combinedMappedRows.length < 30) {
      setErrorBanner('At least 30 labeled URLs are required to run a 70/15/15 split and train.');
      return;
    }

    setErrorBanner(null);
    setTunerSavedMsg(null);
    setEpochLogs([]);
    setTrainingLogs([]);
    setIsTraining(true);

    const jobId = `train_${Date.now()}`;
    const handle = startTrainingInWorker(
      {
        jobId,
        modelName: modelName.trim() || 'Custom Lexical MLP',
        sourceName: dataset
          ? `${dataset.fileName}${includeReviewedPool && reviewedPool.length > 0 ? ` + ${reviewedPool.length} reviewed` : ''}`
          : `Reviewed Triage Pool (${reviewedPool.length} URLs)`,
        rows: combinedMappedRows,
        featureConfig,
        thresholds: defaultThresholds,
        seed,
        maxEpochs,
        batchSize: 64,
        patience: 5,
        includeProtocol: false,
        architecture: 'mlp',
        isDemo: false,
      },
      {
        onLog: (msg) => setTrainingLogs((prev) => [...prev, msg]),
        onProgress: (ep) => setEpochLogs((prev) => [...prev, ep]),
      }
    );

    workerHandleRef.current = handle;

    try {
      const result = await handle.promise;
      await onModelTrained(result.bundle);
      setTunerModelId(result.bundle.id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Training failed');
    } finally {
      workerHandleRef.current = null;
      setIsTraining(false);
    }
  };

  const handleStopTraining = () => {
    workerHandleRef.current?.stop();
  };

  // Auto-tuner target model (newly trained or currently active)
  const tunerTargetModel = useMemo(() => {
    if (tunerModelId) {
      const found = models.find((m) => m.id === tunerModelId);
      if (found) return found;
    }
    return activeModel;
  }, [activeModel, models, tunerModelId]);

  const effectiveTargetSafeNpv = Math.max(50, Math.min(99, targetSafeNpvPct)) / 100;

  const tuningReport = useMemo(() => {
    if (!tunerTargetModel?.valPredictions || tunerTargetModel.valPredictions.length === 0) {
      return null;
    }
    return tuneThresholdsFromValidation(
      tunerTargetModel.valPredictions,
      0.95,
      effectiveTargetSafeNpv,
      20
    );
  }, [effectiveTargetSafeNpv, tunerTargetModel]);

  // Trade-off tables anchored to the model's current saved thresholds (or recommended pair)
  const tunerAnchor: ThresholdConfig | null = useMemo(() => {
    if (!tuningReport || !tunerTargetModel) return null;
    const saved = tunerTargetModel.thresholds;
    if (saved && saved.phishingMin >= saved.safeMax + 0.05) {
      return saved;
    }
    return tuningReport.recommended;
  }, [tunerTargetModel, tuningReport]);

  const dualTradeoffTables = useMemo(() => {
    if (!tunerTargetModel?.valPredictions || !tuningReport || !tunerAnchor) return null;
    return buildCutoffTradeoffTables(
      tunerTargetModel.valPredictions,
      tunerAnchor.safeMax,
      tunerAnchor.phishingMin,
      tuningReport.recommended.safeMax,
      tuningReport.recommended.phishingMin
    );
  }, [tunerAnchor, tunerTargetModel, tuningReport]);

  const activeAnchorEval = useMemo(() => {
    if (!tunerTargetModel?.valPredictions || !tunerAnchor) return null;
    return evaluateThresholds(
      tunerTargetModel.valPredictions,
      tunerAnchor.safeMax,
      tunerAnchor.phishingMin
    );
  }, [tunerAnchor, tunerTargetModel]);

  const handleApplyTunedThresholds = async (chosen: ThresholdConfig) => {
    if (!tunerTargetModel) return;
    const updated: ModelBundle = {
      ...tunerTargetModel,
      thresholds: chosen,
    };
    await saveModel(updated);
    await onModelsChanged();
    setTunerSavedMsg(
      `Saved thresholds (Not Flagged < ${chosen.safeMax.toFixed(2)}, Phishing > ${chosen.phishingMin.toFixed(2)}) onto "${updated.name}".`
    );
  };

  // Export Model Bundle JSON
  const handleExportModel = (bundle: ModelBundle) => {
    const content = JSON.stringify(bundle, null, 2);
    const blob = new Blob([content], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const slug = bundle.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 32);
    a.download = `phishtriage-model-${slug}-v${bundle.featureVersion}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Version-gated Model Bundle Import
  const handleImportModelBundle = async (file: File) => {
    setImportNotice(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<ModelBundle>;

      if (!parsed || typeof parsed !== 'object') {
        setImportNotice({ type: 'error', text: 'Invalid JSON file format.' });
        return;
      }

      if (parsed.featureVersion !== FEATURE_VERSION) {
        setImportNotice({
          type: 'error',
          text: `Import rejected: bundle featureVersion "${String(parsed.featureVersion ?? 'missing')}" does not match required FEATURE_VERSION "${FEATURE_VERSION}".`,
        });
        return;
      }

      if (
        !parsed.id ||
        !parsed.name ||
        !Array.isArray(parsed.weights) ||
        !Array.isArray(parsed.featureNames) ||
        !parsed.scaler ||
        !Array.isArray(parsed.scaler.mean) ||
        parsed.scaler.mean.length !== parsed.featureNames.length
      ) {
        setImportNotice({
          type: 'error',
          text: 'Import rejected: model bundle is missing required weights, featureNames, or matching scaler arrays.',
        });
        return;
      }

      const bundle = parsed as ModelBundle;
      await saveModel(bundle);
      await onSelectActiveModel(bundle.id);
      await onModelsChanged();
      setImportNotice({
        type: 'ok',
        text: `Imported and activated "${bundle.name}" (featureVersion ${bundle.featureVersion}, Test F1 ${(bundle.testMetrics.f1 * 100).toFixed(1)}%).`,
      });
    } catch (err) {
      setImportNotice({
        type: 'error',
        text: `Failed to import bundle: ${err instanceof Error ? err.message : 'Malformed JSON'}`,
      });
    }
  };

  const handleDeleteModel = async (id: string) => {
    await deleteModel(id);
    await onModelsChanged();
  };

  const latestEpoch = epochLogs[epochLogs.length - 1];

  return (
    <div className="space-y-6">
      {/* Section 1: CSV Import & Explicit Label Mapping */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold text-slate-100">Train In-Browser Neural Network</h1>
            <p className="text-xs text-slate-400">
              Streams only URL and label columns via PapaParse (ignoring extra HTML/DOM columns). Runs TensorFlow.js in a dedicated Web Worker.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <input
              ref={csvInputRef}
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleCsvSelected(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => csvInputRef.current?.click()}
              disabled={isParsingCsv || isTraining}
              className="inline-flex items-center gap-2 rounded-md bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50 transition-colors"
            >
              <FileUp className="h-3.5 w-3.5" />
              {isParsingCsv ? 'Parsing CSV...' : 'Upload Training CSV'}
            </button>
          </div>
        </div>

        {/* Reviewed Training Pool Bar */}
        {reviewedPool.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-slate-800 bg-[#0B1120] px-4 py-2.5 text-xs">
            <label className="inline-flex items-center gap-2 text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={includeReviewedPool}
                onChange={(e) => setIncludeReviewedPool(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-sky-500"
              />
              <Database className="h-3.5 w-3.5 text-sky-400" />
              <span>
                Include <strong className="font-mono tabular-nums">{reviewedPool.length}</strong> analyst-reviewed URLs from Triage (1 = Confirmed Phishing, 0 = Confirmed Safe)
              </span>
            </label>
            <button
              type="button"
              onClick={async () => {
                await clearReviewedTrainingPool();
                await onReviewedPoolUpdated();
              }}
              className="text-slate-500 hover:text-red-400"
            >
              Clear pool
            </button>
          </div>
        )}

        {errorBanner && (
          <div className="flex items-center gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-4 py-2.5 text-xs text-red-200">
            <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
            <span>{errorBanner}</span>
          </div>
        )}

        {/* CSV Column Picker, Explicit Label Mapping Radio Toggle & 5-Row Live Preview */}
        {dataset && (
          <div className="space-y-4 border-t border-slate-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
                <span className="font-semibold text-slate-100">{dataset.fileName}</span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="font-mono tabular-nums">{dataset.rows.length.toLocaleString()} usable rows</span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="font-mono tabular-nums">{dataset.totalColumns} CSV columns</span>
                {dataset.isPhiUsiilSchema && (
                  <>
                    <span aria-hidden="true" className="text-slate-600">·</span>
                    <span className="text-sky-300 font-medium">
                      PhiUSIIL schema detected (defaulted to 1 = safe; ignoring {Math.max(0, dataset.totalColumns - 2)} extra columns)
                    </span>
                  </>
                )}
              </div>

              {sourceFile && (
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <label className="flex items-center gap-1.5 text-slate-400">
                    URL col:
                    <select
                      value={dataset.detectedUrlColumn}
                      onChange={(e) =>
                        void handleCsvSelected(sourceFile, {
                          urlColumn: e.target.value,
                          labelColumn: dataset.detectedLabelColumn,
                        })
                      }
                      className="rounded border border-slate-700 bg-[#0B1120] px-2 py-1 font-mono text-xs text-slate-200"
                    >
                      {dataset.headers.map((h) => (
                        <option key={h} value={h}>
                          {h}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex items-center gap-1.5 text-slate-400">
                    Label col:
                    <select
                      value={dataset.detectedLabelColumn}
                      onChange={(e) =>
                        void handleCsvSelected(sourceFile, {
                          urlColumn: dataset.detectedUrlColumn,
                          labelColumn: e.target.value,
                        })
                      }
                      className="rounded border border-slate-700 bg-[#0B1120] px-2 py-1 font-mono text-xs text-slate-200"
                    >
                      {dataset.headers.map((h) => (
                        <option key={h} value={h}>
                          {h}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              )}
            </div>

            {/* Required Explicit Label Mapping Selector */}
            <div className="rounded-md border border-slate-800 bg-[#0B1120] p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-100">
                  Confirm Label Mapping (required — no silent auto-inversion)
                </span>
                <span className="text-[11px] text-slate-400">
                  Verify the 5-row preview below before training
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-6 text-xs">
                <label className="inline-flex items-center gap-2 cursor-pointer text-slate-200">
                  <input
                    type="radio"
                    name="labelMapping"
                    checked={labelMapping === 'one_is_phishing'}
                    onChange={() => setLabelMapping('one_is_phishing')}
                    className="h-3.5 w-3.5 text-sky-500"
                  />
                  <span>
                    <strong className="font-mono text-slate-100">1 = phishing</strong> (0 = safe) — standard starter &amp; retraining files
                  </span>
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer text-slate-200">
                  <input
                    type="radio"
                    name="labelMapping"
                    checked={labelMapping === 'one_is_safe'}
                    onChange={() => setLabelMapping('one_is_safe')}
                    className="h-3.5 w-3.5 text-sky-500"
                  />
                  <span>
                    <strong className="font-mono text-slate-100">1 = safe</strong> (0 = phishing) — raw PhiUSIIL UCI CSV
                  </span>
                </label>
              </div>

              {/* 5-Row Live Preview Table */}
              <div className="overflow-x-auto rounded border border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0F172A] text-slate-400">
                      <th className="px-3 py-2 font-medium">URL (preview)</th>
                      <th className="px-3 py-2 font-medium">Raw Label</th>
                      <th className="px-3 py-2 font-medium">Mapped Class</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {previewRows.map((row, idx) => (
                      <tr key={idx}>
                        <td className="max-w-[520px] truncate px-3 py-1.5 font-mono text-slate-200">
                          {row.url}
                        </td>
                        <td className="px-3 py-1.5 font-mono text-slate-400">{row.rawLabel}</td>
                        <td className="px-3 py-1.5 font-medium">
                          {row.mappedClass === 'Phishing' ? (
                            <span className="text-red-400">Phishing (1)</span>
                          ) : (
                            <span className="text-emerald-400">Safe (0)</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* Dataset Health & Structural Bias Warnings */}
        {health && (
          <div className="space-y-3 border-t border-slate-800 pt-4">
            <h2 className="text-xs font-semibold text-slate-200">
              Dataset Health &amp; Structural Shortcut Audit
            </h2>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3 space-y-1">
                <div className="text-slate-400">Class Balance</div>
                <div className="font-mono tabular-nums text-sm font-semibold text-slate-100">
                  {(health.phishingRatio * 100).toFixed(1)}% Phishing /{' '}
                  {((1 - health.phishingRatio) * 100).toFixed(1)}% Safe
                </div>
                <div className="font-mono tabular-nums text-[11px] text-slate-400">
                  {health.phishingCount.toLocaleString()} phishing · {health.safeCount.toLocaleString()} safe
                </div>
              </div>

              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3 space-y-1">
                <div className="text-slate-400">Phishing Lexical Profile</div>
                <div className="font-mono tabular-nums text-slate-200">
                  Avg len {health.phishingStats.avgUrlLength.toFixed(1)} · Depth{' '}
                  {health.phishingStats.avgPathDepth.toFixed(2)}
                </div>
                <div className="font-mono tabular-nums text-[11px] text-slate-400">
                  Bare homepages (path === &quot;&quot;):{' '}
                  {health.phishingStats.bareHomepagePercent.toFixed(1)}% · Leading &quot;www.&quot;:{' '}
                  {health.phishingStats.leadingWwwPercent.toFixed(1)}%
                </div>
              </div>

              <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3 space-y-1">
                <div className="text-slate-400">Safe Lexical Profile</div>
                <div className="font-mono tabular-nums text-slate-200">
                  Avg len {health.safeStats.avgUrlLength.toFixed(1)} · Depth{' '}
                  {health.safeStats.avgPathDepth.toFixed(2)}
                </div>
                <div className="font-mono tabular-nums text-[11px] text-slate-400">
                  Bare homepages (path === &quot;&quot;):{' '}
                  {health.safeStats.bareHomepagePercent.toFixed(1)}% · Leading &quot;www.&quot;:{' '}
                  {health.safeStats.leadingWwwPercent.toFixed(1)}%
                </div>
              </div>
            </div>

            {health.isImbalanced && (
              <div className="flex items-start gap-2.5 rounded-md border border-amber-500/30 bg-amber-950/25 px-4 py-2.5 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 text-amber-400 shrink-0" />
                <span>
                  <strong>Class imbalance warning:</strong> Phishing ratio is{' '}
                  <span className="font-mono">{(health.phishingRatio * 100).toFixed(1)}%</span>{' '}
                  (outside 35%–65%). Balanced class weights (<span className="font-mono">total / (2 × classCount)</span>) will be applied automatically during training.
                </span>
              </div>
            )}

            {health.hasWwwShortcutRisk && (
              <div className="flex items-start gap-2.5 rounded-md border border-amber-500/30 bg-amber-950/25 px-4 py-2.5 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 text-amber-400 shrink-0" />
                <span>
                  <strong>Leading &quot;www.&quot; shortcut skew detected:</strong>{' '}
                  <span className="font-mono">{health.safeStats.leadingWwwPercent.toFixed(1)}%</span>{' '}
                  of Safe hosts start with <span className="font-mono">www.</span> vs.{' '}
                  <span className="font-mono">{health.phishingStats.leadingWwwPercent.toFixed(1)}%</span>{' '}
                  of Phishing hosts ({health.wwwDiffPercentagePoints.toFixed(1)} percentage-point gap, above 30 pp). Normalization automatically strips a single leading <span className="font-mono">www.</span> before feature extraction so the model cannot rely on this shortcut.
                </span>
              </div>
            )}

            {health.hasBareHomepageShortcutRisk && (
              <div className="flex items-start gap-2.5 rounded-md border border-amber-500/30 bg-amber-950/25 px-4 py-2.5 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 text-amber-400 shrink-0" />
                <span>
                  <strong>Bare-homepage dataset skew warning (&gt;90% threshold):</strong>{' '}
                  <span className="font-mono">{health.safeStats.bareHomepagePercent.toFixed(1)}%</span>{' '}
                  of Safe URLs (avg path depth{' '}
                  <span className="font-mono">{health.safeStats.avgPathDepth.toFixed(2)}</span>) and{' '}
                  <span className="font-mono">{health.phishingStats.bareHomepagePercent.toFixed(1)}%</span>{' '}
                  of Phishing URLs (avg path depth{' '}
                  <span className="font-mono">{health.phishingStats.avgPathDepth.toFixed(2)}</span>) are bare homepages. Because at least one class exceeds 90% bare homepages, the model lacks path/query diversity and may bias scores on URLs with paths toward phishing.
                </span>
              </div>
            )}
          </div>
        )}

        {/* Training Controls */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-t border-slate-800 pt-4">
          <div className="flex flex-wrap items-end gap-4">
            <label className="space-y-1 text-xs text-slate-400">
              <span className="block">Model Name</span>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="w-60 rounded-md border border-slate-700 bg-[#0B1120] px-3 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
              />
            </label>
            <label className="space-y-1 text-xs text-slate-400">
              <span className="block">Random Seed (70/15/15 split &amp; weights)</span>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 42)}
                className="w-32 rounded-md border border-slate-700 bg-[#0B1120] px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
              />
            </label>
            <label className="space-y-1 text-xs text-slate-400">
              <span className="block">Max Epochs (patience = 5)</span>
              <input
                type="number"
                min={5}
                max={100}
                value={maxEpochs}
                onChange={(e) => setMaxEpochs(Math.max(5, Math.min(100, Number(e.target.value) || 30)))}
                className="w-24 rounded-md border border-slate-700 bg-[#0B1120] px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
              />
            </label>
          </div>

          <div className="flex items-center gap-2">
            {isTraining ? (
              <button
                type="button"
                onClick={handleStopTraining}
                className="inline-flex items-center gap-2 rounded-md bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400 transition-colors"
              >
                <Square className="h-3.5 w-3.5" />
                Stop Training (keep best weights)
              </button>
            ) : (
              <button
                type="button"
                disabled={combinedMappedRows.length < 30}
                onClick={() => void handleStartTraining()}
                className="inline-flex items-center gap-2 rounded-md bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40 transition-colors"
              >
                <Play className="h-3.5 w-3.5" />
                Train Primary Model ({combinedMappedRows.length.toLocaleString()} rows)
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Live Worker Training Charts & Console */}
      {(isTraining || epochLogs.length > 0 || trainingLogs.length > 0) && (
        <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Web Worker Training Telemetry
              </h2>
              <p className="text-xs text-slate-400 font-mono tabular-nums">
                Architecture: Input([{FEATURE_DEFINITIONS.length}], log1p counts) → Dense(32, relu, L2=0.001) → Dropout(0.2) → Dense(16, relu, L2=0.001) → Dense(1, sigmoid) · Adam lr=0.001 · Seed {seed}
              </p>
            </div>
            {latestEpoch && (
              <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums text-slate-300">
                <span>
                  Epoch {latestEpoch.epoch} / {latestEpoch.maxEpochs}
                </span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span>Elapsed {(latestEpoch.elapsedMs / 1000).toFixed(1)}s</span>
                <span aria-hidden="true" className="text-slate-600">·</span>
                <span className="text-sky-300">
                  Best val_loss {latestEpoch.bestValLoss.toFixed(4)}
                </span>
              </div>
            )}
          </div>

          {epochLogs.length > 0 && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="h-56 rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <div className="mb-2 text-xs font-medium text-slate-300">Binary Cross-Entropy Loss</div>
                <ResponsiveContainer width="100%" height="88%">
                  <LineChart data={epochLogs}>
                    <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" stroke="#64748B" fontSize={11} />
                    <YAxis stroke="#64748B" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line
                      type="monotone"
                      dataKey="loss"
                      name="Train Loss"
                      stroke="#38BDF8"
                      dot={false}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="valLoss"
                      name="Val Loss"
                      stroke="#F59E0B"
                      dot={false}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="h-56 rounded-md border border-slate-800 bg-[#0B1120] p-3">
                <div className="mb-2 text-xs font-medium text-slate-300">Classification Accuracy</div>
                <ResponsiveContainer width="100%" height="88%">
                  <LineChart data={epochLogs}>
                    <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" stroke="#64748B" fontSize={11} />
                    <YAxis domain={[0, 1]} stroke="#64748B" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line
                      type="monotone"
                      dataKey="acc"
                      name="Train Acc"
                      stroke="#34D399"
                      dot={false}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="valAcc"
                      name="Val Acc"
                      stroke="#A78BFA"
                      dot={false}
                      strokeWidth={2}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {trainingLogs.length > 0 && (
            <div className="max-h-36 overflow-y-auto rounded-md border border-slate-800 bg-[#0B1120] p-3 font-mono text-[11px] leading-relaxed text-slate-300 space-y-1">
              {trainingLogs.map((line, i) => (
                <div key={i}>{line}</div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Section 2: Validation-Set Dual-Cutoff Threshold Auto-Tuner */}
      {tunerTargetModel && tuningReport && dualTradeoffTables && tunerAnchor && (
        <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Auto-Tune Thresholds from Validation Set
              </h2>
              <p className="text-xs text-slate-400">
                Jointly sweeps both cutoffs for{' '}
                <span className="text-slate-200 font-medium">{tunerTargetModel.name}</span>{' '}
                ({tuningReport.validationCount.toLocaleString()} validation URLs) to meet ~95% Phishing precision and ≥{Math.round(tuningReport.targetSafeNpv * 100)}% Not Flagged NPV with under {tuningReport.maxNeedsReviewPercent}% Needs Review.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex items-center gap-2 text-xs text-slate-300">
                <span
                  className="inline-flex cursor-help items-center gap-1 whitespace-nowrap"
                  title={NOT_FLAGGED_TOOLTIP}
                >
                  Target Not Flagged NPV (%)
                  <Info className="h-3 w-3 text-slate-400" aria-hidden="true" />
                </span>
                <input
                  type="number"
                  min={50}
                  max={99}
                  step={1}
                  value={targetSafeNpvPct}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    if (!Number.isNaN(parsed)) {
                      setTargetSafeNpvPct(Math.max(50, Math.min(99, Math.round(parsed))));
                    }
                  }}
                  aria-label="Target Not Flagged NPV percentage"
                  className="w-16 rounded-md border border-slate-700 bg-[#0B1120] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100 focus:border-sky-500 focus:outline-none"
                />
              </label>
              <button
                type="button"
                onClick={() => void handleApplyTunedThresholds(tuningReport.recommended)}
                className="inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 transition-colors whitespace-nowrap"
              >
                <Sliders className="h-3.5 w-3.5" />
                Save Recommended ({tuningReport.recommended.safeMax.toFixed(2)} /{' '}
                {tuningReport.recommended.phishingMin.toFixed(2)})
              </button>
            </div>
          </div>

          {/* Recommended Dual-Cutoff Summary */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
            <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3 space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span
                  className="inline-flex cursor-help items-center gap-1"
                  title={NOT_FLAGGED_TOOLTIP}
                >
                  Recommended Not Flagged Cutoff
                  <Info className="h-3 w-3 opacity-70" aria-hidden="true" />
                </span>
                <span className="font-mono text-emerald-400 font-semibold">
                  &lt; {tuningReport.recommended.safeMax.toFixed(2)}
                </span>
              </div>
              <div className="font-mono tabular-nums text-sm font-semibold text-slate-100">
                Not Flagged NPV {(tuningReport.recommendedCandidate.safeNegativePredictiveValue * 100).toFixed(1)}%
              </div>
              <div className="font-mono tabular-nums text-[11px] text-slate-400">
                Not Flagged Recall {(tuningReport.recommendedCandidate.safeRecall * 100).toFixed(1)}% · Missed (FN){' '}
                {tuningReport.recommendedCandidate.safeFalseNegatives}
              </div>
            </div>

            <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3 space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span>Recommended Phishing Cutoff</span>
                <span className="font-mono text-red-400 font-semibold">
                  &gt; {tuningReport.recommended.phishingMin.toFixed(2)}
                </span>
              </div>
              <div className="font-mono tabular-nums text-sm font-semibold text-slate-100">
                Precision {(tuningReport.recommendedCandidate.phishingPrecision * 100).toFixed(1)}%
              </div>
              <div className="font-mono tabular-nums text-[11px] text-slate-400">
                Recall {(tuningReport.recommendedCandidate.phishingRecall * 100).toFixed(1)}% · False Pos (FP){' '}
                {tuningReport.recommendedCandidate.phishingFalsePositives}
              </div>
            </div>

            <div className="rounded-md border border-slate-800 bg-[#0B1120] p-3 space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span>Recommended Needs Review Queue</span>
                <span
                  className={`font-medium ${
                    tuningReport.targetReachable ? 'text-emerald-400' : 'text-amber-400'
                  }`}
                >
                  {tuningReport.targetReachable ? 'Target reached (<20%)' : 'Best trade-off'}
                </span>
              </div>
              <div className="font-mono tabular-nums text-sm font-semibold text-amber-300">
                {tuningReport.recommendedCandidate.needsReviewCount} URLs (
                {tuningReport.recommendedCandidate.needsReviewPercent.toFixed(1)}%)
              </div>
              <div className="font-mono tabular-nums text-[11px] text-slate-400">
                Active saved: &lt;{tunerAnchor.safeMax.toFixed(2)} / &gt;{tunerAnchor.phishingMin.toFixed(2)}
                {activeAnchorEval
                  ? ` (${activeAnchorEval.needsReviewCount} in review)`
                  : ''}
              </div>
            </div>
          </div>

          {!tuningReport.targetReachable && (
            <div className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-950/25 px-3.5 py-2 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 text-amber-400 shrink-0" />
              <span>
                Target not reachable with this model. Showing best available trade-off (Not Flagged NPV{' '}
                <span className="font-mono">
                  {(tuningReport.recommendedCandidate.safeNegativePredictiveValue * 100).toFixed(1)}%
                </span>
                , Phishing precision{' '}
                <span className="font-mono">
                  {(tuningReport.recommendedCandidate.phishingPrecision * 100).toFixed(1)}%
                </span>
                , Needs Review{' '}
                <span className="font-mono">
                  {tuningReport.recommendedCandidate.needsReviewPercent.toFixed(1)}%
                </span>
                ).
              </span>
            </div>
          )}

          {tunerSavedMsg && (
            <div className="flex items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-950/20 px-3.5 py-2 text-xs text-emerald-200">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
              <span>{tunerSavedMsg}</span>
            </div>
          )}

          {/* Dual Trade-off Tables: Not Flagged Cutoff (left) & Phishing Cutoff (right) */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            {/* Table 1: Not Flagged Cutoff Trade-off */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <h3
                  className="inline-flex cursor-help items-center gap-1 font-semibold text-slate-200"
                  title={NOT_FLAGGED_TOOLTIP}
                >
                  Not Flagged Cutoff Trade-off (target ≥{Math.round(tuningReport.targetSafeNpv * 100)}% NPV)
                  <Info className="h-3 w-3 text-slate-400" aria-hidden="true" />
                </h3>
                <span className="font-mono text-[11px] text-slate-400">
                  holding Phishing &gt; {tunerAnchor.phishingMin.toFixed(2)}
                </span>
              </div>
              <div className="overflow-x-auto rounded-md border border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                      <th className="px-3 py-2 font-medium">Not Flagged &lt;</th>
                      <th className="px-3 py-2 text-right font-medium">NPV</th>
                      <th className="px-3 py-2 text-right font-medium">Recall</th>
                      <th className="px-3 py-2 text-right font-medium">Missed (FN)</th>
                      <th className="px-3 py-2 text-right font-medium">Needs Review</th>
                      <th className="px-3 py-2 text-right font-medium">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 bg-[#0F172A]">
                    {dualTradeoffTables.safeCandidates.map((c) => {
                      const isRec = c.safeMax === tuningReport.recommended.safeMax;
                      const isSaved = c.safeMax === tunerAnchor.safeMax;
                      const meetsNpv =
                        c.safeCount > 0 &&
                        c.safeNegativePredictiveValue >= tuningReport.targetSafeNpv;
                      return (
                        <tr
                          key={`safe-${c.safeMax}`}
                          className={isRec ? 'bg-sky-950/25' : isSaved ? 'bg-slate-800/35' : ''}
                        >
                          <td className="px-3 py-2 font-mono tabular-nums text-emerald-400 whitespace-nowrap">
                            {c.safeMax.toFixed(2)}
                            {isRec && (
                              <span className="ml-1.5 font-sans text-[10px] font-semibold text-sky-300">
                                Rec
                              </span>
                            )}
                          </td>
                          <td
                            className={`px-3 py-2 text-right font-mono tabular-nums ${
                              meetsNpv ? 'text-emerald-300 font-semibold' : 'text-slate-300'
                            }`}
                          >
                            {(c.safeNegativePredictiveValue * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-300">
                            {(c.safeRecall * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-400">
                            {c.safeFalseNegatives}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-amber-300 whitespace-nowrap">
                            {c.needsReviewCount} ({c.needsReviewPercent.toFixed(1)}%)
                          </td>
                          <td className="px-3 py-2 text-right">
                            <button
                              type="button"
                              onClick={() =>
                                void handleApplyTunedThresholds({
                                  safeMax: c.safeMax,
                                  phishingMin: tunerAnchor.phishingMin,
                                })
                              }
                              className="text-xs font-medium text-sky-400 hover:text-sky-300"
                            >
                              {isSaved ? 'Saved' : 'Apply'}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Table 2: Phishing Cutoff Trade-off */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <h3 className="font-semibold text-slate-200">
                  Phishing Cutoff Trade-off (target ≥95% Precision)
                </h3>
                <span className="font-mono text-[11px] text-slate-400">
                  holding Not Flagged &lt; {tunerAnchor.safeMax.toFixed(2)}
                </span>
              </div>
              <div className="overflow-x-auto rounded-md border border-slate-800">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                      <th className="px-3 py-2 font-medium">Phishing &gt;</th>
                      <th className="px-3 py-2 text-right font-medium">Precision</th>
                      <th className="px-3 py-2 text-right font-medium">Recall</th>
                      <th className="px-3 py-2 text-right font-medium">False Pos (FP)</th>
                      <th className="px-3 py-2 text-right font-medium">Needs Review</th>
                      <th className="px-3 py-2 text-right font-medium">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 bg-[#0F172A]">
                    {dualTradeoffTables.phishingCandidates.map((c) => {
                      const isRec = c.phishingMin === tuningReport.recommended.phishingMin;
                      const isSaved = c.phishingMin === tunerAnchor.phishingMin;
                      const meetsPrec = c.phishingCount > 0 && c.phishingPrecision >= 0.95;
                      return (
                        <tr
                          key={`phish-${c.phishingMin}`}
                          className={isRec ? 'bg-sky-950/25' : isSaved ? 'bg-slate-800/35' : ''}
                        >
                          <td className="px-3 py-2 font-mono tabular-nums text-red-400 whitespace-nowrap">
                            {c.phishingMin.toFixed(2)}
                            {isRec && (
                              <span className="ml-1.5 font-sans text-[10px] font-semibold text-sky-300">
                                Rec
                              </span>
                            )}
                          </td>
                          <td
                            className={`px-3 py-2 text-right font-mono tabular-nums ${
                              meetsPrec ? 'text-sky-300 font-semibold' : 'text-slate-300'
                            }`}
                          >
                            {(c.phishingPrecision * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-300">
                            {(c.phishingRecall * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-400">
                            {c.phishingFalsePositives}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-amber-300 whitespace-nowrap">
                            {c.needsReviewCount} ({c.needsReviewPercent.toFixed(1)}%)
                          </td>
                          <td className="px-3 py-2 text-right">
                            <button
                              type="button"
                              onClick={() =>
                                void handleApplyTunedThresholds({
                                  safeMax: tunerAnchor.safeMax,
                                  phishingMin: c.phishingMin,
                                })
                              }
                              className="text-xs font-medium text-sky-400 hover:text-sky-300"
                            >
                              {isSaved ? 'Saved' : 'Apply'}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Section 3: Saved Models Registry, Switcher, Export & Version-Gated Import */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Saved Model Registry (IndexedDB · featureVersion {FEATURE_VERSION})
            </h2>
            <p className="text-xs text-slate-400">
              Switch between trained models or export/import single-file JSON bundles containing weights, scaler, config, thresholds, seed, and test metrics.
            </p>
          </div>
          <div>
            <input
              ref={bundleInputRef}
              type="file"
              accept=".json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleImportModelBundle(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => bundleInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
            >
              <Upload className="h-3.5 w-3.5" />
              Import Model (.json)
            </button>
          </div>
        </div>

        {importNotice && (
          <div
            className={`rounded-md border px-4 py-2.5 text-xs ${
              importNotice.type === 'ok'
                ? 'border-emerald-500/30 bg-emerald-950/20 text-emerald-200'
                : 'border-red-500/30 bg-red-950/30 text-red-200'
            }`}
          >
            {importNotice.text}
          </div>
        )}

        {models.length === 0 ? (
          <p className="text-xs text-slate-400">
            No saved models yet. Upload a CSV above to train your first model.
          </p>
        ) : (
          <div className="overflow-x-auto rounded-md border border-slate-800">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0B1120] text-slate-400">
                  <th className="px-3 py-2 font-medium">Model</th>
                  <th className="px-3 py-2 font-medium">Dataset &amp; Seed</th>
                  <th className="px-3 py-2 text-right font-medium">Test Acc</th>
                  <th className="px-3 py-2 text-right font-medium">Test Prec</th>
                  <th className="px-3 py-2 text-right font-medium">Test Rec</th>
                  <th className="px-3 py-2 text-right font-medium">Test F1</th>
                  <th className="px-3 py-2 text-right font-medium">Thresholds</th>
                  <th className="px-3 py-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {models.map((m) => {
                  const isActive = activeModel?.id === m.id;
                  const isCompatible = m.featureVersion === FEATURE_VERSION;
                  return (
                    <tr
                      key={m.id}
                      className={
                        !isCompatible
                          ? 'bg-red-950/15 opacity-75'
                          : isActive
                            ? 'bg-sky-950/20'
                            : 'hover:bg-slate-800/30'
                      }
                    >
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-slate-100">{m.name}</span>
                          {isActive && isCompatible && (
                            <span className="text-[11px] font-semibold text-sky-400">Active</span>
                          )}
                          {m.isDemo && (
                            <span className="text-[11px] font-medium text-amber-400">Demo</span>
                          )}
                          {!isCompatible && (
                            <span className="text-[11px] font-semibold text-red-400">
                              Incompatible (v{m.featureVersion} — retrain required)
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {new Date(m.createdAt).toLocaleString()} · {m.featureNames.length} features · v
                          {m.featureVersion}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-slate-300">
                        <div className="max-w-[200px] truncate" title={m.datasetSummary.sourceName}>
                          {m.datasetSummary.sourceName}
                        </div>
                        <div className="font-mono text-[11px] text-slate-500 tabular-nums">
                          {m.datasetSummary.totalRows.toLocaleString()} rows · seed {m.seed}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(m.testMetrics.accuracy * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(m.testMetrics.precision * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200">
                        {(m.testMetrics.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-sky-300">
                        {(m.testMetrics.f1 * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-400">
                        &lt;{m.thresholds.safeMax.toFixed(2)} / &gt;{m.thresholds.phishingMin.toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-2">
                          {!isActive && isCompatible && (
                            <button
                              type="button"
                              onClick={() => void onSelectActiveModel(m.id)}
                              className="text-sky-400 hover:text-sky-300 font-medium"
                            >
                              Activate
                            </button>
                          )}
                          {isCompatible && (
                            <button
                              type="button"
                              onClick={() => setTunerModelId(m.id)}
                              className="text-slate-300 hover:text-white"
                              title="Tune thresholds on validation set"
                            >
                              Tune
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => handleExportModel(m)}
                            className="text-slate-400 hover:text-sky-300"
                            title="Export model JSON"
                          >
                            <Download className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleDeleteModel(m.id)}
                            className="text-slate-500 hover:text-red-400"
                            title="Delete model"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
