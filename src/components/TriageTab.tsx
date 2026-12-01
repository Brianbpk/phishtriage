import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Papa from 'papaparse';
import * as tf from '@tensorflow/tfjs';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Database,
  Download,
  FileUp,
  Info,
  Loader2,
  RotateCcw,
  Search,
  ShieldAlert,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type { FeatureConfig } from '../types/features';
import type { ModelBundle, ThresholdConfig } from '../types/model';
import { LogoMark } from './LogoMark';
import type {
  AnalystDecision,
  ExportFormat,
  ExportScope,
  ModelVerdict,
  ReviewedTrainingRecord,
  ScanRow,
  ScanSession,
} from '../types/triage';
import { parseAndClassifyInput } from '../core/urlParser';
import {
  extractFeatures,
  formatBrandRuleOverride,
  getFeatureDefinitions,
} from '../core/featureExtractor';
import {
  predictBatchProbabilities,
  reconstructModelFromBundle,
  runBatchedAblation,
} from '../core/ablation';
import { defangUrl } from '../core/defang';
import { buildExport, isRowDisagreement } from '../core/exportBuilder';
import { fetchExplanationsBatched, type ExplainRequestItem } from '../services/geminiClient';
import {
  addReviewedTrainingRecords,
  getAllSessions,
  saveSession,
} from '../storage/db';
import {
  NOT_FLAGGED_TOOLTIP,
  OOD_NOTE,
  RowDrawer,
  RuleOverrideBadge,
  VerdictIndicator,
} from './RowDrawer';
import type { AppTab } from './HeaderBar';

const MAX_SCAN_URLS = 5000;

type FilterMode = 'all' | 'needs_review' | 'phishing' | 'not_flagged' | 'reviewed' | 'disagreements';
type SortMode = 'default' | 'conf_desc' | 'conf_asc';

interface TriageTabProps {
  activeModel: ModelBundle | null;
  featureConfig: FeatureConfig;
  defaultThresholds: ThresholdConfig;
  bootstrappingDemo: boolean;
  onNavigate: (tab: AppTab) => void;
  onReviewedPoolUpdated: () => void;
}

function bucketVerdict(
  parsedCategory: ScanRow['parsed']['category'],
  prob: number | null,
  thresholds: ThresholdConfig
): ModelVerdict {
  if (parsedCategory === 'dangerous_scheme') return 'Dangerous Scheme';
  if (parsedCategory === 'invalid' || prob === null) return 'Invalid';
  if (prob > thresholds.phishingMin) return 'Phishing';
  if (prob < thresholds.safeMax) return 'Not Flagged';
  return 'Needs Review';
}

function resolveVerdictWithRules(
  parsedCategory: ScanRow['parsed']['category'],
  prob: number | null,
  thresholds: ThresholdConfig,
  featureByName: Record<string, number> | null | undefined,
  brandMatch: ScanRow['brandMatch'],
  brandRuleOverrideEnabled: boolean
): {
  modelVerdict: ModelVerdict;
  verdict: ModelVerdict;
  ruleOverride: string | null;
} {
  const modelVerdict = bucketVerdict(parsedCategory, prob, thresholds);
  if (parsedCategory !== 'web' || !brandRuleOverrideEnabled) {
    return { modelVerdict, verdict: modelVerdict, ruleOverride: null };
  }
  const ruleOverride = formatBrandRuleOverride(brandMatch, featureByName);
  if (ruleOverride) {
    return {
      modelVerdict,
      verdict: 'Phishing',
      ruleOverride,
    };
  }
  return { modelVerdict, verdict: modelVerdict, ruleOverride: null };
}

export function TriageTab({
  activeModel,
  featureConfig,
  defaultThresholds,
  bootstrappingDemo,
  onNavigate,
  onReviewedPoolUpdated,
}: TriageTabProps) {
  const [pasteInput, setPasteInput] = useState('');
  const [csvPickerState, setCsvPickerState] = useState<{
    fileName: string;
    headers: string[];
    selectedColumn: string;
    records: Array<Record<string, string>>;
  } | null>(null);

  const [session, setSession] = useState<ScanSession | null>(null);
  const [savedSessions, setSavedSessions] = useState<ScanSession[]>([]);
  const [thresholds, setThresholds] = useState<ThresholdConfig>(
    activeModel?.thresholds ?? defaultThresholds
  );
  const [autoExplainPhishing, setAutoExplainPhishing] = useState(false);

  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [sortMode, setSortMode] = useState<SortMode>('conf_desc');

  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [focusedRowId, setFocusedRowId] = useState<string | null>(null);
  const [expandedRowId, setExpandedRowId] = useState<string | null>(null);

  const [isScanning, setIsScanning] = useState(false);
  const [scanBanner, setScanBanner] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [trainingPoolNotice, setTrainingPoolNotice] = useState<string | null>(null);

  // Export panel state
  const [showExportPanel, setShowExportPanel] = useState(false);
  const [exportFormat, setExportFormat] = useState<ExportFormat>('csv');
  const [exportScope, setExportScope] = useState<ExportScope>('all');
  const [exportDefang, setExportDefang] = useState(true);

  const tfModelRef = useRef<tf.Sequential | null>(null);
  const tfModelIdRef = useRef<string | null>(null);
  const explainAbortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Sync thresholds when active model changes
  useEffect(() => {
    if (activeModel) {
      setThresholds(activeModel.thresholds);
    } else {
      setThresholds(defaultThresholds);
    }
  }, [activeModel, defaultThresholds]);

  // Reconstruct TF.js model cleanly when activeModel changes
  useEffect(() => {
    if (tfModelRef.current) {
      tfModelRef.current.dispose();
      tfModelRef.current = null;
      tfModelIdRef.current = null;
    }
    if (activeModel) {
      try {
        tfModelRef.current = reconstructModelFromBundle(activeModel);
        tfModelIdRef.current = activeModel.id;
      } catch (err) {
        console.error('Failed to reconstruct model:', err);
      }
    }
    return () => {
      if (tfModelRef.current) {
        tfModelRef.current.dispose();
        tfModelRef.current = null;
        tfModelIdRef.current = null;
      }
    };
  }, [activeModel]);

  const brandRuleOverrideEnabled = featureConfig.brandImpersonationRuleOverride ?? true;

  // Load persisted sessions from IndexedDB on mount (migrating legacy 'Safe' verdicts & populating modelVerdict/ruleOverride)
  useEffect(() => {
    let mounted = true;
    getAllSessions().then((sessions) => {
      if (!mounted) return;
      const migrated = sessions.map((s) => ({
        ...s,
        rows: s.rows.map((r) => {
          const normalizedLegacyModelVerdict =
            ((r.modelVerdict ?? r.verdict) as string) === 'Safe'
              ? ('Not Flagged' as const)
              : (r.modelVerdict ?? r.verdict);
          const resolved = resolveVerdictWithRules(
            r.parsed.category,
            r.probability,
            s.thresholds,
            r.featureByName,
            r.brandMatch,
            brandRuleOverrideEnabled
          );
          return {
            ...r,
            modelVerdict: r.probability !== null ? resolved.modelVerdict : normalizedLegacyModelVerdict,
            verdict: r.probability !== null ? resolved.verdict : normalizedLegacyModelVerdict,
            ruleOverride: r.probability !== null ? resolved.ruleOverride : null,
          };
        }),
      }));
      setSavedSessions(migrated);
      if (migrated.length > 0 && !session) {
        setSession(migrated[0]);
        setThresholds(migrated[0].thresholds);
      }
    });
    return () => {
      mounted = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Live-sync displayed verdicts whenever the Config brand-override toggle changes
  useEffect(() => {
    setSession((prev) => {
      if (!prev) return prev;
      let changed = false;
      const updatedRows = prev.rows.map((row) => {
        const resolved = resolveVerdictWithRules(
          row.parsed.category,
          row.probability,
          thresholds,
          row.featureByName,
          row.brandMatch,
          brandRuleOverrideEnabled
        );
        if (
          row.verdict !== resolved.verdict ||
          row.modelVerdict !== resolved.modelVerdict ||
          row.ruleOverride !== resolved.ruleOverride
        ) {
          changed = true;
          return {
            ...row,
            modelVerdict: resolved.modelVerdict,
            verdict: resolved.verdict,
            ruleOverride: resolved.ruleOverride,
          };
        }
        return row;
      });
      if (!changed) return prev;
      const updated: ScanSession = {
        ...prev,
        updatedAt: new Date().toISOString(),
        rows: updatedRows,
      };
      void saveSession(updated);
      return updated;
    });
  }, [brandRuleOverrideEnabled, thresholds]);

  // Persist session changes to IndexedDB
  const persistSession = useCallback(async (updated: ScanSession) => {
    await saveSession(updated);
    const all = await getAllSessions();
    setSavedSessions(all);
  }, []);

  // Trigger Gemini explanations for a batch of rows
  const triggerGeminiExplanations = useCallback(
    async (rowsToExplain: ScanRow[], modelId: string) => {
      const eligible = rowsToExplain.filter(
        (r) =>
          r.parsed.category === 'web' &&
          r.probability !== null &&
          r.ablation !== null &&
          (r.verdict === 'Phishing' || r.verdict === 'Needs Review' || r.verdict === 'Not Flagged')
      );
      if (eligible.length === 0) return;

      const items: ExplainRequestItem[] = eligible.map((r) => ({
        id: r.id,
        normalizedUrl: r.normalizedUrl,
        verdict: r.verdict as 'Phishing' | 'Needs Review' | 'Not Flagged',
        modelVerdict: (r.modelVerdict ?? r.verdict) as 'Phishing' | 'Needs Review' | 'Not Flagged',
        ruleOverride: r.ruleOverride ?? null,
        matchedBrand: r.brandMatch?.matchedBrand ?? null,
        confidence: r.probability!,
        isInternal: r.parsed.isInternal,
        isOutOfDistribution:
          r.parsed.isOutOfDistribution ??
          (r.parsed.pathname !== '' || r.parsed.queryParams.length > 0),
        isTruncated: r.parsed.isTruncated,
        topFeatures: r.ablation!.top3.map((f) => ({
          name: f.name,
          label: f.label,
          value: f.value,
          impact: f.impact,
        })),
      }));

      const controller = new AbortController();
      explainAbortRef.current = controller;

      await fetchExplanationsBatched(
        modelId,
        items,
        {
          onBatchPending: (ids) => {
            const idSet = new Set(ids);
            setSession((prev) => {
              if (!prev) return prev;
              return {
                ...prev,
                rows: prev.rows.map((r) =>
                  idSet.has(r.id) ? { ...r, explanationStatus: 'pending', explanationError: undefined } : r
                ),
              };
            });
          },
          onRetrying: (ids, attempt, delayMs) => {
            const idSet = new Set(ids);
            setSession((prev) => {
              if (!prev) return prev;
              return {
                ...prev,
                rows: prev.rows.map((r) =>
                  idSet.has(r.id)
                    ? {
                        ...r,
                        explanationStatus: 'pending',
                        explanationError: `Rate limited — retrying (${attempt}/3) in ${delayMs / 1000}s...`,
                      }
                    : r
                ),
              };
            });
          },
          onItemResolved: (id, explanation) => {
            setSession((prev) => {
              if (!prev) return prev;
              const next: ScanSession = {
                ...prev,
                updatedAt: new Date().toISOString(),
                rows: prev.rows.map((r) =>
                  r.id === id
                    ? { ...r, explanation, explanationStatus: 'ready', explanationError: undefined }
                    : r
                ),
              };
              void saveSession(next);
              return next;
            });
          },
          onBatchUnavailable: (ids, reason) => {
            const idSet = new Set(ids);
            setSession((prev) => {
              if (!prev) return prev;
              const next: ScanSession = {
                ...prev,
                updatedAt: new Date().toISOString(),
                rows: prev.rows.map((r) =>
                  idSet.has(r.id)
                    ? { ...r, explanationStatus: 'unavailable', explanationError: reason }
                    : r
                ),
              };
              void saveSession(next);
              return next;
            });
          },
        },
        controller.signal
      );
    },
    []
  );

  // Run full scan on lines
  const runScanOnUrls = useCallback(
    async (rawLines: string[]) => {
      if (!activeModel || !tfModelRef.current) return;

      explainAbortRef.current?.abort();
      setIsScanning(true);
      setScanBanner(null);
      setTrainingPoolNotice(null);

      try {
        const cleaned = rawLines.map((l) => l.trim()).filter(Boolean);
        if (cleaned.length === 0) {
          setScanBanner('Paste at least one URL or upload a .txt/.csv file to scan.');
          setIsScanning(false);
          return;
        }

        let truncatedByCap = false;
        const cappedInput = cleaned.length > MAX_SCAN_URLS ? cleaned.slice(0, MAX_SCAN_URLS) : cleaned;
        if (cleaned.length > MAX_SCAN_URLS) {
          truncatedByCap = true;
        }

        // Parse & deduplicate by normalizedUrl (or raw trimmed string for invalid/dangerous schemes)
        const dedupMap = new Map<
          string,
          { rawUrl: string; parsed: ReturnType<typeof parseAndClassifyInput>; duplicateCount: number }
        >();
        let duplicatesRemoved = 0;

        for (const rawUrl of cappedInput) {
          const parsed = parseAndClassifyInput(rawUrl);
          const dedupKey =
            parsed.category === 'web'
              ? parsed.normalizedUrl
              : `${parsed.category}::${rawUrl.trim().toLowerCase()}`;

          const existing = dedupMap.get(dedupKey);
          if (existing) {
            existing.duplicateCount += 1;
            duplicatesRemoved += 1;
          } else {
            dedupMap.set(dedupKey, { rawUrl, parsed, duplicateCount: 1 });
          }
        }

        const uniqueEntries = [...dedupMap.values()];
        const modelConfig: FeatureConfig = {
          ...(activeModel.featureConfig ?? featureConfig),
          brandTargets: featureConfig.brandTargets,
          brandImpersonationRuleOverride: featureConfig.brandImpersonationRuleOverride,
        };
        const featureDefs = getFeatureDefinitions(activeModel.includeProtocol);

        // Extract features for all valid web entries
        const webIndices: number[] = [];
        const rawFeatureMatrix: number[][] = [];
        const extractedByIndex = new Map<number, ReturnType<typeof extractFeatures>>();

        uniqueEntries.forEach((entry, idx) => {
          if (entry.parsed.category === 'web') {
            const fv = extractFeatures(entry.parsed, modelConfig, activeModel.includeProtocol);
            if (fv) {
              webIndices.push(idx);
              rawFeatureMatrix.push(fv.values);
              extractedByIndex.set(idx, fv);
            }
          }
        });

        // Batch predict probabilities in a single pass
        const probs = predictBatchProbabilities(
          tfModelRef.current,
          rawFeatureMatrix,
          activeModel.scaler
        );

        const probByIndex = new Map<number, number>();
        webIndices.forEach((entryIdx, i) => {
          probByIndex.set(entryIdx, probs[i] ?? 0);
        });

        // Build ScanRows & run batched ablation automatically for Phishing and Needs Review rows
        const rows: ScanRow[] = uniqueEntries.map((entry, idx) => {
          const fv = extractedByIndex.get(idx) ?? null;
          const prob = probByIndex.has(idx) ? probByIndex.get(idx)! : null;
          const { modelVerdict, verdict, ruleOverride } = resolveVerdictWithRules(
            entry.parsed.category,
            prob,
            thresholds,
            fv?.byName,
            fv?.brandMatch ?? null,
            brandRuleOverrideEnabled
          );

          let ablation = null;
          if (
            fv &&
            tfModelRef.current &&
            (verdict === 'Phishing' || verdict === 'Needs Review')
          ) {
            ablation = runBatchedAblation(
              tfModelRef.current,
              fv.values,
              activeModel.scaler,
              activeModel.includeProtocol,
              featureDefs
            );
          }

          return {
            id: `row_${Date.now()}_${idx}`,
            rawUrl: entry.rawUrl,
            normalizedUrl: entry.parsed.normalizedUrl,
            defangedUrl:
              entry.parsed.category === 'web'
                ? defangUrl(entry.parsed.displayUrl)
                : defangUrl(entry.rawUrl),
            parsed: entry.parsed,
            featureValues: fv ? fv.values : null,
            featureByName: fv ? fv.byName : null,
            probability: prob,
            modelVerdict,
            verdict,
            ruleOverride,
            brandMatch: fv?.brandMatch ?? null,
            ablation,
            explanation: null,
            explanationStatus: 'idle',
            review: { decision: null, note: '' },
            duplicateCount: entry.duplicateCount,
          };
        });

        const nowIso = new Date().toISOString();
        const newSession: ScanSession = {
          id: `session_${Date.now()}`,
          createdAt: nowIso,
          updatedAt: nowIso,
          modelId: activeModel.id,
          modelName: activeModel.name,
          thresholds: { ...thresholds },
          rawInputCount: cleaned.length,
          uniqueCount: rows.length,
          duplicatesRemoved,
          truncatedByCap,
          rows,
        };

        setSession(newSession);
        setSelectedIds(new Set());
        setExpandedRowId(null);
        setFocusedRowId(rows[0]?.id ?? null);
        await persistSession(newSession);

        const capMsg = truncatedByCap
          ? ` Input exceeded the ${MAX_SCAN_URLS.toLocaleString()}-URL single-scan cap and was truncated to the first ${MAX_SCAN_URLS.toLocaleString()} entries.`
          : '';
        setScanBanner(
          `${rows.length.toLocaleString()} unique URL${rows.length === 1 ? '' : 's'}, ${duplicatesRemoved.toLocaleString()} duplicate${duplicatesRemoved === 1 ? '' : 's'} removed.${capMsg}`
        );

        // Auto-queue Gemini explanations: Needs Review rows always, Phishing rows only if toggle is ON
        const autoRows = rows.filter(
          (r) =>
            r.verdict === 'Needs Review' ||
            (autoExplainPhishing && r.verdict === 'Phishing')
        );
        if (autoRows.length > 0) {
          void triggerGeminiExplanations(autoRows, activeModel.id);
        }
      } finally {
        setIsScanning(false);
      }
    },
    [
      activeModel,
      autoExplainPhishing,
      brandRuleOverrideEnabled,
      featureConfig,
      persistSession,
      thresholds,
      triggerGeminiExplanations,
    ]
  );

  // Live re-bucketing when thresholds change (zero re-inference!)
  const handleThresholdChange = useCallback(
    (next: ThresholdConfig) => {
      const clamped: ThresholdConfig = {
        safeMax: Math.max(0.05, Math.min(next.safeMax, next.phishingMin - 0.05)),
        phishingMin: Math.min(0.98, Math.max(next.phishingMin, next.safeMax + 0.05)),
      };
      setThresholds(clamped);

      setSession((prev) => {
        if (!prev) return prev;
        const featureDefs = activeModel ? getFeatureDefinitions(activeModel.includeProtocol) : undefined;
        const updatedRows = prev.rows.map((row) => {
          const { modelVerdict, verdict: newVerdict, ruleOverride } = resolveVerdictWithRules(
            row.parsed.category,
            row.probability,
            clamped,
            row.featureByName,
            row.brandMatch,
            brandRuleOverrideEnabled
          );
          let ablation = row.ablation;
          // If row newly entered Phishing or Needs Review and lacks ablation, compute on the fly
          if (
            !ablation &&
            row.featureValues &&
            activeModel &&
            tfModelRef.current &&
            (newVerdict === 'Phishing' || newVerdict === 'Needs Review')
          ) {
            ablation = runBatchedAblation(
              tfModelRef.current,
              row.featureValues,
              activeModel.scaler,
              activeModel.includeProtocol,
              featureDefs
            );
          }
          return { ...row, modelVerdict, verdict: newVerdict, ruleOverride, ablation };
        });
        const updated: ScanSession = {
          ...prev,
          thresholds: clamped,
          updatedAt: new Date().toISOString(),
          rows: updatedRows,
        };
        void saveSession(updated);
        return updated;
      });
    },
    [activeModel, brandRuleOverrideEnabled]
  );

  // File upload (.txt or .csv with column picker)
  const handleFileUpload = (file: File) => {
    const lower = file.name.toLowerCase();
    if (lower.endsWith('.csv')) {
      Papa.parse<Record<string, string>>(file, {
        header: true,
        skipEmptyLines: true,
        complete: (res) => {
          const headers = (res.meta.fields ?? []).filter(Boolean);
          if (headers.length === 0) {
            setScanBanner('Uploaded CSV has no header columns.');
            return;
          }
          const urlCol =
            headers.find((h) => h.trim().toLowerCase() === 'url') ??
            headers.find((h) => h.trim().toLowerCase().includes('url')) ??
            headers[0];
          setCsvPickerState({
            fileName: file.name,
            headers,
            selectedColumn: urlCol,
            records: res.data,
          });
        },
        error: (err) => {
          setScanBanner(`CSV parse error: ${err.message}`);
        },
      });
    } else {
      const reader = new FileReader();
      reader.onload = () => {
        const text = typeof reader.result === 'string' ? reader.result : '';
        setPasteInput(text);
        setCsvPickerState(null);
      };
      reader.readAsText(file);
    }
  };

  const handleConfirmCsvScan = () => {
    if (!csvPickerState) return;
    const urls = csvPickerState.records
      .map((rec) => String(rec[csvPickerState.selectedColumn] ?? '').trim())
      .filter(Boolean);
    setPasteInput(urls.slice(0, 500).join('\n') + (urls.length > 500 ? `\n# ... (${urls.length.toLocaleString()} total URLs loaded from ${csvPickerState.fileName})` : ''));
    setCsvPickerState(null);
    void runScanOnUrls(urls);
  };

  // On-demand ablation when expanding a Safe row
  const handleEnsureAblation = useCallback(
    (row: ScanRow): ScanRow => {
      if (row.ablation || !row.featureValues || !activeModel || !tfModelRef.current) {
        return row;
      }
      const featureDefs = getFeatureDefinitions(activeModel.includeProtocol);
      const ablation = runBatchedAblation(
        tfModelRef.current,
        row.featureValues,
        activeModel.scaler,
        activeModel.includeProtocol,
        featureDefs
      );
      const updatedRow: ScanRow = { ...row, ablation };
      setSession((prev) => {
        if (!prev) return prev;
        const next: ScanSession = {
          ...prev,
          updatedAt: new Date().toISOString(),
          rows: prev.rows.map((r) => (r.id === row.id ? updatedRow : r)),
        };
        void saveSession(next);
        return next;
      });
      return updatedRow;
    },
    [activeModel]
  );

  const handleToggleExpand = useCallback(
    (row: ScanRow) => {
      setFocusedRowId(row.id);
      if (expandedRowId === row.id) {
        setExpandedRowId(null);
      } else {
        setExpandedRowId(row.id);
        if (!row.ablation && row.parsed.category === 'web') {
          handleEnsureAblation(row);
        }
      }
    },
    [expandedRowId, handleEnsureAblation]
  );

  const handleRequestExplainSingle = useCallback(
    (row: ScanRow) => {
      if (!activeModel) return;
      const ensured = row.ablation ? row : handleEnsureAblation(row);
      void triggerGeminiExplanations([ensured], activeModel.id);
    },
    [activeModel, handleEnsureAblation, triggerGeminiExplanations]
  );

  // Analyst decision & note mutations (never overwrite model verdict/score)
  const handleSetDecision = useCallback((rowId: string, decision: AnalystDecision) => {
    setSession((prev) => {
      if (!prev) return prev;
      const next: ScanSession = {
        ...prev,
        updatedAt: new Date().toISOString(),
        rows: prev.rows.map((r) =>
          r.id === rowId
            ? {
                ...r,
                review: {
                  ...r.review,
                  decision,
                  updatedAt: new Date().toISOString(),
                },
              }
            : r
        ),
      };
      void saveSession(next);
      return next;
    });
  }, []);

  const handleSetNote = useCallback((rowId: string, note: string) => {
    setSession((prev) => {
      if (!prev) return prev;
      const next: ScanSession = {
        ...prev,
        updatedAt: new Date().toISOString(),
        rows: prev.rows.map((r) =>
          r.id === rowId
            ? {
                ...r,
                review: {
                  ...r.review,
                  note,
                  updatedAt: new Date().toISOString(),
                },
              }
            : r
        ),
      };
      void saveSession(next);
      return next;
    });
  }, []);

  const handleBulkDecision = (decision: AnalystDecision) => {
    if (selectedIds.size === 0) return;
    setSession((prev) => {
      if (!prev) return prev;
      const next: ScanSession = {
        ...prev,
        updatedAt: new Date().toISOString(),
        rows: prev.rows.map((r) =>
          selectedIds.has(r.id)
            ? {
                ...r,
                review: { ...r.review, decision, updatedAt: new Date().toISOString() },
              }
            : r
        ),
      };
      void saveSession(next);
      return next;
    });
    setSelectedIds(new Set());
  };

  // Add reviewed URLs to IndexedDB training pool
  const handleAddReviewedToTraining = async () => {
    if (!session) return;
    const reviewed = session.rows.filter(
      (r) => r.parsed.category === 'web' && r.review.decision !== null
    );
    if (reviewed.length === 0) {
      setTrainingPoolNotice('No reviewed web URLs in this session yet.');
      return;
    }

    const records: ReviewedTrainingRecord[] = reviewed.map((r) => ({
      normalizedUrl: r.normalizedUrl,
      rawUrl: r.rawUrl,
      label: r.review.decision === 'confirmed_phishing' ? 1 : 0,
      addedAt: new Date().toISOString(),
      note: r.review.note || undefined,
    }));

    const totalInPool = await addReviewedTrainingRecords(records);
    onReviewedPoolUpdated();
    setTrainingPoolNotice(
      `Added ${records.length} reviewed URL${records.length === 1 ? '' : 's'} to the training pool (${totalInPool} total ready in Train & Models).`
    );
  };

  // Export download
  const handleDownloadExport = () => {
    if (!session) return;
    const built = buildExport(
      session,
      {
        format: exportFormat,
        scope: exportScope,
        defangUrls: exportFormat === 'blocklist' ? false : exportDefang,
      },
      activeModel
    );
    const blob = new Blob([built.content], { type: built.mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = built.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Derived metrics & filtered/sorted rows
  const stats = useMemo(() => {
    const rows = session?.rows ?? [];
    let phishing = 0;
    let needsReview = 0;
    let needsReviewReviewed = 0;
    let notFlagged = 0;
    let nonWeb = 0;
    let reviewed = 0;
    let disagreements = 0;

    for (const r of rows) {
      if (r.verdict === 'Phishing') phishing++;
      else if (r.verdict === 'Needs Review') {
        needsReview++;
        if (r.review.decision !== null) needsReviewReviewed++;
      } else if (r.verdict === 'Not Flagged') notFlagged++;
      else nonWeb++;

      if (r.review.decision !== null) reviewed++;
      if (isRowDisagreement(r)) disagreements++;
    }

    return {
      total: rows.length,
      phishing,
      needsReview,
      needsReviewReviewed,
      notFlagged,
      nonWeb,
      reviewed,
      disagreements,
    };
  }, [session]);

  const visibleRows = useMemo(() => {
    const rows = session?.rows ?? [];
    const q = searchQuery.trim().toLowerCase();

    const filtered = rows.filter((r) => {
      if (filterMode === 'needs_review' && r.verdict !== 'Needs Review') return false;
      if (filterMode === 'phishing' && r.verdict !== 'Phishing') return false;
      if (filterMode === 'not_flagged' && r.verdict !== 'Not Flagged') return false;
      if (filterMode === 'reviewed' && r.review.decision === null) return false;
      if (filterMode === 'disagreements' && !isRowDisagreement(r)) return false;

      if (q) {
        const hay = `${r.rawUrl} ${r.normalizedUrl} ${r.parsed.hostname} ${r.review.note} ${r.explanation ?? ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (sortMode === 'conf_desc') {
      return [...filtered].sort((a, b) => (b.probability ?? -1) - (a.probability ?? -1));
    }
    if (sortMode === 'conf_asc') {
      return [...filtered].sort((a, b) => (a.probability ?? 2) - (b.probability ?? 2));
    }
    return filtered;
  }, [filterMode, searchQuery, session, sortMode]);

  // Keyboard shortcuts: J/K navigate, P Confirmed Phishing, S Confirmed Safe, U undo, Enter expand
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (visibleRows.length === 0) return;

      const key = e.key.toLowerCase();
      if (key === 'j' || key === 'k') {
        e.preventDefault();
        const currIdx = visibleRows.findIndex((r) => r.id === focusedRowId);
        const nextIdx =
          key === 'j'
            ? currIdx < visibleRows.length - 1
              ? currIdx + 1
              : 0
            : currIdx > 0
              ? currIdx - 1
              : visibleRows.length - 1;
        setFocusedRowId(visibleRows[nextIdx].id);
      } else if (key === 'p' && focusedRowId) {
        e.preventDefault();
        handleSetDecision(focusedRowId, 'confirmed_phishing');
      } else if (key === 's' && focusedRowId) {
        e.preventDefault();
        handleSetDecision(focusedRowId, 'confirmed_safe');
      } else if (key === 'u' && focusedRowId) {
        e.preventDefault();
        handleSetDecision(focusedRowId, null);
      } else if (key === 'enter' && focusedRowId) {
        const row = visibleRows.find((r) => r.id === focusedRowId);
        if (row) {
          e.preventDefault();
          handleToggleExpand(row);
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [focusedRowId, handleSetDecision, handleToggleExpand, visibleRows]);

  const handleCopyRawInline = async (e: React.MouseEvent, row: ScanRow) => {
    e.stopPropagation();
    try {
      await navigator.clipboard.writeText(row.rawUrl);
      setCopiedId(row.id);
      setTimeout(() => setCopiedId(null), 1400);
    } catch {
      // Clipboard blocked
    }
  };

  // Empty state when no model exists yet
  if (!activeModel && !bootstrappingDemo) {
    return (
      <div className="mx-auto max-w-3xl py-16 text-center space-y-5">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-lg border border-slate-800 bg-[#0F172A]">
          <LogoMark size={26} />
        </div>
        <div className="space-y-2">
          <h1 className="text-2xl font-bold tracking-tight text-slate-100">
            No phishing detection model trained yet
          </h1>
          <p className="mx-auto max-w-xl text-sm leading-relaxed text-slate-400">
            No saved model was found in IndexedDB and{' '}
            <span className="font-mono text-slate-300">/starter-data/phiusiil-sample-2000.csv</span>{' '}
            is not present. Upload a labeled URL dataset CSV to train your local TensorFlow.js neural network in the browser, or import an existing model bundle.
          </p>
        </div>
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            type="button"
            onClick={() => onNavigate('train')}
            className="inline-flex items-center gap-2 rounded-md bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-sky-400 transition-colors"
          >
            <FileUp className="h-4 w-4" />
            Upload CSV &amp; Train Model
          </button>
          <button
            type="button"
            onClick={() => onNavigate('howto')}
            className="inline-flex items-center gap-2 rounded-md border border-slate-700 bg-[#0F172A] px-4 py-2.5 text-sm font-medium text-slate-200 hover:bg-slate-800 transition-colors"
          >
            Read How to Use
          </button>
        </div>
      </div>
    );
  }

  const reviewPct =
    stats.needsReview > 0 ? Math.round((stats.needsReviewReviewed / stats.needsReview) * 100) : 100;

  return (
    <div className="space-y-6">
      {/* Input & Scanner Panel */}
      <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold text-slate-100">Lexical URL Scanner</h1>
            <p className="text-xs text-slate-400">
              100% client-side lexical scoring. Scanned URLs are never fetched, DNS-resolved, or visited.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={autoExplainPhishing}
                onChange={(e) => setAutoExplainPhishing(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-sky-500 focus:ring-sky-500"
              />
              Auto-explain Phishing rows via Gemini
            </label>
            <input
              ref={fileInputRef}
              type="file"
              accept=".txt,.csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFileUpload(file);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors whitespace-nowrap"
            >
              <FileUp className="h-3.5 w-3.5" />
              Upload .txt / .csv
            </button>
          </div>
        </div>

        {/* CSV Column Picker Modal Inline Bar */}
        {csvPickerState && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-sky-500/30 bg-sky-950/20 px-4 py-3 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-medium text-sky-200">
                CSV loaded: <span className="font-mono">{csvPickerState.fileName}</span> (
                {csvPickerState.records.length.toLocaleString()} rows)
              </span>
              <label className="flex items-center gap-2 text-slate-300">
                URL Column:
                <select
                  value={csvPickerState.selectedColumn}
                  onChange={(e) =>
                    setCsvPickerState((prev) =>
                      prev ? { ...prev, selectedColumn: e.target.value } : null
                    )
                  }
                  className="rounded border border-slate-700 bg-[#0B1120] px-2 py-1 font-mono text-xs text-slate-100"
                >
                  {csvPickerState.headers.map((h) => (
                    <option key={h} value={h}>
                      {h}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleConfirmCsvScan}
                className="rounded-md bg-sky-500 px-3 py-1.5 font-semibold text-slate-950 hover:bg-sky-400"
              >
                Scan Column
              </button>
              <button
                type="button"
                onClick={() => setCsvPickerState(null)}
                className="rounded-md px-2.5 py-1.5 text-slate-400 hover:text-slate-200"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        <div>
          <label htmlFor="url-paste-box" className="sr-only">
            Paste URLs to scan (one per line)
          </label>
          <textarea
            id="url-paste-box"
            rows={4}
            value={pasteInput}
            onChange={(e) => setPasteInput(e.target.value)}
            placeholder="Paste one URL per line (e.g. https://paypa1-verify.xyz/login?utm_source=mail, http://192.168.1.10/admin, javascript:alert(1))..."
            className="w-full rounded-md border border-slate-800 bg-[#0B1120] px-3.5 py-2.5 font-mono text-xs leading-relaxed text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400">
            <span>Single-scan cap: 5,000 URLs</span>
            <span aria-hidden="true" className="text-slate-700">·</span>
            <span>Normalized deduplication applied automatically</span>
            {savedSessions.length > 1 && (
              <>
                <span aria-hidden="true" className="text-slate-700">·</span>
                <label className="inline-flex items-center gap-1.5">
                  <span>Session:</span>
                  <select
                    value={session?.id ?? ''}
                    onChange={(e) => {
                      const found = savedSessions.find((s) => s.id === e.target.value);
                      if (found) {
                        setSession(found);
                        setThresholds(found.thresholds);
                        setExpandedRowId(null);
                        setSelectedIds(new Set());
                      }
                    }}
                    className="rounded border border-slate-700 bg-[#0B1120] px-2 py-0.5 text-xs text-slate-200"
                  >
                    {savedSessions.slice(0, 10).map((s) => (
                      <option key={s.id} value={s.id}>
                        {new Date(s.createdAt).toLocaleString()} ({s.uniqueCount} URLs)
                      </option>
                    ))}
                  </select>
                </label>
              </>
            )}
          </div>

          <div className="flex items-center gap-2">
            {pasteInput.trim() && (
              <button
                type="button"
                onClick={() => setPasteInput('')}
                className="rounded-md px-3 py-2 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              >
                Clear input
              </button>
            )}
            <button
              type="button"
              disabled={isScanning || !activeModel || bootstrappingDemo}
              onClick={() => void runScanOnUrls(pasteInput.split(/\r?\n/))}
              className="inline-flex items-center gap-2 rounded-md bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50 transition-colors whitespace-nowrap"
            >
              {isScanning ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Scanning...
                </>
              ) : (
                'Scan URLs'
              )}
            </button>
          </div>
        </div>

        {scanBanner && (
          <div className="flex items-center gap-2 rounded-md border border-slate-800 bg-[#0B1120] px-3.5 py-2 text-xs text-slate-300">
            <Info className="h-3.5 w-3.5 text-sky-400 shrink-0" aria-hidden="true" />
            <span>{scanBanner}</span>
          </div>
        )}
      </section>

      {/* Live Threshold Sliders + Queue Progress + Export Bar */}
      {session && (
        <>
          <section className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Live Threshold Sliders (re-buckets immediately without re-inference) */}
            <div className="lg:col-span-6 rounded-lg border border-slate-800 bg-[#0F172A] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold text-slate-200">
                  Live Triage Thresholds (instant re-bucketing)
                </h2>
                <button
                  type="button"
                  onClick={() =>
                    handleThresholdChange(activeModel?.thresholds ?? defaultThresholds)
                  }
                  className="text-xs text-slate-400 hover:text-sky-400"
                >
                  Reset defaults
                </button>
              </div>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span
                      title={NOT_FLAGGED_TOOLTIP}
                      className="inline-flex cursor-help items-center gap-1 text-emerald-400 font-medium"
                    >
                      Not Flagged below
                      <Info className="h-3 w-3 opacity-70" aria-hidden="true" />
                    </span>
                    <span className="font-mono tabular-nums text-slate-200">
                      {thresholds.safeMax.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.85}
                    step={0.01}
                    value={thresholds.safeMax}
                    onChange={(e) =>
                      handleThresholdChange({
                        ...thresholds,
                        safeMax: Number(e.target.value),
                      })
                    }
                    className="triage-slider w-full"
                    aria-label="Not Flagged maximum probability threshold"
                  />
                </div>
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-red-400 font-medium">Phishing above</span>
                    <span className="font-mono tabular-nums text-slate-200">
                      {thresholds.phishingMin.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.15}
                    max={0.98}
                    step={0.01}
                    value={thresholds.phishingMin}
                    onChange={(e) =>
                      handleThresholdChange({
                        ...thresholds,
                        phishingMin: Number(e.target.value),
                      })
                    }
                    className="triage-slider w-full"
                    aria-label="Phishing minimum probability threshold"
                  />
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400 font-mono tabular-nums">
                <span className="text-emerald-400 cursor-help" title={NOT_FLAGGED_TOOLTIP}>
                  Not Flagged &lt; {thresholds.safeMax.toFixed(2)}
                </span>
                <span aria-hidden="true" className="text-slate-700">·</span>
                <span className="text-amber-400">
                  Needs Review {thresholds.safeMax.toFixed(2)}–{thresholds.phishingMin.toFixed(2)}
                </span>
                <span aria-hidden="true" className="text-slate-700">·</span>
                <span className="text-red-400">Phishing &gt; {thresholds.phishingMin.toFixed(2)}</span>
              </div>
            </div>

            {/* Review Queue Progress & Session Actions */}
            <div className="lg:col-span-6 rounded-lg border border-slate-800 bg-[#0F172A] p-4 flex flex-col justify-between gap-3">
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">
                    {stats.needsReviewReviewed} of {stats.needsReview} Needs Review items reviewed
                  </span>
                  <div className="flex items-center gap-3 font-mono tabular-nums">
                    <span className="text-slate-400">{reviewPct}%</span>
                    <span aria-hidden="true" className="text-slate-700">·</span>
                    <button
                      type="button"
                      onClick={() => setFilterMode('disagreements')}
                      className={
                        stats.disagreements > 0
                          ? 'text-amber-400 hover:underline'
                          : 'text-slate-400'
                      }
                    >
                      {stats.disagreements} disagreement{stats.disagreements === 1 ? '' : 's'}
                    </button>
                  </div>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full bg-sky-500 transition-all duration-200"
                    style={{ width: `${reviewPct}%` }}
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleAddReviewedToTraining()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
                  >
                    <Database className="h-3.5 w-3.5 text-sky-400" />
                    Add reviewed URLs to training data ({stats.reviewed})
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowExportPanel((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
                  >
                    <Download className="h-3.5 w-3.5 text-sky-400" />
                    Export
                  </button>
                </div>

                <span className="text-[11px] font-mono text-slate-500">
                  J/K nav · P phish · S safe · U undo · Enter inspect
                </span>
              </div>
            </div>
          </section>

          {trainingPoolNotice && (
            <div className="flex items-center justify-between gap-3 rounded-md border border-emerald-500/30 bg-emerald-950/20 px-4 py-2.5 text-xs text-emerald-200">
              <span>{trainingPoolNotice}</span>
              <button
                type="button"
                onClick={() => onNavigate('train')}
                className="font-semibold text-emerald-300 underline underline-offset-2 hover:text-emerald-100 whitespace-nowrap"
              >
                Open Train &amp; Models
              </button>
            </div>
          )}

          {/* Hardened Export Drawer */}
          {showExportPanel && (
            <section className="rounded-lg border border-slate-800 bg-[#0F172A] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-xs font-semibold text-slate-200">Hardened Export Builder</h3>
                  <p className="text-xs text-slate-400">
                    CSV cells starting with =, +, -, or @ are automatically escaped with a leading apostrophe. Metadata is included in all formats.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowExportPanel(false)}
                  className="text-xs text-slate-400 hover:text-slate-200"
                >
                  Close
                </button>
              </div>
              <div className="flex flex-wrap items-end gap-4">
                <label className="space-y-1 text-xs text-slate-400">
                  <span className="block">Format</span>
                  <select
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as ExportFormat)}
                    className="rounded-md border border-slate-700 bg-[#0B1120] px-3 py-1.5 text-xs text-slate-100"
                  >
                    <option value="csv">CSV (Hardened spreadsheet)</option>
                    <option value="json">JSON (Structured with metadata)</option>
                    <option value="blocklist">Raw-Domain Blocklist (.txt)</option>
                  </select>
                </label>

                <label className="space-y-1 text-xs text-slate-400">
                  <span className="block">Scope</span>
                  <select
                    value={exportScope}
                    onChange={(e) => setExportScope(e.target.value as ExportScope)}
                    className="rounded-md border border-slate-700 bg-[#0B1120] px-3 py-1.5 text-xs text-slate-100"
                  >
                    <option value="all">All ({stats.total})</option>
                    <option value="phishing_and_confirmed">Phishing + Confirmed Phishing</option>
                    <option value="unreviewed_needs_review">Unreviewed Needs Review</option>
                    <option value="disagreements">Disagreements ({stats.disagreements})</option>
                  </select>
                </label>

                <label className="inline-flex items-center gap-2 pb-1.5 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={exportFormat === 'blocklist' ? false : exportDefang}
                    disabled={exportFormat === 'blocklist'}
                    onChange={(e) => setExportDefang(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-sky-500"
                  />
                  {exportFormat === 'blocklist'
                    ? 'Blocklist always exports raw domains'
                    : 'Defang URLs (hxxp://evil[.]com)'}
                </label>

                <button
                  type="button"
                  onClick={handleDownloadExport}
                  className="ml-auto inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 transition-colors"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Export
                </button>
              </div>
            </section>
          )}

          {/* Filter Bar, Search, Sort & Bulk Actions */}
          <section className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              {/* Interactive filter segmented buttons */}
              <div className="flex flex-wrap items-center gap-1 rounded-lg border border-slate-800 bg-[#0F172A] p-1">
                {(
                  [
                    { id: 'all', label: `All (${stats.total})` },
                    { id: 'needs_review', label: `Needs Review (${stats.needsReview})` },
                    { id: 'phishing', label: `Phishing (${stats.phishing})` },
                    {
                      id: 'not_flagged',
                      label: `Not Flagged (${stats.notFlagged})`,
                      title: NOT_FLAGGED_TOOLTIP,
                    },
                    { id: 'reviewed', label: `Reviewed (${stats.reviewed})` },
                    { id: 'disagreements', label: `Disagreements (${stats.disagreements})` },
                  ] as Array<{ id: FilterMode; label: string; title?: string }>
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    title={item.title}
                    onClick={() => setFilterMode(item.id)}
                    className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap tabular-nums ${
                      filterMode === item.id
                        ? 'bg-slate-800 text-sky-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter URL, domain, note..."
                    className="w-56 rounded-md border border-slate-800 bg-[#0F172A] py-1.5 pl-8 pr-3 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                  />
                </div>

                <select
                  aria-label="Sort results"
                  value={sortMode}
                  onChange={(e) => setSortMode(e.target.value as SortMode)}
                  className="rounded-md border border-slate-800 bg-[#0F172A] px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                >
                  <option value="conf_desc">Confidence: High to Low</option>
                  <option value="conf_asc">Confidence: Low to High</option>
                  <option value="default">Input Order</option>
                </select>
              </div>
            </div>

            {/* Bulk Actions Bar when rows selected */}
            {selectedIds.size > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-sky-500/30 bg-sky-950/20 px-4 py-2 text-xs">
                <span className="font-medium text-sky-200 tabular-nums">
                  {selectedIds.size} row{selectedIds.size === 1 ? '' : 's'} selected
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleBulkDecision('confirmed_phishing')}
                    className="inline-flex items-center gap-1 rounded bg-red-600/90 px-2.5 py-1 font-medium text-white hover:bg-red-500"
                  >
                    <ShieldAlert className="h-3.5 w-3.5" />
                    Mark Confirmed Phishing
                  </button>
                  <button
                    type="button"
                    onClick={() => handleBulkDecision('confirmed_safe')}
                    className="inline-flex items-center gap-1 rounded bg-emerald-600/90 px-2.5 py-1 font-medium text-white hover:bg-emerald-500"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Mark Confirmed Safe
                  </button>
                  <button
                    type="button"
                    onClick={() => handleBulkDecision(null)}
                    className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300 hover:text-white"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Undo Decisions
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedIds(new Set())}
                    className="px-2 py-1 text-slate-400 hover:text-slate-200"
                  >
                    Clear selection
                  </button>
                </div>
              </div>
            )}

            {/* Results Table */}
            <div className="overflow-x-auto rounded-lg border border-slate-800 bg-[#0F172A]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 bg-[#0B1120]/70 text-slate-400">
                    <th className="w-9 px-3 py-2.5">
                      <input
                        type="checkbox"
                        aria-label="Select all visible rows"
                        checked={
                          visibleRows.length > 0 &&
                          visibleRows.every((r) => selectedIds.has(r.id))
                        }
                        onChange={(e) => {
                          if (e.target.checked) {
                            setSelectedIds(new Set(visibleRows.map((r) => r.id)));
                          } else {
                            setSelectedIds(new Set());
                          }
                        }}
                        className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-sky-500"
                      />
                    </th>
                    <th className="w-7 px-1 py-2.5" aria-label="Expand" />
                    <th className="px-3 py-2.5 font-medium">Defanged URL</th>
                    <th className="px-3 py-2.5 font-medium">Model Verdict</th>
                    <th className="px-3 py-2.5 text-right font-medium">Confidence</th>
                    <th className="px-3 py-2.5 font-medium">Top Driver &amp; Explanation</th>
                    <th className="px-3 py-2.5 font-medium">Analyst Decision</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {visibleRows.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-10 text-center text-slate-400">
                        No rows match the current filter.
                      </td>
                    </tr>
                  ) : (
                    visibleRows.map((row) => {
                      const isExpanded = expandedRowId === row.id;
                      const isFocused = focusedRowId === row.id;
                      const isDisagree = isRowDisagreement(row);
                      const topFeat = row.ablation?.top3[0];

                      return (
                        <FragmentRow
                          key={row.id}
                          row={row}
                          isExpanded={isExpanded}
                          isFocused={isFocused}
                          isDisagree={isDisagree}
                          isSelected={selectedIds.has(row.id)}
                          copiedId={copiedId}
                          topFeat={topFeat}
                          onToggleSelect={() => {
                            setSelectedIds((prev) => {
                              const next = new Set(prev);
                              if (next.has(row.id)) next.delete(row.id);
                              else next.add(row.id);
                              return next;
                            });
                          }}
                          onToggleExpand={() => handleToggleExpand(row)}
                          onCopyRaw={(e) => void handleCopyRawInline(e, row)}
                          onSetDecision={handleSetDecision}
                          onSetNote={handleSetNote}
                          onRequestExplain={handleRequestExplainSingle}
                          onRunAblation={handleEnsureAblation}
                        />
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>

            {session.rows.length > 0 && (
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => {
                    explainAbortRef.current?.abort();
                    setSession(null);
                    setExpandedRowId(null);
                    setSelectedIds(new Set());
                    setScanBanner(null);
                  }}
                  className="inline-flex items-center gap-1.5 text-xs text-slate-500 hover:text-slate-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear current view
                </button>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

interface FragmentRowProps {
  row: ScanRow;
  isExpanded: boolean;
  isFocused: boolean;
  isDisagree: boolean;
  isSelected: boolean;
  copiedId: string | null;
  topFeat?: { label: string; impact: number };
  onToggleSelect: () => void;
  onToggleExpand: () => void;
  onCopyRaw: (e: React.MouseEvent) => void;
  onSetDecision: (rowId: string, decision: AnalystDecision) => void;
  onSetNote: (rowId: string, note: string) => void;
  onRequestExplain: (row: ScanRow) => void;
  onRunAblation: (row: ScanRow) => void;
}

function FragmentRow({
  row,
  isExpanded,
  isFocused,
  isDisagree,
  isSelected,
  copiedId,
  topFeat,
  onToggleSelect,
  onToggleExpand,
  onCopyRaw,
  onSetDecision,
  onSetNote,
  onRequestExplain,
  onRunAblation,
}: FragmentRowProps) {
  return (
    <>
      <tr
        onClick={onToggleExpand}
        className={`cursor-pointer transition-colors ${
          isFocused
            ? 'bg-sky-950/35'
            : isExpanded
              ? 'bg-slate-800/50'
              : 'hover:bg-slate-800/35'
        }`}
      >
        <td className="px-3 py-2.5" onClick={(e) => e.stopPropagation()}>
          <input
            type="checkbox"
            checked={isSelected}
            onChange={onToggleSelect}
            aria-label={`Select ${row.defangedUrl}`}
            className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-sky-500"
          />
        </td>
        <td className="px-1 py-2.5 text-slate-500">
          {isExpanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-sky-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
        </td>
        <td className="max-w-[340px] px-3 py-2.5">
          <div className="flex items-center gap-2">
            <span
              className="truncate font-mono text-xs text-slate-100"
              title={row.defangedUrl}
            >
              {row.defangedUrl}
            </span>
            <button
              type="button"
              onClick={onCopyRaw}
              title="Copy raw URL to clipboard"
              className="shrink-0 rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-sky-400 transition-colors"
            >
              {copiedId === row.id ? (
                <Check className="h-3 w-3 text-emerald-400" />
              ) : (
                <Copy className="h-3 w-3" />
              )}
            </button>
          </div>
          {(() => {
            const isOutOfDistribution =
              row.parsed.category === 'web' &&
              (row.parsed.isOutOfDistribution ??
                (row.parsed.pathname !== '' || row.parsed.queryParams.length > 0));
            if (
              !row.parsed.isInternal &&
              !isOutOfDistribution &&
              !row.parsed.isTruncated &&
              !row.parsed.hasMixedScript
            ) {
              return null;
            }
            return (
              <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-amber-300/90">
                {row.parsed.isInternal && <span>Internal — Model trained on public URLs.</span>}
                {isOutOfDistribution && (
                  <span title={OOD_NOTE}>Out of distribution — {OOD_NOTE}</span>
                )}
                {row.parsed.isTruncated && <span>Truncated &gt;2,048 chars</span>}
                {row.parsed.hasMixedScript && <span className="text-red-400">Mixed-script IDN</span>}
              </div>
            );
          })()}
        </td>
        <td className="px-3 py-2.5">
          <div className="flex flex-col items-start gap-1">
            <VerdictIndicator verdict={row.verdict} />
            {row.ruleOverride && <RuleOverrideBadge label={row.ruleOverride} />}
            {row.ruleOverride && row.modelVerdict && row.modelVerdict !== row.verdict && (
              <span className="text-[11px] text-slate-500">
                Raw model: {row.modelVerdict}
              </span>
            )}
          </div>
          {row.parsed.category !== 'web' && row.parsed.reason && (
            <div className="mt-0.5 max-w-[190px] truncate text-[11px] text-slate-500" title={row.parsed.reason}>
              {row.parsed.reason}
            </div>
          )}
        </td>
        <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-200 whitespace-nowrap">
          {row.probability !== null ? `${(row.probability * 100).toFixed(1)}%` : '—'}
        </td>
        <td className="max-w-[320px] px-3 py-2.5">
          {row.parsed.category === 'web' ? (
            <div className="space-y-1">
              {row.explanationStatus === 'pending' ? (
                <span className="inline-flex items-center gap-1.5 text-sky-300">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  Explanation pending...
                </span>
              ) : row.explanation ? (
                /* Plain text node strictly — never dangerouslySetInnerHTML */
                <p className="line-clamp-2 text-slate-300 leading-snug">{row.explanation}</p>
              ) : row.explanationStatus === 'unavailable' ? (
                <div className="flex items-center gap-2">
                  <span
                    className="truncate text-slate-400"
                    title={row.explanationError || 'Gemini unavailable'}
                  >
                    {row.explanationError || 'Gemini unavailable'}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRequestExplain(row);
                    }}
                    className="text-sky-400 hover:underline shrink-0"
                  >
                    Retry
                  </button>
                </div>
              ) : (
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-slate-400">
                    {topFeat
                      ? `${topFeat.label} (${topFeat.impact >= 0 ? '+' : ''}${topFeat.impact.toFixed(2)} log-odds)`
                      : 'Click row to inspect ablation'}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRequestExplain(row);
                    }}
                    className="inline-flex shrink-0 items-center gap-1 rounded border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-[11px] font-medium text-sky-300 hover:bg-slate-700"
                  >
                    <Sparkles className="h-3 w-3" />
                    Explain
                  </button>
                </div>
              )}
            </div>
          ) : (
            <span className="text-slate-500">Scoring bypassed</span>
          )}
        </td>
        <td className="px-3 py-2.5 whitespace-nowrap" onClick={(e) => e.stopPropagation()}>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onSetDecision(row.id, 'confirmed_phishing')}
              title="Confirmed Phishing (P)"
              className={`rounded px-2 py-1 text-[11px] font-medium transition-colors ${
                row.review.decision === 'confirmed_phishing'
                  ? 'bg-red-600 text-white'
                  : 'border border-slate-700 bg-slate-800/70 text-slate-400 hover:border-red-500/60 hover:text-red-300'
              }`}
            >
              Phish
            </button>
            <button
              type="button"
              onClick={() => onSetDecision(row.id, 'confirmed_safe')}
              title="Confirmed Safe (S)"
              className={`rounded px-2 py-1 text-[11px] font-medium transition-colors ${
                row.review.decision === 'confirmed_safe'
                  ? 'bg-emerald-600 text-white'
                  : 'border border-slate-700 bg-slate-800/70 text-slate-400 hover:border-emerald-500/60 hover:text-emerald-300'
              }`}
            >
              Safe
            </button>
            {row.review.decision !== null && (
              <button
                type="button"
                onClick={() => onSetDecision(row.id, null)}
                title="Undo analyst decision (U)"
                className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-slate-200"
              >
                <RotateCcw className="h-3 w-3" />
              </button>
            )}
          </div>
          {isDisagree && (
            <div className="mt-1 text-[11px] font-medium text-amber-400">
              Model disagreement
            </div>
          )}
        </td>
      </tr>
      {isExpanded && (
        <tr>
          <td colSpan={7} className="p-0">
            <RowDrawer
              row={row}
              onClose={onToggleExpand}
              onSetDecision={onSetDecision}
              onSetNote={onSetNote}
              onRequestExplain={onRequestExplain}
              onRunAblation={onRunAblation}
            />
          </td>
        </tr>
      )}
    </>
  );
}
