import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type { FeatureConfig } from '../types/features';
import type { ModelBundle, ThresholdConfig } from '../types/model';
import type { ReviewedTrainingRecord, ScanSession } from '../types/triage';
import { DEFAULT_FEATURE_CONFIG } from '../core/featureExtractor';

const DB_NAME = 'phishtriage_db';
const DB_VERSION = 2;

export const DEFAULT_THRESHOLDS: ThresholdConfig = {
  safeMax: 0.3,
  phishingMin: 0.75,
};

interface CachedExplanation {
  key: string; // `${modelId}::${normalizedUrl}`
  modelId: string;
  normalizedUrl: string;
  explanation: string;
  cachedAt: string;
}

export interface BenchmarkCheckpoint {
  key: string; // `${modelId}::${seed}`
  modelId: string;
  seed: number;
  sampleSize: number;
  geminiModel: string;
  elapsedMs: number;
  predictions: Record<string, 'phishing' | 'safe'>;
  status: 'in_progress' | 'paused_quota' | 'completed';
  rateLimitError: string | null;
  updatedAt: string;
}

interface PhishTriageDB extends DBSchema {
  models: {
    key: string;
    value: ModelBundle;
  };
  meta: {
    key: string;
    value: unknown;
  };
  sessions: {
    key: string;
    value: ScanSession;
  };
  explanations: {
    key: string;
    value: CachedExplanation;
  };
  trainingPool: {
    key: string; // normalizedUrl
    value: ReviewedTrainingRecord;
  };
  benchmarks: {
    key: string; // `${modelId}::${seed}`
    value: BenchmarkCheckpoint;
  };
}

let dbPromise: Promise<IDBPDatabase<PhishTriageDB>> | null = null;

function getDb(): Promise<IDBPDatabase<PhishTriageDB>> {
  if (!dbPromise) {
    dbPromise = openDB<PhishTriageDB>(DB_NAME, DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains('models')) {
          db.createObjectStore('models', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('meta')) {
          db.createObjectStore('meta');
        }
        if (!db.objectStoreNames.contains('sessions')) {
          db.createObjectStore('sessions', { keyPath: 'id' });
        }
        if (!db.objectStoreNames.contains('explanations')) {
          db.createObjectStore('explanations', { keyPath: 'key' });
        }
        if (!db.objectStoreNames.contains('trainingPool')) {
          db.createObjectStore('trainingPool', { keyPath: 'normalizedUrl' });
        }
        if (!db.objectStoreNames.contains('benchmarks')) {
          db.createObjectStore('benchmarks', { keyPath: 'key' });
        }
      },
    });
  }
  return dbPromise;
}

// --- Models ---
export async function getAllModels(): Promise<ModelBundle[]> {
  const db = await getDb();
  const models = await db.getAll('models');
  return models.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function saveModel(bundle: ModelBundle): Promise<void> {
  const db = await getDb();
  await db.put('models', bundle);
}

export async function deleteModel(id: string): Promise<void> {
  const db = await getDb();
  await db.delete('models', id);
}

export async function getActiveModelId(): Promise<string | null> {
  const db = await getDb();
  const val = await db.get('meta', 'activeModelId');
  return typeof val === 'string' ? val : null;
}

export async function setActiveModelId(id: string | null): Promise<void> {
  const db = await getDb();
  if (id === null) {
    await db.delete('meta', 'activeModelId');
  } else {
    await db.put('meta', id, 'activeModelId');
  }
}

const BRAND_TARGETS_DEFAULTS_VERSION = '2';

// --- Feature Config & Default Thresholds ---
export async function getStoredFeatureConfig(): Promise<FeatureConfig> {
  const db = await getDb();
  const stored = await db.get('meta', 'featureConfig');
  if (stored && typeof stored === 'object') {
    const cfg = stored as Partial<FeatureConfig>;
    let brandTargets = Array.isArray(cfg.brandTargets)
      ? cfg.brandTargets
      : DEFAULT_FEATURE_CONFIG.brandTargets;

    const defaultsVersion = await db.get('meta', 'brandTargetsDefaultsVersion');
    let migrated = false;
    if (defaultsVersion !== BRAND_TARGETS_DEFAULTS_VERSION && Array.isArray(cfg.brandTargets)) {
      const merged = [
        ...new Set([
          ...cfg.brandTargets.map((b) => b.trim().toLowerCase()).filter(Boolean),
          ...DEFAULT_FEATURE_CONFIG.brandTargets,
        ]),
      ];
      brandTargets = merged;
      migrated = true;
    }

    const resolved: FeatureConfig = {
      suspiciousTlds: Array.isArray(cfg.suspiciousTlds)
        ? cfg.suspiciousTlds
        : DEFAULT_FEATURE_CONFIG.suspiciousTlds,
      brandTargets,
      urlShorteners: Array.isArray(cfg.urlShorteners)
        ? cfg.urlShorteners
        : DEFAULT_FEATURE_CONFIG.urlShorteners,
      suspiciousKeywords: Array.isArray(cfg.suspiciousKeywords)
        ? cfg.suspiciousKeywords
        : DEFAULT_FEATURE_CONFIG.suspiciousKeywords,
      brandImpersonationRuleOverride:
        typeof cfg.brandImpersonationRuleOverride === 'boolean'
          ? cfg.brandImpersonationRuleOverride
          : DEFAULT_FEATURE_CONFIG.brandImpersonationRuleOverride,
    };

    if (migrated) {
      await db.put('meta', resolved, 'featureConfig');
      await db.put('meta', BRAND_TARGETS_DEFAULTS_VERSION, 'brandTargetsDefaultsVersion');
    }

    return resolved;
  }
  return { ...DEFAULT_FEATURE_CONFIG };
}

export async function saveFeatureConfig(config: FeatureConfig): Promise<void> {
  const db = await getDb();
  await db.put('meta', config, 'featureConfig');
}

export async function getStoredDefaultThresholds(): Promise<ThresholdConfig> {
  const db = await getDb();
  const stored = await db.get('meta', 'defaultThresholds');
  if (stored && typeof stored === 'object') {
    const t = stored as Partial<ThresholdConfig>;
    if (typeof t.safeMax === 'number' && typeof t.phishingMin === 'number') {
      return { safeMax: t.safeMax, phishingMin: t.phishingMin };
    }
  }
  return { ...DEFAULT_THRESHOLDS };
}

export async function saveDefaultThresholds(thresholds: ThresholdConfig): Promise<void> {
  const db = await getDb();
  await db.put('meta', thresholds, 'defaultThresholds');
}

// --- Scan Sessions ---
export async function getAllSessions(): Promise<ScanSession[]> {
  const db = await getDb();
  const sessions = await db.getAll('sessions');
  return sessions.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
}

export async function getLatestSession(): Promise<ScanSession | null> {
  const all = await getAllSessions();
  return all[0] ?? null;
}

export async function saveSession(session: ScanSession): Promise<void> {
  const db = await getDb();
  await db.put('sessions', session);
}

export async function deleteSession(id: string): Promise<void> {
  const db = await getDb();
  await db.delete('sessions', id);
}

// --- Explanation Cache keyed by (modelId, normalizedUrl) ---
function explanationKey(modelId: string, normalizedUrl: string): string {
  return `${modelId}::${normalizedUrl}`;
}

export async function getCachedExplanation(
  modelId: string,
  normalizedUrl: string
): Promise<string | null> {
  const db = await getDb();
  const entry = await db.get('explanations', explanationKey(modelId, normalizedUrl));
  return entry?.explanation ?? null;
}

export async function saveCachedExplanation(
  modelId: string,
  normalizedUrl: string,
  explanation: string
): Promise<void> {
  const db = await getDb();
  await db.put('explanations', {
    key: explanationKey(modelId, normalizedUrl),
    modelId,
    normalizedUrl,
    explanation,
    cachedAt: new Date().toISOString(),
  });
}

// --- Reviewed Training Pool ---
export async function getReviewedTrainingPool(): Promise<ReviewedTrainingRecord[]> {
  const db = await getDb();
  return db.getAll('trainingPool');
}

export async function addReviewedTrainingRecords(
  records: ReviewedTrainingRecord[]
): Promise<number> {
  const db = await getDb();
  const tx = db.transaction('trainingPool', 'readwrite');
  for (const rec of records) {
    await tx.store.put(rec);
  }
  await tx.done;
  const all = await db.getAll('trainingPool');
  return all.length;
}

export async function clearReviewedTrainingPool(): Promise<void> {
  const db = await getDb();
  await db.clear('trainingPool');
}

// --- Resumable Gemini Benchmark Checkpoints keyed by (modelId, seed) ---
function benchmarkCheckpointKey(modelId: string, seed: number): string {
  return `${modelId}::${seed}`;
}

export async function getBenchmarkCheckpoint(
  modelId: string,
  seed: number
): Promise<BenchmarkCheckpoint | null> {
  const db = await getDb();
  const entry = await db.get('benchmarks', benchmarkCheckpointKey(modelId, seed));
  return entry ?? null;
}

export async function saveBenchmarkCheckpoint(
  checkpoint: Omit<BenchmarkCheckpoint, 'key' | 'updatedAt'>
): Promise<BenchmarkCheckpoint> {
  const db = await getDb();
  const full: BenchmarkCheckpoint = {
    ...checkpoint,
    key: benchmarkCheckpointKey(checkpoint.modelId, checkpoint.seed),
    updatedAt: new Date().toISOString(),
  };
  await db.put('benchmarks', full);
  return full;
}

export async function deleteBenchmarkCheckpoint(
  modelId: string,
  seed: number
): Promise<void> {
  const db = await getDb();
  await db.delete('benchmarks', benchmarkCheckpointKey(modelId, seed));
}
