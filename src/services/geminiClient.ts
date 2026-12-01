import { getCachedExplanation, saveCachedExplanation } from '../storage/db';

export interface ExplainRequestItem {
  id: string;
  normalizedUrl: string;
  verdict: 'Phishing' | 'Needs Review' | 'Not Flagged';
  modelVerdict?: 'Phishing' | 'Needs Review' | 'Not Flagged';
  ruleOverride?: string | null;
  matchedBrand?: string | null;
  confidence: number;
  isInternal: boolean;
  isOutOfDistribution?: boolean;
  isTruncated: boolean;
  topFeatures: Array<{
    name: string;
    label: string;
    value: number;
    impact: number;
  }>;
}

export interface ExplainBatchOutcome {
  explanations: Map<string, string>;
  unavailable: boolean;
  errorMessage?: string;
}

export interface BenchmarkUrlItem {
  id: string;
  url: string;
}

export interface BenchmarkBatchOutcome {
  predictions: Map<string, 'phishing' | 'safe'>;
  elapsedMs: number;
  model: string;
  unavailable: boolean;
  pausedByQuota: boolean;
  rateLimitDetails?: string;
  errorMessage?: string;
}

export const NON_JSON_SERVER_ERROR =
  'Explanation server not reachable (got HTML instead of JSON)';

export interface ServerHealthStatus {
  status: 'checking' | 'ready' | 'unconfigured' | 'unreachable';
  ok: boolean;
  geminiConfigured: boolean;
  model?: string;
  detail?: string;
}

export interface BenchmarkProgressInfo {
  completed: number;
  total: number;
  batchIndex: number;
  totalBatches: number;
  phase: 'requesting' | 'pacing' | 'retrying';
  statusDetail?: string;
  estimatedRemainingMs: number | null;
}

export interface BenchmarkBatchOptions {
  alreadyScoredCount?: number;
  totalSampleSize?: number;
  onProgress?: (info: BenchmarkProgressInfo) => void;
  onBatchScored?: (batch: {
    predictions: Array<{ id: string; label: 'phishing' | 'safe' }>;
    elapsedMs: number;
    model: string;
  }) => Promise<void> | void;
  signal?: AbortSignal;
}

const BACKOFF_DELAYS_MS = [2000, 4000, 8000];
const BENCHMARK_BACKOFF_DELAYS_MS = [5000, 15000, 30000];
const BENCHMARK_BATCH_DELAY_MS = 5000;
const BATCH_SIZE = 10;
const EXPLAIN_CACHE_VERSION = 'v2-plain';

function buildExplainCacheScope(modelId: string, ruleOverride?: string | null): string {
  return ruleOverride
    ? `${modelId}::${EXPLAIN_CACHE_VERSION}::${ruleOverride}`
    : `${modelId}::${EXPLAIN_CACHE_VERSION}`;
}

function isJsonResponse(res: Response): boolean {
  const contentType = res.headers.get('content-type') ?? '';
  return contentType.toLowerCase().includes('application/json');
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function parseRetryAfterMs(res: Response): number | null {
  const header = res.headers.get('retry-after');
  if (!header) return null;
  const seconds = Number(header);
  if (Number.isFinite(seconds) && seconds > 0) {
    return Math.min(60000, Math.round(seconds * 1000));
  }
  return null;
}

async function fetchWith429Backoff(
  endpoint: string,
  body: unknown,
  onRetrying?: (attempt: number, delayMs: number, maxAttempts: number) => void,
  signal?: AbortSignal,
  backoffDelays: readonly number[] = BACKOFF_DELAYS_MS
): Promise<Response> {
  for (let attempt = 0; attempt <= backoffDelays.length; attempt++) {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });

    if (response.status !== 429) {
      return response;
    }

    if (attempt < backoffDelays.length) {
      const retryAfterMs = parseRetryAfterMs(response);
      const delay = retryAfterMs ? Math.max(backoffDelays[attempt], retryAfterMs) : backoffDelays[attempt];
      onRetrying?.(attempt + 1, delay, backoffDelays.length);
      await sleep(delay, signal);
    } else {
      return response;
    }
  }

  throw new Error('Retry loop exited unexpectedly');
}

export async function checkServerHealth(): Promise<ServerHealthStatus> {
  try {
    const res = await fetch('/api/health', { cache: 'no-store' });
    if (!isJsonResponse(res)) {
      return {
        status: 'unreachable',
        ok: false,
        geminiConfigured: false,
        detail: NON_JSON_SERVER_ERROR,
      };
    }
    if (!res.ok) {
      return {
        status: 'unreachable',
        ok: false,
        geminiConfigured: false,
        detail: `Health check failed (HTTP ${res.status})`,
      };
    }
    const data = (await res.json()) as {
      ok?: unknown;
      geminiConfigured?: unknown;
      model?: unknown;
    };
    const ok = data.ok === true;
    const geminiConfigured = data.geminiConfigured === true;
    const model = typeof data.model === 'string' ? data.model : undefined;
    return {
      status: !ok ? 'unreachable' : geminiConfigured ? 'ready' : 'unconfigured',
      ok,
      geminiConfigured,
      model,
    };
  } catch (err) {
    return {
      status: 'unreachable',
      ok: false,
      geminiConfigured: false,
      detail: err instanceof Error ? err.message : 'Unable to reach /api/health',
    };
  }
}

/**
 * Fetches Gemini explanations in batches of 10 with IndexedDB caching keyed by (modelId, normalizedUrl)
 * and exponential backoff (2s, 4s, 8s) on HTTP 429.
 */
export async function fetchExplanationsBatched(
  modelId: string,
  items: ExplainRequestItem[],
  callbacks?: {
    onItemResolved?: (id: string, explanation: string) => void;
    onBatchPending?: (ids: string[]) => void;
    onBatchUnavailable?: (ids: string[], reason: string) => void;
    onRetrying?: (ids: string[], attempt: number, delayMs: number) => void;
  },
  signal?: AbortSignal
): Promise<ExplainBatchOutcome> {
  const explanations = new Map<string, string>();
  const uncached: ExplainRequestItem[] = [];

  // 1. Check IndexedDB cache first (versioned and scoped by ruleOverride so prompt/override changes never serve stale copy)
  for (const item of items) {
    const cacheScope = buildExplainCacheScope(modelId, item.ruleOverride);
    const cached = await getCachedExplanation(cacheScope, item.normalizedUrl);
    if (cached) {
      explanations.set(item.id, cached);
      callbacks?.onItemResolved?.(item.id, cached);
    } else {
      uncached.push(item);
    }
  }

  if (uncached.length === 0) {
    return { explanations, unavailable: false };
  }

  let unavailable = false;
  let lastError: string | undefined;

  // 2. Process uncached items in batches of 10
  for (let i = 0; i < uncached.length; i += BATCH_SIZE) {
    if (signal?.aborted) break;
    const chunk = uncached.slice(i, i + BATCH_SIZE);
    const chunkIds = chunk.map((c) => c.id);
    callbacks?.onBatchPending?.(chunkIds);

    const payload = {
      items: chunk.map((c) => ({
        id: c.id,
        url: c.normalizedUrl.slice(0, 512),
        verdict: c.verdict,
        modelVerdict: c.modelVerdict,
        ruleOverride: c.ruleOverride ?? null,
        matchedBrand: c.matchedBrand ?? null,
        confidence: c.confidence,
        isInternal: c.isInternal,
        isOutOfDistribution: Boolean(c.isOutOfDistribution),
        isTruncated: c.isTruncated,
        topFeatures: c.topFeatures.slice(0, 3),
      })),
    };

    try {
      const res = await fetchWith429Backoff(
        '/api/explain',
        payload,
        (attempt, delayMs) => callbacks?.onRetrying?.(chunkIds, attempt, delayMs),
        signal
      );

      if (!isJsonResponse(res)) {
        lastError = NON_JSON_SERVER_ERROR;
        unavailable = true;
        const remainingIds = uncached.slice(i).map((c) => c.id);
        if (remainingIds.length > 0) {
          callbacks?.onBatchUnavailable?.(remainingIds, lastError);
        }
        break;
      }

      if (!res.ok) {
        const errJson = (await res.json().catch(() => ({}))) as { error?: string; code?: string };
        lastError = errJson.error || `HTTP ${res.status}`;
        unavailable = true;
        callbacks?.onBatchUnavailable?.(chunkIds, lastError);
        // If server reports UNAVAILABLE (unconfigured/upstream failure), stop hammering subsequent chunks
        if (res.status === 503 || errJson.code === 'UNAVAILABLE') {
          const remainingIds = uncached.slice(i + BATCH_SIZE).map((c) => c.id);
          if (remainingIds.length > 0) {
            callbacks?.onBatchUnavailable?.(remainingIds, lastError);
          }
          break;
        }
        continue;
      }

      const data = (await res.json()) as {
        results?: Array<{ id: string; explanation: string }>;
      };
      const returned = data.results ?? [];
      const itemById = new Map(chunk.map((c) => [c.id, c]));

      for (const entry of returned) {
        const original = itemById.get(entry.id);
        if (!original) continue;
        explanations.set(entry.id, entry.explanation);
        const cacheScope = buildExplainCacheScope(modelId, original.ruleOverride);
        await saveCachedExplanation(cacheScope, original.normalizedUrl, entry.explanation);
        callbacks?.onItemResolved?.(entry.id, entry.explanation);
      }

      // Mark any missing IDs in this batch as unavailable
      const resolvedSet = new Set(returned.map((r) => r.id));
      const missingIds = chunkIds.filter((id) => !resolvedSet.has(id));
      if (missingIds.length > 0) {
        callbacks?.onBatchUnavailable?.(missingIds, 'No explanation returned for item');
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        break;
      }
      lastError = err instanceof Error ? err.message : 'Network error';
      unavailable = true;
      callbacks?.onBatchUnavailable?.(chunkIds, lastError);
    }
  }

  return { explanations, unavailable, errorMessage: lastError };
}

/**
 * Sends unscored URLs in batches of 10 to POST /api/benchmark with 5s inter-batch pacing,
 * 3 exponential backoff retries on HTTP 429, per-batch persistence callback, and live ETA updates.
 * If 429 persists after 3 retries, pauses cleanly with pausedByQuota=true and full 429 API details.
 * Note: returned elapsedMs measures Gemini inference time only (excluding pacing/backoff waits).
 */
export async function fetchBenchmarkBatched(
  items: BenchmarkUrlItem[],
  options?: BenchmarkBatchOptions
): Promise<BenchmarkBatchOutcome> {
  const alreadyScoredCount = options?.alreadyScoredCount ?? 0;
  const totalSampleSize = options?.totalSampleSize ?? alreadyScoredCount + items.length;
  const onProgress = options?.onProgress;
  const onBatchScored = options?.onBatchScored;
  const signal = options?.signal;

  const predictions = new Map<string, 'phishing' | 'safe'>();
  let totalElapsedMs = 0;
  let totalObservedRequestMs = 0;
  let completedBatches = 0;
  let modelName = 'gemini-4-hydrogen';
  let unavailable = false;
  let pausedByQuota = false;
  let rateLimitDetails: string | undefined;
  let errorMessage: string | undefined;

  const totalBatches = Math.max(1, Math.ceil(items.length / BATCH_SIZE));
  const DEFAULT_BATCH_REQUEST_MS = 3500;

  const estimateRemainingMs = (remainingBatches: number, extraWaitMs: number): number => {
    if (remainingBatches <= 0) return 0;
    const avgReqMs =
      completedBatches > 0 ? totalObservedRequestMs / completedBatches : DEFAULT_BATCH_REQUEST_MS;
    const futurePacingGaps = Math.max(0, remainingBatches - 1);
    return Math.max(
      0,
      Math.round(remainingBatches * avgReqMs + futurePacingGaps * BENCHMARK_BATCH_DELAY_MS + extraWaitMs)
    );
  };

  for (let i = 0, batchIdx = 0; i < items.length; i += BATCH_SIZE, batchIdx++) {
    if (signal?.aborted) break;

    const remainingBatches = totalBatches - batchIdx;
    const completedSoFar = alreadyScoredCount + i;

    // Wait 5 seconds between consecutive batches to avoid hitting Gemini RPM limits
    if (batchIdx > 0) {
      const totalWaitSec = Math.ceil(BENCHMARK_BATCH_DELAY_MS / 1000);
      try {
        for (let secRemaining = totalWaitSec; secRemaining > 0; secRemaining--) {
          if (signal?.aborted) break;
          onProgress?.({
            completed: completedSoFar,
            total: totalSampleSize,
            batchIndex: batchIdx + 1,
            totalBatches,
            phase: 'pacing',
            statusDetail: `Pacing between batches (waiting ${secRemaining}s before batch ${batchIdx + 1}/${totalBatches})...`,
            estimatedRemainingMs: estimateRemainingMs(remainingBatches, secRemaining * 1000),
          });
          await sleep(1000, signal);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') break;
        throw err;
      }
      if (signal?.aborted) break;
    }

    const chunk = items.slice(i, i + BATCH_SIZE);
    const payload = {
      items: chunk.map((c) => ({
        id: c.id,
        url: c.url.slice(0, 512),
      })),
    };

    onProgress?.({
      completed: completedSoFar,
      total: totalSampleSize,
      batchIndex: batchIdx + 1,
      totalBatches,
      phase: 'requesting',
      statusDetail: `Scoring batch ${batchIdx + 1}/${totalBatches} (${chunk.length} URLs)...`,
      estimatedRemainingMs: estimateRemainingMs(remainingBatches, 0),
    });

    try {
      const t0 = performance.now();
      let retryWaitAccumMs = 0;
      const res = await fetchWith429Backoff(
        '/api/benchmark',
        payload,
        (attempt, delayMs, maxAttempts) => {
          retryWaitAccumMs += delayMs;
          onProgress?.({
            completed: completedSoFar,
            total: totalSampleSize,
            batchIndex: batchIdx + 1,
            totalBatches,
            phase: 'retrying',
            statusDetail: `Rate limited (429) on batch ${batchIdx + 1}/${totalBatches} — retry ${attempt}/${maxAttempts} in ${Math.round(delayMs / 1000)}s...`,
            estimatedRemainingMs: estimateRemainingMs(remainingBatches, delayMs),
          });
        },
        signal,
        BENCHMARK_BACKOFF_DELAYS_MS
      );
      const clientElapsed = Math.max(0, performance.now() - t0 - retryWaitAccumMs);

      if (!isJsonResponse(res)) {
        errorMessage = NON_JSON_SERVER_ERROR;
        unavailable = true;
        break;
      }

      if (res.status === 429) {
        const rawText = await res.text().catch(() => '');
        let errJson: { error?: string; details?: string; code?: string } = {};
        try {
          errJson = JSON.parse(rawText) as { error?: string; details?: string; code?: string };
        } catch {
          // Non-JSON fallback
        }
        pausedByQuota = true;
        unavailable = true;
        errorMessage = errJson.error || 'Gemini API quota reached (HTTP 429).';
        rateLimitDetails = errJson.details || rawText || errorMessage;
        break;
      }

      if (!res.ok) {
        const errJson = (await res.json().catch(() => ({}))) as {
          error?: string;
          details?: string;
          code?: string;
        };
        errorMessage = errJson.error || `HTTP ${res.status}`;
        unavailable = true;
        // Stop immediately if API key is missing or server indicates persistent quota exhaustion
        if (
          errorMessage.toLowerCase().includes('not configured') ||
          errJson.code === 'RATE_LIMITED'
        ) {
          if (errJson.code === 'RATE_LIMITED') {
            pausedByQuota = true;
            rateLimitDetails = errJson.details || errorMessage;
          }
          break;
        }
        completedBatches++;
        totalObservedRequestMs += clientElapsed;
        const doneCount = Math.min(alreadyScoredCount + i + chunk.length, totalSampleSize);
        onProgress?.({
          completed: doneCount,
          total: totalSampleSize,
          batchIndex: batchIdx + 1,
          totalBatches,
          phase: 'requesting',
          statusDetail: `Batch ${batchIdx + 1}/${totalBatches} failed (${errorMessage}); continuing...`,
          estimatedRemainingMs: estimateRemainingMs(
            totalBatches - (batchIdx + 1),
            batchIdx + 1 < totalBatches ? BENCHMARK_BATCH_DELAY_MS : 0
          ),
        });
        continue;
      }

      const data = (await res.json()) as {
        results?: Array<{ id: string; label: 'phishing' | 'safe' }>;
        elapsedMs?: number;
        model?: string;
      };
      const batchInferenceMs = typeof data.elapsedMs === 'number' ? data.elapsedMs : clientElapsed;
      totalElapsedMs += batchInferenceMs;
      totalObservedRequestMs += clientElapsed;
      completedBatches++;
      if (data.model) modelName = data.model;

      const batchPreds: Array<{ id: string; label: 'phishing' | 'safe' }> = [];
      for (const entry of data.results ?? []) {
        if (entry.label === 'phishing' || entry.label === 'safe') {
          predictions.set(entry.id, entry.label);
          batchPreds.push({ id: entry.id, label: entry.label });
        }
      }

      // Immediately persist this batch to IndexedDB and update live results so far
      await onBatchScored?.({
        predictions: batchPreds,
        elapsedMs: batchInferenceMs,
        model: modelName,
      });

      const doneCount = Math.min(alreadyScoredCount + i + chunk.length, totalSampleSize);
      const nextRemainingBatches = totalBatches - (batchIdx + 1);
      onProgress?.({
        completed: doneCount,
        total: totalSampleSize,
        batchIndex: batchIdx + 1,
        totalBatches,
        phase: 'requesting',
        statusDetail:
          nextRemainingBatches > 0
            ? `Saved batch ${batchIdx + 1}/${totalBatches} to IndexedDB`
            : 'Finalizing benchmark metrics...',
        estimatedRemainingMs: estimateRemainingMs(
          nextRemainingBatches,
          nextRemainingBatches > 0 ? BENCHMARK_BATCH_DELAY_MS : 0
        ),
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') break;
      errorMessage = err instanceof Error ? err.message : 'Network error';
      unavailable = true;
      break;
    }
  }

  return {
    predictions,
    elapsedMs: totalElapsedMs,
    model: modelName,
    unavailable,
    pausedByQuota,
    rateLimitDetails,
    errorMessage,
  };
}
