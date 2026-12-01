import type { ModelBundle } from '../types/model';
import { FEATURE_VERSION } from '../core/featureExtractor';

export const STARTER_MODEL_URL = '/starter-model/primary-15k-v4.json';

export type ModelBundleValidationResult =
  | { ok: true; bundle: ModelBundle }
  | { ok: false; error: string };

/**
 * Normal version-gated ModelBundle validation shared by manual JSON import
 * and first-launch starter model loading.
 */
export function validateModelBundle(raw: unknown): ModelBundleValidationResult {
  if (!raw || typeof raw !== 'object') {
    return { ok: false, error: 'Invalid JSON file format.' };
  }

  const parsed = raw as Partial<ModelBundle>;

  if (parsed.featureVersion !== FEATURE_VERSION) {
    return {
      ok: false,
      error: `Import rejected: bundle featureVersion "${String(parsed.featureVersion ?? 'missing')}" does not match required FEATURE_VERSION "${FEATURE_VERSION}".`,
    };
  }

  if (
    !parsed.id ||
    !parsed.name ||
    !Array.isArray(parsed.weights) ||
    parsed.weights.length === 0 ||
    !Array.isArray(parsed.featureNames) ||
    parsed.featureNames.length === 0 ||
    !parsed.scaler ||
    !Array.isArray(parsed.scaler.mean) ||
    !Array.isArray(parsed.scaler.std) ||
    parsed.scaler.mean.length !== parsed.featureNames.length ||
    parsed.scaler.std.length !== parsed.featureNames.length ||
    !parsed.testMetrics ||
    typeof parsed.testMetrics.f1 !== 'number' ||
    !parsed.thresholds ||
    typeof parsed.thresholds.safeMax !== 'number' ||
    typeof parsed.thresholds.phishingMin !== 'number'
  ) {
    return {
      ok: false,
      error:
        'Import rejected: model bundle is missing required weights, featureNames, matching scaler arrays, thresholds, or testMetrics.',
    };
  }

  const bundle: ModelBundle = {
    ...(parsed as ModelBundle),
    isDemo: Boolean(parsed.isDemo),
  };

  return { ok: true, bundle };
}

export function parseAndValidateModelBundleJson(text: string): ModelBundleValidationResult {
  try {
    const parsed: unknown = JSON.parse(text);
    return validateModelBundle(parsed);
  } catch (err) {
    return {
      ok: false,
      error: `Failed to import bundle: ${err instanceof Error ? err.message : 'Malformed JSON'}`,
    };
  }
}

/**
 * Fetches /starter-model/primary-15k-v4.json and validates it through the
 * normal version-gated import path. Guards against SPA HTML fallback responses.
 */
export async function fetchStarterModelBundle(): Promise<ModelBundleValidationResult> {
  try {
    const res = await fetch(STARTER_MODEL_URL, { cache: 'no-store' });
    if (!res.ok) {
      return {
        ok: false,
        error: `Starter model bundle not available (HTTP ${res.status}).`,
      };
    }

    const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
    if (contentType.includes('text/html')) {
      return {
        ok: false,
        error: 'Starter model bundle returned HTML instead of JSON.',
      };
    }

    const text = await res.text();
    const trimmed = text.trim();
    if (
      !trimmed ||
      trimmed.startsWith('<!doctype') ||
      trimmed.startsWith('<!DOCTYPE') ||
      trimmed.startsWith('<html')
    ) {
      return {
        ok: false,
        error: 'Starter model bundle returned HTML instead of JSON.',
      };
    }

    return parseAndValidateModelBundleJson(trimmed);
  } catch (err) {
    return {
      ok: false,
      error: `Failed to fetch starter model bundle: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}
