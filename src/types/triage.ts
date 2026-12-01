import type { AblationResult, ThresholdConfig } from './model';
import type { BrandMatchInfo, ParsedUrlResult } from './features';

export type ModelVerdict = 'Phishing' | 'Needs Review' | 'Not Flagged' | 'Dangerous Scheme' | 'Invalid';

export type AnalystDecision = 'confirmed_phishing' | 'confirmed_safe' | null;

export type ExplanationStatus = 'idle' | 'pending' | 'ready' | 'unavailable' | 'error';

export interface AnalystReview {
  decision: AnalystDecision;
  note: string;
  updatedAt?: string;
}

export interface ScanRow {
  id: string;
  rawUrl: string;
  normalizedUrl: string;
  defangedUrl: string;
  parsed: ParsedUrlResult;
  featureValues: number[] | null;
  featureByName: Record<string, number> | null;
  probability: number | null; // raw model score (unchanged by rule overrides); null for Dangerous Scheme / Invalid
  modelVerdict: ModelVerdict; // pure thresholded model bucket before any rule override
  verdict: ModelVerdict; // displayed bucket (may be overridden to 'Phishing' by brand rule)
  ruleOverride: string | null; // e.g. 'Rule: brand impersonation (looks like amazon)'
  brandMatch?: BrandMatchInfo | null;
  ablation: AblationResult | null;
  explanation: string | null;
  explanationStatus: ExplanationStatus;
  explanationError?: string;
  review: AnalystReview;
  duplicateCount: number;
}

export interface ScanSession {
  id: string;
  createdAt: string;
  updatedAt: string;
  modelId: string;
  modelName: string;
  thresholds: ThresholdConfig;
  rawInputCount: number;
  uniqueCount: number;
  duplicatesRemoved: number;
  truncatedByCap: boolean;
  rows: ScanRow[];
}

export type ExportFormat = 'csv' | 'json' | 'blocklist';

export type ExportScope =
  | 'all'
  | 'phishing_and_confirmed'
  | 'unreviewed_needs_review'
  | 'disagreements';

export interface ExportOptions {
  format: ExportFormat;
  scope: ExportScope;
  defangUrls: boolean;
}

export interface ReviewedTrainingRecord {
  normalizedUrl: string;
  rawUrl: string;
  label: 0 | 1; // 1 = phishing, 0 = safe
  addedAt: string;
  note?: string;
}
