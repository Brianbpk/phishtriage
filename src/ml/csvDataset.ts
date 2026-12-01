import Papa from 'papaparse';
import { parseAndClassifyInput } from '../core/urlParser';

export type LabelMapping = 'one_is_phishing' | 'one_is_safe';

export interface ParsedCsvRow {
  url: string;
  rawLabel: string;
  numericLabel: 0 | 1;
}

export interface ClassStructuralStats {
  count: number;
  avgUrlLength: number;
  avgPathDepth: number;
  bareHomepagePercent: number;
  leadingWwwPercent: number;
}

export interface DatasetHealthReport {
  totalRows: number;
  phishingCount: number;
  safeCount: number;
  phishingRatio: number;
  isImbalanced: boolean;
  phishingStats: ClassStructuralStats;
  safeStats: ClassStructuralStats;
  hasBareHomepageShortcutRisk: boolean;
  wwwDiffPercentagePoints: number;
  hasWwwShortcutRisk: boolean;
}

export interface ParsedCsvDataset {
  fileName: string;
  headers: string[];
  totalColumns: number;
  detectedUrlColumn: string;
  detectedLabelColumn: string;
  isPhiUsiilSchema: boolean;
  recommendedMapping: LabelMapping;
  rows: ParsedCsvRow[];
  skippedRows: number;
}

const PHIUSIIL_SIGNATURE_COLUMNS = new Set([
  'urllength',
  'domainlength',
  'isdomainip',
  'tldlegitimateprob',
  'urlcharprob',
  'noofsubdomains',
  'hasobfuscation',
  'lineofcode',
  'largestlinelength',
  'hastitle',
  'hasfavicon',
  'ishttps',
  'noofselfredirect',
]);

function findBestColumn(headers: string[], candidates: string[]): string {
  const lowerMap = new Map(headers.map((h) => [h.trim().toLowerCase(), h]));
  for (const c of candidates) {
    const match = lowerMap.get(c);
    if (match) return match;
  }
  // Partial match fallback
  for (const h of headers) {
    const lh = h.trim().toLowerCase();
    if (candidates.some((c) => lh.includes(c))) return h;
  }
  return headers[0] ?? '';
}

function parseBinaryRawLabel(raw: unknown): 0 | 1 | null {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim().toLowerCase();
  if (s === '1' || s === 'true' || s === 'phishing' || s === 'malicious' || s === 'bad') {
    return 1;
  }
  if (s === '0' || s === 'false' || s === 'safe' || s === 'legitimate' || s === 'benign' || s === 'good') {
    return 0;
  }
  return null;
}

/**
 * Streams a CSV File or string via PapaParse, strictly reading ONLY the selected URL and label columns
 * and ignoring all extra columns (such as PhiUSIIL's 52 HTML/DOM columns).
 */
export function parseTrainingCsv(
  source: File | string,
  fileName: string,
  overrideColumns?: { urlColumn?: string; labelColumn?: string }
): Promise<ParsedCsvDataset> {
  return new Promise((resolve, reject) => {
    let headers: string[] = [];
    let urlCol = overrideColumns?.urlColumn ?? '';
    let labelCol = overrideColumns?.labelColumn ?? '';
    let isPhiUsiilSchema = false;

    const rows: ParsedCsvRow[] = [];
    let skippedRows = 0;

    Papa.parse<Record<string, unknown>>(source, {
      header: true,
      skipEmptyLines: true,
      worker: false,
      step: (result) => {
        if (headers.length === 0 && result.meta.fields && result.meta.fields.length > 0) {
          headers = result.meta.fields.filter(Boolean);
          const lowerHeaders = headers.map((h) => h.trim().toLowerCase());
          const phiMatches = lowerHeaders.filter((h) => PHIUSIIL_SIGNATURE_COLUMNS.has(h)).length;
          isPhiUsiilSchema = headers.length > 20 || phiMatches >= 3;

          if (!urlCol || !headers.includes(urlCol)) {
            urlCol = findBestColumn(headers, ['url', 'raw_url', 'link', 'uri', 'domain']);
          }
          if (!labelCol || !headers.includes(labelCol)) {
            labelCol = findBestColumn(headers, ['label', 'class', 'target', 'is_phishing', 'status', 'y']);
          }
        }

        const record = result.data;
        if (!record || !urlCol || !labelCol) return;

        const rawUrl = record[urlCol];
        const rawLabel = record[labelCol];

        const urlStr = typeof rawUrl === 'string' ? rawUrl.trim() : String(rawUrl ?? '').trim();
        const numericLabel = parseBinaryRawLabel(rawLabel);

        if (!urlStr || numericLabel === null) {
          skippedRows++;
          return;
        }

        rows.push({
          url: urlStr,
          rawLabel: String(rawLabel ?? '').trim(),
          numericLabel,
        });
      },
      complete: () => {
        if (headers.length === 0) {
          reject(new Error('CSV appears empty or missing a header row.'));
          return;
        }
        resolve({
          fileName,
          headers,
          totalColumns: headers.length,
          detectedUrlColumn: urlCol,
          detectedLabelColumn: labelCol,
          isPhiUsiilSchema,
          recommendedMapping: isPhiUsiilSchema ? 'one_is_safe' : 'one_is_phishing',
          rows,
          skippedRows,
        });
      },
      error: (err) => {
        reject(new Error(`CSV parse failed: ${err.message}`));
      },
    });
  });
}

export function applyLabelMapping(
  rows: readonly ParsedCsvRow[],
  mapping: LabelMapping
): Array<{ url: string; label: 0 | 1 }> {
  return rows.map((r) => ({
    url: r.url,
    label: mapping === 'one_is_phishing' ? r.numericLabel : r.numericLabel === 1 ? 0 : 1,
  }));
}

/**
 * Computes class balance and per-class structural stats (avg URL length, avg path depth, % bare homepages)
 * to warn analysts about dataset shortcut bias (e.g., Safe URLs being mostly bare homepages).
 */
export function computeDatasetHealth(
  mappedRows: ReadonlyArray<{ url: string; label: 0 | 1 }>
): DatasetHealthReport {
  let phishCount = 0;
  let phishLenSum = 0;
  let phishDepthSum = 0;
  let phishBareCount = 0;
  let phishWwwCount = 0;

  let safeCount = 0;
  let safeLenSum = 0;
  let safeDepthSum = 0;
  let safeBareCount = 0;
  let safeWwwCount = 0;

  // Sample up to 6,000 rows evenly if dataset is massive so UI preview stays instantaneous
  const stride = mappedRows.length > 6000 ? Math.ceil(mappedRows.length / 6000) : 1;

  for (let i = 0; i < mappedRows.length; i += stride) {
    const row = mappedRows[i];
    const parsed = parseAndClassifyInput(row.url);
    if (parsed.category !== 'web') continue;

    const urlLen = parsed.schemelessUrl.length;
    const pathSegments = parsed.pathname.split('/').filter(Boolean);
    const depth = pathSegments.length;
    const isBare = parsed.pathname === '' ? 1 : 0;
    const hasWww = parsed.hadLeadingWww ? 1 : 0;

    if (row.label === 1) {
      phishCount++;
      phishLenSum += urlLen;
      phishDepthSum += depth;
      phishBareCount += isBare;
      phishWwwCount += hasWww;
    } else {
      safeCount++;
      safeLenSum += urlLen;
      safeDepthSum += depth;
      safeBareCount += isBare;
      safeWwwCount += hasWww;
    }
  }

  const totalCount = mappedRows.length;
  const totalPhish = mappedRows.filter((r) => r.label === 1).length;
  const totalSafe = totalCount - totalPhish;
  const phishingRatio = totalCount > 0 ? totalPhish / totalCount : 0;

  const phishingStats: ClassStructuralStats = {
    count: totalPhish,
    avgUrlLength: phishCount > 0 ? phishLenSum / phishCount : 0,
    avgPathDepth: phishCount > 0 ? phishDepthSum / phishCount : 0,
    bareHomepagePercent: phishCount > 0 ? (phishBareCount / phishCount) * 100 : 0,
    leadingWwwPercent: phishCount > 0 ? (phishWwwCount / phishCount) * 100 : 0,
  };

  const safeStats: ClassStructuralStats = {
    count: totalSafe,
    avgUrlLength: safeCount > 0 ? safeLenSum / safeCount : 0,
    avgPathDepth: safeCount > 0 ? safeDepthSum / safeCount : 0,
    bareHomepagePercent: safeCount > 0 ? (safeBareCount / safeCount) * 100 : 0,
    leadingWwwPercent: safeCount > 0 ? (safeWwwCount / safeCount) * 100 : 0,
  };

  // Warn whenever more than 90% of either class's URLs are bare homepages, regardless of the other class
  const hasBareHomepageShortcutRisk =
    (safeCount > 0 && safeStats.bareHomepagePercent > 90) ||
    (phishCount > 0 && phishingStats.bareHomepagePercent > 90);

  const wwwDiffPercentagePoints = Math.abs(
    safeStats.leadingWwwPercent - phishingStats.leadingWwwPercent
  );
  const hasWwwShortcutRisk = wwwDiffPercentagePoints > 30;

  return {
    totalRows: totalCount,
    phishingCount: totalPhish,
    safeCount: totalSafe,
    phishingRatio,
    isImbalanced: totalCount > 0 && (phishingRatio < 0.35 || phishingRatio > 0.65),
    phishingStats,
    safeStats,
    hasBareHomepageShortcutRisk,
    wwwDiffPercentagePoints,
    hasWwwShortcutRisk,
  };
}

/**
 * Attempts to fetch /starter-data/phiusiil-sample-2000.csv from public/.
 * Guards against Vite SPA fallback returning index.html with HTTP 200.
 */
export async function fetchStarterDatasetCsv(): Promise<string | null> {
  try {
    const res = await fetch('/starter-data/phiusiil-sample-2000.csv', { cache: 'no-store' });
    if (!res.ok) return null;
    const contentType = res.headers.get('content-type') ?? '';
    if (contentType.toLowerCase().includes('text/html')) return null;

    const text = await res.text();
    const trimmed = text.trim();
    if (!trimmed || trimmed.startsWith('<!doctype') || trimmed.startsWith('<html') || trimmed.startsWith('<!DOCTYPE')) {
      return null;
    }
    const firstLine = trimmed.split(/\r?\n/)[0] ?? '';
    if (!firstLine.includes(',')) return null;
    return trimmed;
  } catch {
    return null;
  }
}
