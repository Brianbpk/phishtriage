import type { ModelBundle } from '../types/model';
import type { ExportOptions, ExportScope, ScanRow, ScanSession } from '../types/triage';
import { defangUrl, sanitizeCsvCell } from './defang';
import { FEATURE_VERSION } from './featureExtractor';

export function isRowDisagreement(row: ScanRow): boolean {
  if (!row.review.decision) return false;
  if (row.verdict === 'Phishing' && row.review.decision === 'confirmed_safe') return true;
  if (
    (row.verdict === 'Not Flagged' || (row.verdict as string) === 'Safe') &&
    row.review.decision === 'confirmed_phishing'
  ) {
    return true;
  }
  return false;
}

export function filterRowsByScope(rows: ScanRow[], scope: ExportScope): ScanRow[] {
  switch (scope) {
    case 'all':
      return rows;
    case 'phishing_and_confirmed':
      return rows.filter(
        (r) =>
          (r.verdict === 'Phishing' && r.review.decision !== 'confirmed_safe') ||
          r.review.decision === 'confirmed_phishing'
      );
    case 'unreviewed_needs_review':
      return rows.filter((r) => r.verdict === 'Needs Review' && r.review.decision === null);
    case 'disagreements':
      return rows.filter(isRowDisagreement);
  }
}

function formatDecisionLabel(decision: ScanRow['review']['decision']): string {
  if (decision === 'confirmed_phishing') return 'Confirmed Phishing';
  if (decision === 'confirmed_safe') return 'Confirmed Safe';
  return 'Unreviewed';
}

function formatTop3Features(row: ScanRow): string {
  if (!row.ablation || row.ablation.top3.length === 0) return '';
  return row.ablation.top3
    .map((f) => `${f.name}=${f.value} (${f.impact >= 0 ? '+' : ''}${f.impact.toFixed(2)} log-odds)`)
    .join('; ');
}

export interface BuiltExport {
  content: string;
  filename: string;
  mimeType: string;
  rowCount: number;
}

export function buildExport(
  session: ScanSession,
  options: ExportOptions,
  modelBundle: ModelBundle | null
): BuiltExport {
  const scopedRows = filterRowsByScope(session.rows, options.scope);
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const modelName = modelBundle?.name ?? session.modelName;
  const featureVersion = modelBundle?.featureVersion ?? FEATURE_VERSION;

  const metadata = {
    modelName,
    featureVersion,
    isDemoModel: modelBundle?.isDemo ?? false,
    thresholds: {
      notFlaggedMax: session.thresholds.safeMax,
      phishingMin: session.thresholds.phishingMin,
    },
    scanTimestamp: session.createdAt,
    exportedAt: new Date().toISOString(),
    scope: options.scope,
    defanged: options.format === 'blocklist' ? false : options.defangUrls,
    totalScannedRows: session.rows.length,
    exportedRowCount: scopedRows.length,
  };

  if (options.format === 'blocklist') {
    // Raw-domain .txt blocklist always uses raw (non-defanged) hostnames
    const domains = new Set<string>();
    for (const row of scopedRows) {
      if (row.parsed.category === 'web' && row.parsed.hostname) {
        domains.add(row.parsed.hostname.toLowerCase());
      }
    }
    const sortedDomains = [...domains].sort();
    const lines = [
      `# PhishTriage Raw Domain Blocklist`,
      `# Model: ${modelName} (featureVersion ${featureVersion})`,
      `# Thresholds: Not Flagged < ${session.thresholds.safeMax.toFixed(2)} | Phishing > ${session.thresholds.phishingMin.toFixed(2)}`,
      `# Scan Timestamp: ${session.createdAt}`,
      `# Scope: ${options.scope} | Exported Rows: ${scopedRows.length} | Unique Domains: ${sortedDomains.length}`,
      '',
      ...sortedDomains,
    ];
    return {
      content: `${lines.join('\n')}\n`,
      filename: `phishtriage-blocklist-${options.scope}-${stamp}.txt`,
      mimeType: 'text/plain;charset=utf-8',
      rowCount: sortedDomains.length,
    };
  }

  if (options.format === 'json') {
    const serializedRows = scopedRows.map((row) => ({
      originalUrl: options.defangUrls ? defangUrl(row.rawUrl) : row.rawUrl,
      normalizedUrl: options.defangUrls ? defangUrl(row.normalizedUrl) : row.normalizedUrl,
      verdict: row.verdict,
      modelVerdict: row.modelVerdict ?? row.verdict,
      ruleOverride: row.ruleOverride ?? null,
      matchedBrand: row.brandMatch?.matchedBrand ?? null,
      confidence: row.probability !== null ? Number(row.probability.toFixed(4)) : null,
      top3Features: row.ablation?.top3.map((f) => ({
        name: f.name,
        label: f.label,
        value: f.value,
        impact: Number(f.impact.toFixed(4)),
      })) ?? [],
      geminiExplanation: row.explanation ?? '',
      analystDecision: formatDecisionLabel(row.review.decision),
      analystNote: row.review.note ?? '',
    }));

    return {
      content: JSON.stringify({ metadata, rows: serializedRows }, null, 2),
      filename: `phishtriage-export-${options.scope}-${stamp}.json`,
      mimeType: 'application/json;charset=utf-8',
      rowCount: serializedRows.length,
    };
  }

  // CSV format with metadata header comments and strict formula-injection escaping
  const metaLines = [
    `# PhishTriage Scan Export`,
    `# Model: ${modelName} | Feature Version: ${featureVersion} | Thresholds: Not Flagged < ${session.thresholds.safeMax.toFixed(2)}, Phishing > ${session.thresholds.phishingMin.toFixed(2)}`,
    `# Scan Timestamp: ${session.createdAt} | Scope: ${options.scope} | Exported Rows: ${scopedRows.length} / ${session.rows.length} | Defanged: ${options.defangUrls}`,
  ];

  const headers = [
    'original_url',
    'normalized_url',
    'verdict',
    'modelVerdict',
    'ruleOverride',
    'confidence',
    'top_3_features',
    'gemini_explanation',
    'analyst_decision',
    'analyst_note',
  ];

  const csvRows = scopedRows.map((row) => {
    const orig = options.defangUrls ? defangUrl(row.rawUrl) : row.rawUrl;
    const norm = options.defangUrls ? defangUrl(row.normalizedUrl) : row.normalizedUrl;
    const conf = row.probability !== null ? row.probability.toFixed(4) : '';
    return [
      sanitizeCsvCell(orig),
      sanitizeCsvCell(norm),
      sanitizeCsvCell(row.verdict),
      sanitizeCsvCell(row.modelVerdict ?? row.verdict),
      sanitizeCsvCell(row.ruleOverride ?? ''),
      sanitizeCsvCell(conf),
      sanitizeCsvCell(formatTop3Features(row)),
      sanitizeCsvCell(row.explanation ?? ''),
      sanitizeCsvCell(formatDecisionLabel(row.review.decision)),
      sanitizeCsvCell(row.review.note ?? ''),
    ].join(',');
  });

  return {
    content: `${[...metaLines, headers.join(','), ...csvRows].join('\n')}\n`,
    filename: `phishtriage-export-${options.scope}-${stamp}.csv`,
    mimeType: 'text/csv;charset=utf-8',
    rowCount: scopedRows.length,
  };
}
