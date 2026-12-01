import type {
  BrandMatchInfo,
  FeatureConfig,
  FeatureDefinition,
  FeatureVector,
  ParsedUrlResult,
} from '../types/features';
import { parseAndClassifyInput } from './urlParser';

export const FEATURE_VERSION = '1.2.0';

/**
 * Count and length features transformed via Math.log1p(x) prior to StandardScaler
 * so the MLP cannot carve brittle step thresholds on exact character counts.
 */
export const LOG1P_FEATURE_NAMES: ReadonlySet<string> = new Set([
  'urlLength',
  'domainLength',
  'pathDepth',
  'queryParamCount',
  'hyphenCount',
  'digitCount',
  'specialCharCount',
  'rawPercentEncodedCount',
]);

export function transformFeatureForScaling(featureName: string, rawValue: number): number {
  if (LOG1P_FEATURE_NAMES.has(featureName)) {
    return Math.log1p(Math.max(0, rawValue));
  }
  return rawValue;
}

export const DEFAULT_FEATURE_CONFIG: FeatureConfig = {
  suspiciousTlds: [
    'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'work', 'click', 'link',
    'buzz', 'fit', 'loan', 'men', 'icu', 'vip', 'cyou', 'cfd', 'sbs', 'rest',
    'monster', 'cam', 'club', 'online', 'site', 'shop', 'live', 'support', 'info', 'biz',
  ],
  brandTargets: [
    'paypal', 'apple', 'microsoft', 'google', 'amazon', 'netflix', 'facebook',
    'instagram', 'whatsapp', 'linkedin', 'dropbox', 'docusign', 'adobe', 'chase',
    'wellsfargo', 'bankofamerica', 'citibank', 'usbank', 'hsbc', 'barclays',
    'americanexpress', 'sparkasse', 'shopee', 'dhl', 'fedex', 'usps', 'ups',
    'coinbase', 'binance', 'metamask', 'steam', 'roblox', 'discord', 'icloud',
    'outlook', 'office365', 'spotify', 'yahoo', 'ebay', 'walmart', 'irs',
  ],
  urlShorteners: [
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly',
    'adf.ly', 'bit.do', 'mcaf.ee', 'su.pr', 'rebrand.ly', 'cutt.ly', 'rb.gy',
    'shorturl.at', 'tiny.cc', 'bl.ink', 's.id', 'clck.ru', 'v.gd', 'x.co',
  ],
  suspiciousKeywords: [
    'login', 'verify', 'secure', 'account', 'update',
    'signin', 'banking', 'confirm', 'password', 'wallet',
  ],
  brandImpersonationRuleOverride: true,
};

/**
 * Single source of truth for the primary lexical features (23 features, protocol & explicit scheme excluded).
 * All tensor shapes (scaler arrays, Dense input shape [N], ablation batch [N + 1, N])
 * derive strictly from FEATURE_DEFINITIONS.length.
 */
export const FEATURE_DEFINITIONS: readonly FeatureDefinition[] = [
  {
    name: 'rawPercentEncodedCount',
    label: 'Raw Percent-Encoded Count',
    stage: 'raw',
    description: 'Count of %XX percent-encoded byte sequences in the raw URL before decoding.',
  },
  {
    name: 'rawUppercaseRatio',
    label: 'Raw Uppercase Ratio',
    stage: 'raw',
    description: 'Ratio of A–Z characters to total alphabetic characters prior to normalization.',
  },
  {
    name: 'isIpHost',
    label: 'IP Address Host',
    stage: 'normalized',
    description: '1 if host is dotted IPv4, 32-bit decimal IP, 0x hex IP, or IPv6.',
  },
  {
    name: 'hasPunycode',
    label: 'Punycode (xn--) Host',
    stage: 'normalized',
    description: '1 if the hostname contains an IDN Punycode xn-- label.',
  },
  {
    name: 'hasNonAscii',
    label: 'Non-ASCII Host',
    stage: 'normalized',
    description: '1 if non-ASCII characters appear in the raw or Unicode hostname.',
  },
  {
    name: 'hasMixedScript',
    label: 'Mixed Unicode Scripts',
    stage: 'normalized',
    description: '1 if a domain label mixes Latin with Cyrillic, Greek, or another Unicode script.',
  },
  {
    name: 'hasAtSymbol',
    label: 'Userinfo (@) in Authority',
    stage: 'normalized',
    description: '1 if userinfo precedes @ in the URL authority (credential/host obfuscation).',
  },
  {
    name: 'hasDoubleSlashInPath',
    label: 'Double Slash in Path',
    stage: 'normalized',
    description: '1 if // appears in the URL path after the authority.',
  },
  {
    name: 'urlLength',
    label: 'Schemeless URL Length',
    stage: 'normalized',
    description: 'Character length of hostname + port + path + query + fragment (no scheme; log1p scaled).',
    unit: 'chars',
  },
  {
    name: 'domainLength',
    label: 'Hostname Length',
    stage: 'normalized',
    description: 'Character length of the normalized hostname without leading www. (log1p scaled).',
    unit: 'chars',
  },
  {
    name: 'subdomainDepth',
    label: 'Subdomain Depth',
    stage: 'normalized',
    description: 'Number of dot-separated subdomain labels preceding the registered domain.',
  },
  {
    name: 'dotCountInHost',
    label: 'Dots in Hostname',
    stage: 'normalized',
    description: 'Total count of dot (.) characters in the hostname.',
  },
  {
    name: 'pathDepth',
    label: 'Path Segment Depth',
    stage: 'normalized',
    description: 'Number of non-empty slash-separated path segments (log1p scaled).',
  },
  {
    name: 'queryParamCount',
    label: 'Query Parameter Count',
    stage: 'normalized',
    description: 'Number of query parameters remaining after stripping tracking params (log1p scaled).',
  },
  {
    name: 'domainShannonEntropy',
    label: 'Hostname Shannon Entropy',
    stage: 'normalized',
    description: 'Shannon character entropy (bits) of the normalized hostname.',
    unit: 'bits',
  },
  {
    name: 'hyphenCount',
    label: 'Hyphen Count',
    stage: 'normalized',
    description: 'Count of hyphen (-) characters in the schemeless URL (log1p scaled).',
  },
  {
    name: 'digitCount',
    label: 'Digit Count',
    stage: 'normalized',
    description: 'Count of numeric digits (0–9) in the schemeless URL (log1p scaled).',
  },
  {
    name: 'specialCharCount',
    label: 'Special Character Count',
    stage: 'normalized',
    description: 'Count of ?, &, =, _, ~, $, !, * in the schemeless URL (log1p scaled).',
  },
  {
    name: 'suspiciousKeywordCount',
    label: 'Suspicious Keyword Matches',
    stage: 'normalized',
    description: 'Count of phishing-associated keywords matched in the URL.',
  },
  {
    name: 'isSuspiciousTld',
    label: 'Suspicious TLD',
    stage: 'normalized',
    description: '1 if the public suffix matches the configured suspicious TLD list.',
  },
  {
    name: 'isUrlShortener',
    label: 'URL Shortener Domain',
    stage: 'normalized',
    description: '1 if the registered domain matches the configured URL shortener list.',
  },
  {
    name: 'isBrandLookalike',
    label: 'Brand Lookalike Domain',
    stage: 'normalized',
    description: '1 if domain mimics a target brand via homoglyphs or edit distance 1–2 (exact brand scores 0).',
  },
  {
    name: 'brandInSubdomainOrPath',
    label: 'Brand in Subdomain or Path',
    stage: 'normalized',
    description: '1 if a target brand appears in the subdomain or path on an unrelated registered domain.',
  },
] as const;

export const PROTOCOL_FEATURE_DEFINITION: FeatureDefinition = {
  name: 'isHttps',
  label: 'Uses HTTPS Protocol',
  stage: 'protocol',
  description: '1 if original scheme was https://, else 0 (benchmark protocol-included set only).',
};

export function getFeatureDefinitions(includeProtocol = false): FeatureDefinition[] {
  return includeProtocol
    ? [...FEATURE_DEFINITIONS, PROTOCOL_FEATURE_DEFINITION]
    : [...FEATURE_DEFINITIONS];
}

export function computeShannonEntropy(str: string): number {
  if (!str.length) return 0;
  const counts = new Map<string, number>();
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    counts.set(ch, (counts.get(ch) ?? 0) + 1);
  }
  let entropy = 0;
  const len = str.length;
  for (const count of counts.values()) {
    const p = count / len;
    entropy -= p * Math.log2(p);
  }
  return entropy;
}

export function levenshteinDistance(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  if (Math.abs(m - n) > 2) return Math.abs(m - n); // early exit since we only care about <= 2

  let prev = new Array<number>(n + 1);
  let curr = new Array<number>(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function normalizeHomoglyphs(input: string): string {
  return input
    .toLowerCase()
    .replace(/0/g, 'o')
    .replace(/1/g, 'l')
    .replace(/rn/g, 'm')
    .replace(/vv/g, 'w');
}

function detectBrandLookalike(
  domainWithoutSuffix: string,
  brandTargets: string[]
): { matched: number; brand: string | null } {
  const candidate = domainWithoutSuffix.toLowerCase().trim();
  if (!candidate) return { matched: 0, brand: null };

  const cleanBrands = brandTargets
    .map((b) => b.toLowerCase().trim())
    .filter(Boolean);

  // Real brand exact match ALWAYS scores 0
  if (cleanBrands.includes(candidate)) {
    return { matched: 0, brand: null };
  }

  const homoglyphNormalized = normalizeHomoglyphs(candidate);

  // Rule (a): homoglyph-normalized form exactly equals a target brand (checked first for highest precision)
  for (const brand of cleanBrands) {
    if (homoglyphNormalized === brand) {
      return { matched: 1, brand };
    }
  }

  // Rule (b): Levenshtein edit distance 1 or 2 for brands with >= 5 characters (prefer closest match)
  let bestBrand: string | null = null;
  let bestDist = Infinity;
  for (const brand of cleanBrands) {
    if (brand.length >= 5) {
      const dist = levenshteinDistance(candidate, brand);
      if ((dist === 1 || dist === 2) && dist < bestDist) {
        bestDist = dist;
        bestBrand = brand;
      }
    }
  }

  if (bestBrand) {
    return { matched: 1, brand: bestBrand };
  }

  return { matched: 0, brand: null };
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function detectBrandInSubdomainOrPath(
  parsed: ParsedUrlResult,
  brandTargets: string[]
): { matched: number; brand: string | null } {
  const domainCore = parsed.domainWithoutSuffix.toLowerCase();
  const subLower = parsed.subdomain.toLowerCase();
  const pathLower = parsed.pathname.toLowerCase();
  if (!subLower && !pathLower) return { matched: 0, brand: null };

  const haystack = `${subLower} ${pathLower}`;

  for (const rawBrand of brandTargets) {
    const brand = rawBrand.toLowerCase().trim();
    if (!brand) continue;
    // Skip if registered domain actually belongs to this brand
    if (domainCore === brand) continue;

    if (brand.length >= 5) {
      if (haystack.includes(brand)) return { matched: 1, brand };
    } else {
      // Short brands (< 5 chars like dhl, ups, irs): require non-alphanumeric delimiter to avoid false positives
      const tokenRe = new RegExp(`(^|[^a-z0-9])${escapeRegExp(brand)}([^a-z0-9]|$)`);
      if (tokenRe.test(haystack)) return { matched: 1, brand };
    }
  }

  return { matched: 0, brand: null };
}

/**
 * Formats the display/export label for the brand impersonation rule override.
 */
export function formatBrandRuleOverride(
  brandMatch: BrandMatchInfo | null | undefined,
  featureByName: Record<string, number> | null | undefined
): string | null {
  const isLookalike = (featureByName?.isBrandLookalike ?? 0) === 1;
  const isInSubOrPath = (featureByName?.brandInSubdomainOrPath ?? 0) === 1;
  if (!isLookalike && !isInSubOrPath && !brandMatch) return null;

  if (brandMatch?.matchedBrand) {
    if (brandMatch.matchType === 'lookalike') {
      return `Rule: brand impersonation (looks like ${brandMatch.matchedBrand})`;
    }
    if (brandMatch.matchType === 'both') {
      const look = brandMatch.lookalikeBrand ?? brandMatch.matchedBrand;
      return `Rule: brand impersonation (looks like ${look})`;
    }
    return `Rule: brand impersonation (mentions ${brandMatch.matchedBrand} in subdomain/path)`;
  }

  return 'Rule: brand impersonation';
}

export function extractFeatures(
  input: string | ParsedUrlResult,
  config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
  includeProtocol = false
): FeatureVector | null {
  const parsed = typeof input === 'string' ? parseAndClassifyInput(input) : input;
  if (parsed.category !== 'web') {
    return null;
  }

  // Strictly scheme-free URL (hostname + port + path + query + fragment)
  const schemelessUrl = parsed.schemelessUrl;
  const schemelessLower = schemelessUrl.toLowerCase();
  const hostname = parsed.hostname;

  const subdomainDepth = parsed.subdomain
    ? parsed.subdomain.split('.').filter(Boolean).length
    : 0;

  const dotCountInHost = (hostname.match(/\./g) ?? []).length;

  const pathSegments = parsed.pathname.split('/').filter(Boolean);
  const pathDepth = pathSegments.length;

  const hasDoubleSlashInPath = parsed.pathname.includes('//') ? 1 : 0;

  const queryParamCount = parsed.queryParams.length;

  const domainShannonEntropy = computeShannonEntropy(hostname);

  const hyphenCount = (schemelessUrl.match(/-/g) ?? []).length;
  const digitCount = (schemelessUrl.match(/[0-9]/g) ?? []).length;
  const specialCharCount = (schemelessUrl.match(/[?&=~$_!*]/g) ?? []).length;

  let suspiciousKeywordCount = 0;
  for (const kw of config.suspiciousKeywords) {
    const cleanKw = kw.toLowerCase().trim();
    if (cleanKw && schemelessLower.includes(cleanKw)) {
      suspiciousKeywordCount += 1;
    }
  }

  const suffixLower = parsed.publicSuffix.toLowerCase();
  const tldSet = new Set(config.suspiciousTlds.map((t) => t.toLowerCase().replace(/^\./, '').trim()));
  const lastLabel = hostname.split('.').pop()?.toLowerCase() ?? '';
  const isSuspiciousTld =
    (suffixLower && tldSet.has(suffixLower)) || (!parsed.isIpHost && lastLabel && tldSet.has(lastLabel))
      ? 1
      : 0;

  const shortenerSet = new Set(config.urlShorteners.map((s) => s.toLowerCase().trim()));
  const isUrlShortener =
    shortenerSet.has(parsed.registeredDomain.toLowerCase()) || shortenerSet.has(hostname) ? 1 : 0;

  const lookalikeResult = parsed.isIpHost
    ? { matched: 0, brand: null }
    : detectBrandLookalike(parsed.domainWithoutSuffix, config.brandTargets);
  const isBrandLookalike = lookalikeResult.matched;

  const subOrPathResult = detectBrandInSubdomainOrPath(parsed, config.brandTargets);
  const brandInSubdomainOrPath = subOrPathResult.matched;

  let brandMatch: BrandMatchInfo | undefined;
  if (lookalikeResult.brand && subOrPathResult.brand) {
    brandMatch = {
      matchedBrand: lookalikeResult.brand,
      matchType: 'both',
      lookalikeBrand: lookalikeResult.brand,
      subdomainOrPathBrand: subOrPathResult.brand,
    };
  } else if (lookalikeResult.brand) {
    brandMatch = {
      matchedBrand: lookalikeResult.brand,
      matchType: 'lookalike',
      lookalikeBrand: lookalikeResult.brand,
    };
  } else if (subOrPathResult.brand) {
    brandMatch = {
      matchedBrand: subOrPathResult.brand,
      matchType: 'subdomain_or_path',
      subdomainOrPathBrand: subOrPathResult.brand,
    };
  }

  const byName: Record<string, number> = {
    rawPercentEncodedCount: parsed.rawPercentEncodedCount,
    rawUppercaseRatio: Number(parsed.rawUppercaseRatio.toFixed(6)),
    isIpHost: parsed.isIpHost ? 1 : 0,
    hasPunycode: parsed.hasPunycode ? 1 : 0,
    hasNonAscii: parsed.hasNonAscii ? 1 : 0,
    hasMixedScript: parsed.hasMixedScript ? 1 : 0,
    hasAtSymbol: parsed.hasUserinfo ? 1 : 0,
    hasDoubleSlashInPath,
    urlLength: schemelessUrl.length,
    domainLength: hostname.length,
    subdomainDepth,
    dotCountInHost,
    pathDepth,
    queryParamCount,
    domainShannonEntropy: Number(domainShannonEntropy.toFixed(6)),
    hyphenCount,
    digitCount,
    specialCharCount,
    suspiciousKeywordCount,
    isSuspiciousTld,
    isUrlShortener,
    isBrandLookalike,
    brandInSubdomainOrPath,
  };

  if (includeProtocol) {
    byName.isHttps = parsed.isHttps;
  }

  const defs = getFeatureDefinitions(includeProtocol);
  const featureNames = defs.map((d) => d.name);
  const values = featureNames.map((name) => byName[name] ?? 0);

  return {
    values,
    byName,
    featureNames,
    parsed,
    brandMatch,
  };
}
