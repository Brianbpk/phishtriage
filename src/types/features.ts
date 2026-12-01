export type SchemeCategory = 'web' | 'dangerous_scheme' | 'invalid';

export interface FeatureConfig {
  suspiciousTlds: string[];
  brandTargets: string[];
  urlShorteners: string[];
  suspiciousKeywords: string[];
  brandImpersonationRuleOverride: boolean;
}

export interface FeatureDefinition {
  name: string;
  label: string;
  stage: 'raw' | 'normalized' | 'protocol';
  description: string;
  unit?: string;
}

export interface ParsedUrlResult {
  rawInput: string;
  workingInput: string;
  category: SchemeCategory;
  reason?: string;
  isTruncated: boolean;
  isInternal: boolean;
  internalReason?: string;
  isOutOfDistribution: boolean;

  // Stage 1 raw metadata
  hasExplicitScheme: number;
  originalScheme: string;
  isHttps: number;
  rawPercentEncodedCount: number;
  rawUppercaseRatio: number;

  // Stage 2 normalized components
  normalizedUrl: string;
  schemelessUrl: string;
  displayUrl: string;
  rawHost: string;
  displayHostname: string;
  hadLeadingWww: boolean;
  hostname: string;
  unicodeHostname: string;
  punycodeHostname: string;
  hasUserinfo: boolean;
  port: string;
  pathname: string;
  queryParams: Array<[string, string]>;
  strippedTrackingParams: string[];

  // PSL & IDN inspection
  registeredDomain: string;
  domainWithoutSuffix: string;
  publicSuffix: string;
  subdomain: string;
  isIpHost: boolean;
  ipType?: 'ipv4' | 'decimal_ipv4' | 'hex_ipv4' | 'ipv6';
  hasPunycode: boolean;
  hasNonAscii: boolean;
  hasMixedScript: boolean;
  detectedScripts: string[];
  hadMalformedPercent: boolean;
}

export interface BrandMatchInfo {
  matchedBrand: string;
  matchType: 'lookalike' | 'subdomain_or_path' | 'both';
  lookalikeBrand?: string;
  subdomainOrPathBrand?: string;
}

export interface FeatureVector {
  values: number[];
  byName: Record<string, number>;
  featureNames: string[];
  parsed: ParsedUrlResult;
  brandMatch?: BrandMatchInfo;
}
