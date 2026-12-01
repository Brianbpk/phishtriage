import { parse as parseTld } from 'tldts';
import type { ParsedUrlResult } from '../types/features';

const MAX_LEXICAL_LENGTH = 2048;

const DANGEROUS_SCHEMES = ['javascript', 'data', 'vbscript', 'file'] as const;
const TRACKING_EXACT = new Set(['fbclid', 'gclid']);

// --- RFC 3492 Punycode decoder (pure TypeScript for browser & Web Worker reliability) ---
const PUNY_BASE = 36;
const PUNY_TMIN = 1;
const PUNY_TMAX = 26;
const PUNY_SKEW = 38;
const PUNY_DAMP = 700;
const PUNY_INITIAL_BIAS = 72;
const PUNY_INITIAL_N = 128;

function punyAdapt(delta: number, numPoints: number, firstTime: boolean): number {
  let d = firstTime ? Math.floor(delta / PUNY_DAMP) : delta >> 1;
  d += Math.floor(d / numPoints);
  let k = 0;
  while (d > ((PUNY_BASE - PUNY_TMIN) * PUNY_TMAX) >> 1) {
    d = Math.floor(d / (PUNY_BASE - PUNY_TMIN));
    k += PUNY_BASE;
  }
  return Math.floor(k + ((PUNY_BASE - PUNY_TMIN + 1) * d) / (d + PUNY_SKEW));
}

function basicToDigit(codePoint: number): number {
  if (codePoint >= 0x30 && codePoint <= 0x39) return 26 + (codePoint - 0x30); // 0-9
  if (codePoint >= 0x41 && codePoint <= 0x5a) return codePoint - 0x41; // A-Z
  if (codePoint >= 0x61 && codePoint <= 0x7a) return codePoint - 0x61; // a-z
  return PUNY_BASE;
}

function decodePunycodeLabel(input: string): string {
  const output: number[] = [];
  const inputLength = input.length;
  let i = 0;
  let n = PUNY_INITIAL_N;
  let bias = PUNY_INITIAL_BIAS;

  let basic = input.lastIndexOf('-');
  if (basic < 0) basic = 0;

  for (let j = 0; j < basic; j++) {
    const code = input.charCodeAt(j);
    if (code >= 0x80) return input; // invalid basic code point
    output.push(code);
  }

  for (let index = basic > 0 ? basic + 1 : 0; index < inputLength; ) {
    const oldi = i;
    let w = 1;
    for (let k = PUNY_BASE; ; k += PUNY_BASE) {
      if (index >= inputLength) return input; // truncated
      const digit = basicToDigit(input.charCodeAt(index++));
      if (digit >= PUNY_BASE) return input; // invalid digit
      i += digit * w;
      const t = k <= bias ? PUNY_TMIN : k >= bias + PUNY_TMAX ? PUNY_TMAX : k - bias;
      if (digit < t) break;
      w *= PUNY_BASE - t;
    }

    const outLen = output.length + 1;
    bias = punyAdapt(i - oldi, outLen, oldi === 0);
    n += Math.floor(i / outLen);
    i %= outLen;
    if (n > 0x10ffff) return input;
    output.splice(i++, 0, n);
  }

  try {
    return String.fromCodePoint(...output);
  } catch {
    return input;
  }
}

export function punycodeDomainToUnicode(domain: string): string {
  return domain
    .split('.')
    .map((label) => {
      if (label.toLowerCase().startsWith('xn--')) {
        const decoded = decodePunycodeLabel(label.slice(4));
        return decoded || label;
      }
      return label;
    })
    .join('.');
}

// --- Unicode script auditing for homograph detection ---
const SCRIPT_TESTS: Array<{ name: string; regex: RegExp }> = [
  { name: 'Latin', regex: /\p{Script=Latin}/u },
  { name: 'Cyrillic', regex: /\p{Script=Cyrillic}/u },
  { name: 'Greek', regex: /\p{Script=Greek}/u },
  { name: 'Hebrew', regex: /\p{Script=Hebrew}/u },
  { name: 'Arabic', regex: /\p{Script=Arabic}/u },
  { name: 'Han', regex: /\p{Script=Han}/u },
  { name: 'Hiragana', regex: /\p{Script=Hiragana}/u },
  { name: 'Katakana', regex: /\p{Script=Katakana}/u },
  { name: 'Hangul', regex: /\p{Script=Hangul}/u },
  { name: 'Devanagari', regex: /\p{Script=Devanagari}/u },
  { name: 'Thai', regex: /\p{Script=Thai}/u },
  { name: 'Armenian', regex: /\p{Script=Armenian}/u },
];

function auditDomainScripts(unicodeHostname: string): {
  hasMixedScript: boolean;
  detectedScripts: string[];
} {
  const allScripts = new Set<string>();
  let hasMixedScript = false;

  const labels = unicodeHostname.split('.').filter(Boolean);
  for (const label of labels) {
    const labelScripts = new Set<string>();
    for (const ch of label) {
      for (const script of SCRIPT_TESTS) {
        if (script.regex.test(ch)) {
          labelScripts.add(script.name);
          allScripts.add(script.name);
          break;
        }
      }
    }
    // Check if Latin is mixed with Cyrillic/Greek/other or any >=2 distinct scripts coexist in one label
    // Allow Japanese Hiragana/Katakana/Han combinations without flagging unless mixed with Latin/Cyrillic/Greek
    const hasLatin = labelScripts.has('Latin');
    const nonCjkCount = [...labelScripts].filter(
      (s) => s !== 'Han' && s !== 'Hiragana' && s !== 'Katakana'
    ).length;

    if (labelScripts.size >= 2) {
      const onlyJapanese = [...labelScripts].every(
        (s) => s === 'Han' || s === 'Hiragana' || s === 'Katakana'
      );
      if (!onlyJapanese && (hasLatin || nonCjkCount >= 2 || labelScripts.size >= 2)) {
        hasMixedScript = true;
      }
    }
  }

  return {
    hasMixedScript,
    detectedScripts: [...allScripts],
  };
}

// --- IP & Internal host helpers ---
function isDottedIpv4(host: string): boolean {
  const parts = host.split('.');
  if (parts.length !== 4) return false;
  return parts.every((p) => {
    if (!/^\d{1,3}$/.test(p)) return false;
    const n = Number(p);
    return n >= 0 && n <= 255;
  });
}

function isDecimal32Ip(host: string): boolean {
  if (!/^\d{5,10}$/.test(host)) return false;
  const n = Number(host);
  return Number.isInteger(n) && n >= 0 && n <= 0xffffffff;
}

function isHexIp(host: string): boolean {
  if (/^0x[0-9a-f]{1,8}$/i.test(host)) {
    const n = Number.parseInt(host, 16);
    return Number.isFinite(n) && n >= 0 && n <= 0xffffffff;
  }
  const parts = host.split('.');
  if (parts.length === 4 && parts.some((p) => /^0x/i.test(p))) {
    return parts.every((p) => {
      const val = /^0x/i.test(p) ? Number.parseInt(p, 16) : Number(p);
      return Number.isInteger(val) && val >= 0 && val <= 255;
    });
  }
  return false;
}

function isIpv6Host(host: string): boolean {
  const stripped = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  return stripped.includes(':') && /^[0-9a-f:.%]+$/i.test(stripped);
}

function detectIpHost(rawHost: string, parsedHostname: string): {
  isIp: boolean;
  ipType?: 'ipv4' | 'decimal_ipv4' | 'hex_ipv4' | 'ipv6';
} {
  const lowerRaw = rawHost.toLowerCase();
  const lowerParsed = parsedHostname.toLowerCase();

  if (isIpv6Host(lowerRaw) || isIpv6Host(lowerParsed)) {
    return { isIp: true, ipType: 'ipv6' };
  }
  if (isHexIp(lowerRaw)) {
    return { isIp: true, ipType: 'hex_ipv4' };
  }
  if (isDecimal32Ip(lowerRaw)) {
    return { isIp: true, ipType: 'decimal_ipv4' };
  }
  if (isDottedIpv4(lowerRaw) || isDottedIpv4(lowerParsed)) {
    return { isIp: true, ipType: 'ipv4' };
  }
  return { isIp: false };
}

function checkPrivateIpv4(ipv4: string): string | null {
  if (!isDottedIpv4(ipv4)) return null;
  const [a, b] = ipv4.split('.').map(Number);
  if (a === 127) return 'Loopback IPv4 (127.0.0.0/8)';
  if (a === 10) return 'Private IPv4 (10.0.0.0/8)';
  if (a === 172 && b >= 16 && b <= 31) return 'Private IPv4 (172.16.0.0/12)';
  if (a === 192 && b === 168) return 'Private IPv4 (192.168.0.0/16)';
  if (a === 0) return 'Unspecified IPv4 (0.0.0.0/8)';
  return null;
}

function detectInternalHost(hostname: string, isIp: boolean): { isInternal: boolean; reason?: string } {
  const lower = hostname.toLowerCase().replace(/^\[|\]$/g, '');

  if (lower === 'localhost' || lower.endsWith('.localhost')) {
    return { isInternal: true, reason: 'Localhost hostname' };
  }
  if (lower === '::1' || lower === '0:0:0:0:0:0:0:1') {
    return { isInternal: true, reason: 'Loopback IPv6 (::1)' };
  }
  const privIpv4 = checkPrivateIpv4(lower);
  if (privIpv4) {
    return { isInternal: true, reason: privIpv4 };
  }
  if (!isIp && !lower.includes('.')) {
    return { isInternal: true, reason: 'Single-label internal hostname' };
  }
  return { isInternal: false };
}

// --- Safe single-pass percent decoding (never double-decodes) ---
function safeDecodeOnce(input: string): { decoded: string; hadMalformed: boolean } {
  try {
    return { decoded: decodeURIComponent(input), hadMalformed: false };
  } catch {
    // Decode valid UTF-8 percent-encoded runs while preserving malformed % sequences
    let hadMalformed = false;
    const decoded = input.replace(/(?:%[0-9A-Fa-f]{2})+/g, (seq) => {
      try {
        return decodeURIComponent(seq);
      } catch {
        hadMalformed = true;
        return seq;
      }
    });
    if (/%([^0-9A-Fa-f]|[0-9A-Fa-f][^0-9A-Fa-f]|$)/.test(input)) {
      hadMalformed = true;
    }
    return { decoded, hadMalformed };
  }
}

/**
 * Extracts raw authority host before WHATWG URL auto-canonicalizes hex/decimal IPs or punycode.
 */
function extractRawAuthorityParts(urlWithScheme: string): {
  rawHost: string;
  hasUserinfo: boolean;
} {
  const afterScheme = urlWithScheme.replace(/^[a-z][a-z0-9+.-]*:\/\//i, '');
  const authorityEnd = afterScheme.search(/[/?#]/);
  const authority = authorityEnd === -1 ? afterScheme : afterScheme.slice(0, authorityEnd);

  const lastAt = authority.lastIndexOf('@');
  const hasUserinfo = lastAt !== -1;
  const hostPort = hasUserinfo ? authority.slice(lastAt + 1) : authority;

  if (hostPort.startsWith('[')) {
    const closeIdx = hostPort.indexOf(']');
    if (closeIdx !== -1) {
      return { rawHost: hostPort.slice(0, closeIdx + 1), hasUserinfo };
    }
    return { rawHost: hostPort, hasUserinfo };
  }

  const colonIdx = hostPort.lastIndexOf(':');
  const rawHost = colonIdx !== -1 ? hostPort.slice(0, colonIdx) : hostPort;
  return { rawHost, hasUserinfo };
}

function makeNonWebResult(
  rawInput: string,
  workingInput: string,
  category: 'dangerous_scheme' | 'invalid',
  reason: string,
  isTruncated: boolean
): ParsedUrlResult {
  return {
    rawInput,
    workingInput,
    category,
    reason,
    isTruncated,
    isInternal: false,
    isOutOfDistribution: false,
    hasExplicitScheme: 0,
    originalScheme: '',
    isHttps: 0,
    rawPercentEncodedCount: 0,
    rawUppercaseRatio: 0,
    normalizedUrl: workingInput.trim(),
    schemelessUrl: workingInput.trim(),
    displayUrl: workingInput.trim(),
    rawHost: '',
    displayHostname: '',
    hadLeadingWww: false,
    hostname: '',
    unicodeHostname: '',
    punycodeHostname: '',
    hasUserinfo: false,
    port: '',
    pathname: '',
    queryParams: [],
    strippedTrackingParams: [],
    registeredDomain: '',
    domainWithoutSuffix: '',
    publicSuffix: '',
    subdomain: '',
    isIpHost: false,
    hasPunycode: false,
    hasNonAscii: false,
    hasMixedScript: false,
    detectedScripts: [],
    hadMalformedPercent: false,
  };
}

/**
 * Stage 1 + Stage 2 deterministic lexical parser and classifier.
 * Never makes network requests, DNS queries, or visits any URL.
 */
export function parseAndClassifyInput(rawInput: string): ParsedUrlResult {
  const isTruncated = rawInput.length > MAX_LEXICAL_LENGTH;
  const workingInput = isTruncated ? rawInput.slice(0, MAX_LEXICAL_LENGTH) : rawInput;
  const trimmed = workingInput.trim();

  if (!trimmed) {
    return makeNonWebResult(rawInput, workingInput, 'invalid', 'Empty input string', isTruncated);
  }

  // 1. Dangerous Scheme detection (case-insensitive, trimmed)
  const dangerousMatch = trimmed.match(/^(javascript|data|vbscript|file):/i);
  if (dangerousMatch) {
    const scheme = dangerousMatch[1].toLowerCase();
    return makeNonWebResult(
      rawInput,
      workingInput,
      'dangerous_scheme',
      `Dangerous scheme detected (${scheme}:) — bypassed ML scoring`,
      isTruncated
    );
  }

  // 2. Non-web scheme check (e.g. mailto:, tel:, ftp:, about:, etc.)
  // Be careful not to confuse host:port (like example.com:8080 or localhost:3000) with a scheme!
  const explicitSchemeMatch = trimmed.match(/^([a-zA-Z][a-zA-Z0-9+.-]*):/);
  const hasHttpScheme = /^https?:\/\//i.test(trimmed);

  if (explicitSchemeMatch && !hasHttpScheme) {
    const candidateScheme = explicitSchemeMatch[1].toLowerCase();
    const afterColon = trimmed.slice(explicitSchemeMatch[0].length);
    const looksLikeHostPort =
      candidateScheme === 'localhost' ||
      candidateScheme.includes('.') ||
      /^\d{1,5}(\/|\?|#|$)/.test(afterColon);

    if (!looksLikeHostPort) {
      if (DANGEROUS_SCHEMES.includes(candidateScheme as (typeof DANGEROUS_SCHEMES)[number])) {
        return makeNonWebResult(
          rawInput,
          workingInput,
          'dangerous_scheme',
          `Dangerous scheme detected (${candidateScheme}:)`,
          isTruncated
        );
      }
      return makeNonWebResult(
        rawInput,
        workingInput,
        'invalid',
        `Non-web scheme (${candidateScheme}:)`,
        isTruncated
      );
    }
  }

  // Reject whitespace inside the URL authority / plain prose sentences
  if (/\s/.test(trimmed)) {
    return makeNonWebResult(
      rawInput,
      workingInput,
      'invalid',
      'Contains whitespace — plain text without valid URL structure',
      isTruncated
    );
  }

  // --- Stage 1: Raw string features (extracted before normalization, without scheme prefix) ---
  const hasExplicitScheme = hasHttpScheme ? 1 : 0;
  const originalScheme = hasHttpScheme
    ? trimmed.slice(0, trimmed.indexOf(':')).toLowerCase()
    : 'http';
  const isHttps = originalScheme === 'https' ? 1 : 0;

  // Strip scheme prefix and a single leading www. (when followed by a multi-label host)
  // so Stage 1 raw features are strictly invariant to both scheme and leading www.
  const rawWithoutScheme = hasHttpScheme ? trimmed.replace(/^https?:\/\//i, '') : trimmed;
  const rawStage1Target = rawWithoutScheme.replace(/^www\.(?=[^/?#]+\.[^/?#]+)/i, '');
  const percentMatches = rawStage1Target.match(/%[0-9A-Fa-f]{2}/g);
  const rawPercentEncodedCount = percentMatches ? percentMatches.length : 0;

  const alphaMatches = rawStage1Target.match(/[A-Za-z]/g);
  const upperMatches = rawStage1Target.match(/[A-Z]/g);
  const rawUppercaseRatio =
    alphaMatches && alphaMatches.length > 0
      ? (upperMatches ? upperMatches.length : 0) / alphaMatches.length
      : 0;

  // --- Stage 2: Controlled normalization (exact required order) ---
  // Step 1 (trim) done above.
  // Step 2: Prepend http:// if no scheme is present.
  const withScheme = hasHttpScheme ? trimmed : `http://${trimmed}`;

  // Step 3: Parse authority before URL object auto-normalizes rawHost
  const { rawHost, hasUserinfo } = extractRawAuthorityParts(withScheme);

  let urlObj: URL;
  try {
    urlObj = new URL(withScheme);
  } catch {
    return makeNonWebResult(
      rawInput,
      workingInput,
      'invalid',
      'Unparseable URL structure after prepending http://',
      isTruncated
    );
  }

  if (urlObj.protocol !== 'http:' && urlObj.protocol !== 'https:') {
    return makeNonWebResult(
      rawInput,
      workingInput,
      'invalid',
      `Unsupported protocol (${urlObj.protocol})`,
      isTruncated
    );
  }

  // Validate host structure
  const displayHostname = urlObj.hostname.toLowerCase(); // Step 4: Lowercase hostname only (kept for display)
  if (!displayHostname || !rawHost) {
    return makeNonWebResult(
      rawInput,
      workingInput,
      'invalid',
      'Missing or invalid hostname',
      isTruncated
    );
  }

  const ipDetection = detectIpHost(rawHost, displayHostname);

  // Strip a single leading "www." from the hostname before feature extraction
  // (only when the remainder still contains a dot, so e.g. "www.com" is preserved).
  const hadLeadingWww =
    !ipDetection.isIp &&
    displayHostname.startsWith('www.') &&
    displayHostname.slice(4).includes('.');
  const parsedHostname = hadLeadingWww ? displayHostname.slice(4) : displayHostname;

  // Reject plain text words without explicit scheme, dot, slash, port, or localhost/IP
  if (
    !hasExplicitScheme &&
    !ipDetection.isIp &&
    !parsedHostname.includes('.') &&
    parsedHostname !== 'localhost' &&
    !trimmed.includes('/') &&
    !trimmed.includes(':')
  ) {
    return makeNonWebResult(
      rawInput,
      workingInput,
      'invalid',
      'Plain text without valid host structure (no scheme, dot, or path)',
      isTruncated
    );
  }

  // Reject malformed host characters (e.g., consecutive dots or invalid symbols when not IPv6)
  if (!ipDetection.isIp && (parsedHostname.includes('..') || parsedHostname.startsWith('.') || parsedHostname.endsWith('.'))) {
    return makeNonWebResult(
      rawInput,
      workingInput,
      'invalid',
      'Malformed hostname label structure',
      isTruncated
    );
  }

  // Step 5: Decode path and query once (preserve path & query case, catch malformed % safely)
  const rawPathname = urlObj.pathname;
  const decodedPathResult = safeDecodeOnce(rawPathname);
  let normalizedPath = decodedPathResult.decoded;

  // Step 6: Strip trailing slashes (bare "/" becomes "")
  normalizedPath = normalizedPath.replace(/\/+$/, '');

  // Step 7: Parse and decode query parameters once, removing utm_*, fbclid, gclid
  const rawQuery = urlObj.search.startsWith('?') ? urlObj.search.slice(1) : '';
  const queryParams: Array<[string, string]> = [];
  const strippedTrackingParams: string[] = [];
  let hadMalformedPercent = decodedPathResult.hadMalformed;

  if (rawQuery.length > 0) {
    const pairs = rawQuery.split('&');
    for (const pair of pairs) {
      if (!pair) continue;
      const eqIdx = pair.indexOf('=');
      const rawKey = eqIdx === -1 ? pair : pair.slice(0, eqIdx);
      const rawVal = eqIdx === -1 ? '' : pair.slice(eqIdx + 1);

      const decKey = safeDecodeOnce(rawKey.replace(/\+/g, ' '));
      const decVal = safeDecodeOnce(rawVal.replace(/\+/g, ' '));
      if (decKey.hadMalformed || decVal.hadMalformed) {
        hadMalformedPercent = true;
      }

      const lowerKey = decKey.decoded.toLowerCase();
      if (lowerKey.startsWith('utm_') || TRACKING_EXACT.has(lowerKey)) {
        strippedTrackingParams.push(decKey.decoded);
      } else {
        queryParams.push([decKey.decoded, decVal.decoded]);
      }
    }
  }

  // Reconstruct normalizedUrl (using www-stripped hostname), schemelessUrl (no scheme), and displayUrl
  const portPart = urlObj.port ? `:${urlObj.port}` : '';
  const userinfoPart =
    urlObj.username || urlObj.password
      ? `${urlObj.username}${urlObj.password ? `:${urlObj.password}` : ''}@`
      : '';
  const queryString =
    queryParams.length > 0
      ? `?${queryParams
          .map(([k, v]) => (v !== '' ? `${k}=${v}` : k))
          .join('&')}`
      : '';
  const rawHash = urlObj.hash ?? '';
  const decodedHash = rawHash ? safeDecodeOnce(rawHash) : { decoded: '', hadMalformed: false };
  if (decodedHash.hadMalformed) {
    hadMalformedPercent = true;
  }
  const fragmentPart = decodedHash.decoded;

  // Strictly hostname + port + path + query + fragment (no scheme) for lexical features
  const schemelessUrl = `${parsedHostname}${portPart}${normalizedPath}${queryString}${fragmentPart}`;
  const normalizedUrl = `${originalScheme}://${userinfoPart}${parsedHostname}${portPart}${normalizedPath}${queryString}${fragmentPart}`;
  const displayUrl = `${originalScheme}://${userinfoPart}${displayHostname}${portPart}${normalizedPath}${queryString}${fragmentPart}`;

  // --- PSL and IDN inspection (on www-stripped hostname so www never affects subdomainDepth/PSL) ---
  // WHATWG URL converts Unicode hostnames to Punycode ASCII automatically in urlObj.hostname
  const punycodeHostname = parsedHostname;
  const unicodeHostname = punycodeDomainToUnicode(parsedHostname);
  const rawHostLower = rawHost.toLowerCase();

  const hasPunycode =
    punycodeHostname.includes('xn--') || rawHostLower.includes('xn--');
  const hasNonAscii = /[^\x00-\x7F]/.test(rawHost) || /[^\x00-\x7F]/.test(unicodeHostname);

  const scriptAudit = auditDomainScripts(unicodeHostname);

  // Extract registeredDomain, domainWithoutSuffix, publicSuffix, subdomain via tldts
  const tldInfo = ipDetection.isIp
    ? null
    : parseTld(punycodeHostname, { allowPrivateDomains: false });

  const registeredDomain = tldInfo?.domain ?? (ipDetection.isIp ? parsedHostname : parsedHostname);
  const publicSuffix = tldInfo?.publicSuffix ?? '';
  const domainWithoutSuffix =
    tldInfo?.domainWithoutSuffix ??
    (ipDetection.isIp
      ? ''
      : publicSuffix && registeredDomain.endsWith(`.${publicSuffix}`)
        ? registeredDomain.slice(0, -(publicSuffix.length + 1))
        : parsedHostname);
  const subdomain = tldInfo?.subdomain ?? '';

  const internalCheck = detectInternalHost(parsedHostname, ipDetection.isIp);
  const isOutOfDistribution = normalizedPath !== '' || queryParams.length > 0;

  return {
    rawInput,
    workingInput,
    category: 'web',
    isTruncated,
    isInternal: internalCheck.isInternal,
    internalReason: internalCheck.reason,
    isOutOfDistribution,
    hasExplicitScheme,
    originalScheme,
    isHttps,
    rawPercentEncodedCount,
    rawUppercaseRatio,
    normalizedUrl,
    schemelessUrl,
    displayUrl,
    rawHost,
    displayHostname,
    hadLeadingWww,
    hostname: parsedHostname,
    unicodeHostname,
    punycodeHostname,
    hasUserinfo: hasUserinfo || Boolean(urlObj.username || urlObj.password),
    port: urlObj.port,
    pathname: normalizedPath,
    queryParams,
    strippedTrackingParams,
    registeredDomain,
    domainWithoutSuffix,
    publicSuffix,
    subdomain,
    isIpHost: ipDetection.isIp,
    ipType: ipDetection.ipType,
    hasPunycode,
    hasNonAscii,
    hasMixedScript: scriptAudit.hasMixedScript,
    detectedScripts: scriptAudit.detectedScripts,
    hadMalformedPercent,
  };
}
