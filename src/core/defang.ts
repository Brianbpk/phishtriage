/**
 * Defangs a URL for safe analyst display and sharing so it cannot be accidentally clicked.
 * Example: https://evil.com/login -> hxxps://evil[.]com/login
 */
export function defangUrl(url: string): string {
  if (!url) return '';

  // Replace scheme prefix safely
  let result = url
    .replace(/^https:\/\//i, 'hxxps://')
    .replace(/^http:\/\//i, 'hxxp://');

  // Defang dots in authority (host) portion only so paths/extensions remain readable,
  // or all dots if no scheme delimiter exists.
  const schemeIdx = result.indexOf('://');
  if (schemeIdx !== -1) {
    const prefix = result.slice(0, schemeIdx + 3);
    const rest = result.slice(schemeIdx + 3);
    const slashIdx = rest.search(/[/?#]/);
    if (slashIdx === -1) {
      return `${prefix}${rest.replace(/\./g, '[.]')}`;
    }
    const authority = rest.slice(0, slashIdx).replace(/\./g, '[.]');
    const tail = rest.slice(slashIdx);
    return `${prefix}${authority}${tail}`;
  }

  return result.replace(/\./g, '[.]');
}

/**
 * Reverses common defanging conventions (hxxp/hxxps and [.]).
 */
export function refangUrl(url: string): string {
  if (!url) return '';
  return url
    .replace(/^hxxps:\/\//i, 'https://')
    .replace(/^hxxp:\/\//i, 'http://')
    .replace(/\[\.\]/g, '.');
}

/**
 * Hardened CSV cell formatter with formula-injection protection.
 * Prepends a single quote (') to any cell starting with =, +, -, or @
 * (including after leading whitespace/tabs) and applies RFC-4180 escaping.
 */
export function sanitizeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return '';
  let str = String(value);

  // Formula-injection escaping rule: prepend ' if starts with =, +, -, or @
  if (/^[=+\-@]/.test(str) || /^[\t\r\n]+[=+\-@]/.test(str)) {
    str = `'${str}`;
  }

  // RFC-4180 quoting if cell contains comma, quote, or newline
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}
