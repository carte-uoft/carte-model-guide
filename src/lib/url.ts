const BASE_PREFIX = (import.meta.env.BASE_URL ?? '/').replace(/\/$/, '');

export function withBase(path: string): string {
  if (!path.startsWith('/')) return `${BASE_PREFIX}/${path}`;
  return `${BASE_PREFIX}${path}`;
}

export function guideSiteUrl(site?: URL): string {
  const origin = site?.href ?? 'https://carte.utoronto.ca/';
  const basePath = `${BASE_PREFIX}/`.replace(/^\/+/, '/');
  return new URL(basePath, origin).href;
}
