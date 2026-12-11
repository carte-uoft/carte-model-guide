import type { APIRoute } from 'astro';
import { buildPlainTextExport, loadGuideData } from '../lib/guide';
import { guideSiteUrl } from '../lib/url';

export const GET: APIRoute = ({ site }) => {
  const guide = loadGuideData();
  const siteUrl = guideSiteUrl(site);
  const text = buildPlainTextExport(guide, siteUrl);

  return new Response(text, {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
    },
  });
};
