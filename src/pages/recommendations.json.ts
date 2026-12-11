import type { APIRoute } from 'astro';
import { buildJsonExport, loadGuideData } from '../lib/guide';
import { guideSiteUrl } from '../lib/url';

export const GET: APIRoute = ({ site }) => {
  const guide = loadGuideData();
  const siteUrl = guideSiteUrl(site);
  const payload = buildJsonExport(guide, siteUrl);

  return new Response(JSON.stringify(payload, null, 2) + '\n', {
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
    },
  });
};
