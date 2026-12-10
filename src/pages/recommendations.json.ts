import type { APIRoute } from 'astro';
import { buildJsonExport, loadGuideData } from '../lib/guide';

export const GET: APIRoute = ({ site }) => {
  const guide = loadGuideData();
  const siteUrl = site?.href ?? 'https://carte-uoft.github.io/carte-model-guide/';
  const payload = buildJsonExport(guide, siteUrl);

  return new Response(JSON.stringify(payload, null, 2) + '\n', {
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
    },
  });
};
