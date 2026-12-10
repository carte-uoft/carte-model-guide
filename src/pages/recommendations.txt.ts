import type { APIRoute } from 'astro';
import { buildPlainTextExport, loadGuideData } from '../lib/guide';

export const GET: APIRoute = ({ site }) => {
  const guide = loadGuideData();
  const siteUrl = site?.href ?? 'https://carte-uoft.github.io/carte-model-guide/';
  const text = buildPlainTextExport(guide, siteUrl);

  return new Response(text, {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
    },
  });
};
