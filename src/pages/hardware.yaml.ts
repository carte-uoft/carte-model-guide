import fs from 'node:fs';
import path from 'node:path';
import type { APIRoute } from 'astro';
import { REPO_ROOT } from '../lib/guide';

export const GET: APIRoute = () => {
  const raw = fs.readFileSync(path.join(REPO_ROOT, 'data/hardware.yaml'), 'utf8');
  return new Response(raw, {
    headers: {
      'Content-Type': 'text/yaml; charset=utf-8',
    },
  });
};
