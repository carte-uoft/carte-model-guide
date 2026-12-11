// @ts-check
import { defineConfig } from 'astro/config';

// https://astro.build/config
export default defineConfig({
  site: 'https://carte.utoronto.ca',
  base: '/model-guide',
  compressHTML: true,
  vite: {
    css: { transformer: 'lightningcss' },
    build: {
      cssMinify: 'lightningcss',
      assetsInlineLimit: (filePath) => (filePath.endsWith('.js') ? false : undefined),
    },
  },
});
