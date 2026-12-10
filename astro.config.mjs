// @ts-check
import { defineConfig } from 'astro/config';

// https://astro.build/config
export default defineConfig({
  site: 'https://carte-uoft.github.io/carte-model-guide',
  compressHTML: true,
  vite: {
    css: { transformer: 'lightningcss' },
    build: {
      cssMinify: 'lightningcss',
      assetsInlineLimit: (filePath) => (filePath.endsWith('.js') ? false : undefined),
    },
  },
});
