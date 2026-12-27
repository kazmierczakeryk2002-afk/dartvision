import fs from 'node:fs';
import path from 'node:path';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const ORT_DIST_DIR = path.resolve(process.cwd(), 'node_modules/onnxruntime-web/dist');
const ORT_ASSETS = [
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
];

/**
 * Serves onnxruntime-web WASM/MJS runtime under ./ort/ in dev mode and copies
 * them into dist/ort/ during build so relative `base: './'` works identically
 * on GitHub Pages (/dartvision/) and offline PWA installs.
 */
function copyOrtWasmPlugin(): Plugin {
  return {
    name: 'copy-ort-wasm',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = (req.url ?? '').split('?')[0];
        if (!url.startsWith('/ort/')) {
          next();
          return;
        }
        const fileName = path.basename(url);
        if (!ORT_ASSETS.includes(fileName)) {
          next();
          return;
        }
        const filePath = path.join(ORT_DIST_DIR, fileName);
        if (!fs.existsSync(filePath)) {
          next();
          return;
        }
        res.setHeader(
          'Content-Type',
          fileName.endsWith('.wasm') ? 'application/wasm' : 'application/javascript'
        );
        fs.createReadStream(filePath).pipe(res);
      });
    },
    writeBundle(options) {
      const outDir = options.dir ? path.resolve(options.dir) : path.resolve(process.cwd(), 'dist');
      const targetDir = path.join(outDir, 'ort');
      fs.mkdirSync(targetDir, { recursive: true });
      for (const fileName of ORT_ASSETS) {
        const src = path.join(ORT_DIST_DIR, fileName);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, path.join(targetDir, fileName));
        }
      }
    },
  };
}

// Relative base works identically on GitHub Pages (/dartvision/) and local dev (/)
export default defineConfig({
  base: './',
  plugins: [react(), copyOrtWasmPlugin()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  worker: {
    format: 'es',
  },
});
