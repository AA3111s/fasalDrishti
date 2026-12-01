import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const proxy = { '/api/checkpoint': 'http://127.0.0.1:8010' };

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    open: true,
    proxy,
  },
  preview: { proxy },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
});
