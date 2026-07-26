/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

/**
 * The backend port is configurable because the dev server and the API are started by
 * one script; if that script has to move the API off 8002 (already taken, or two
 * demos on one laptop) the proxy has to follow it without a source edit.
 */
const BACKEND_PORT = process.env.BACKEND_PORT ?? '8002';

export default defineConfig({
  plugins: [react()],

  server: {
    /**
     * Pinned to the IPv4 loopback rather than 'localhost'.
     *
     * Node 18+ on macOS resolves 'localhost' to ::1 first, while uvicorn binds
     * 127.0.0.1 by default. The proxy then dials an address nothing is listening on
     * and every /api request hangs until it times out — with no error in the Vite
     * console, which makes it look like the backend is broken. Naming the address
     * explicitly on both ends removes the ambiguity.
     */
    host: '127.0.0.1',
    port: 5173,
    strictPort: false,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${BACKEND_PORT}`,
        changeOrigin: true,
      },
    },
  },

  build: {
    outDir: 'dist',
    sourcemap: true,
  },

  test: {
    /**
     * Node, not jsdom, and that is a design statement rather than a saving.
     *
     * Everything under src/lib is deliberately free of React and of the DOM: value
     * edits, anchor resolution, highlight segmentation and the undo stack are all pure
     * functions over plain data. Running them in a bare node environment is what keeps
     * them that way — the day one of them reaches for `document`, the suite fails
     * immediately instead of quietly acquiring a dependency that makes it untestable
     * anywhere else.
     */
    environment: 'node',
    include: ['src/**/*.test.ts'],
    reporters: 'default',
  },
});
