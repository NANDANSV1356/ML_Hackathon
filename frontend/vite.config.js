import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const REACT = /node_modules[\\/](react|react-dom|scheduler)[\\/]/
const CHARTS = /node_modules[\\/](recharts|recharts-scale|react-smooth|react-transition-group|react-is|victory-vendor|d3-[^\\/]+|internmap|lodash|decimal\.js-light|eventemitter3|fast-equals|dom-helpers|prop-types|tiny-invariant|clsx)[\\/]/

export default defineConfig({
  plugins: [react()],
  build: {
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('commonjsHelpers') || REACT.test(id)) return 'vendor-react'
          if (CHARTS.test(id)) return 'vendor-charts'
          if (id.includes('node_modules/lucide-react')) return 'vendor-icons'
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
