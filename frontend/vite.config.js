import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 3000,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
      '/report': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/slice': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/cognitive': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      }
    }
  }
})

