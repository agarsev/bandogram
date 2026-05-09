import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  root: 'viewer',
  base: './',
  build: {
    outDir: '../bandogram/static'
  },
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
      '/output': 'http://localhost:8000',
      '/input': 'http://localhost:8000',
      '/corpus': 'http://localhost:8000',
      '/corpus-output': 'http://localhost:8000',
    }
  }
})
