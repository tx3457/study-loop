import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const SW_SOURCE = new URL('./src/pwa/sw.js', import.meta.url)

/**
 * 生产构建时输出 /sw.js：写入本次构建的版本号（决定缓存名）和预缓存清单。
 * 预缓存只放离线打开外壳必需的文件：外壳 index.html、全部脚本和样式，以及拉丁字符的
 * 正体字体；斜体和西里尔、越南语等子集用到时再按缓存优先补进缓存。
 * 构建后可以用 npm run check:sw 检查产物。
 */
function serviceWorker() {
  return {
    name: 'studyloop-service-worker',
    apply: 'build',
    generateBundle(_options, bundle) {
      const assets = Object.keys(bundle)
        .filter(fileName => /\.(js|css)$/.test(fileName) || /-latin-wght-normal-[\w-]+\.woff2$/.test(fileName))
        .sort()
        .map(fileName => `/${fileName}`)
      const precache = ['/index.html', ...assets]
      const buildId = Date.now().toString(36)

      const source = readFileSync(SW_SOURCE, 'utf8')
      const output = source
        .replace("'__STUDYLOOP_BUILD_ID__'", JSON.stringify(buildId))
        .replace("['__STUDYLOOP_PRECACHE_URLS__']", JSON.stringify(precache))
      if (output.includes('__STUDYLOOP_')) {
        this.error('sw.js 中仍有未替换的构建占位符')
      }
      this.emitFile({ type: 'asset', fileName: 'sw.js', source: output })
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), serviceWorker()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
        rewrite: path => path.replace(/^\/api/, ''),
      },
    },
  },
})
