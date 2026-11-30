import { createReadStream, existsSync, readdirSync, readFileSync, renameSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

/* ═══════════════════════════════════════════════════════════════════
   不依赖服务器的独立版本（之后由 Capacitor 打包成安卓 app）

   入口是 standalone.html，产物在 dist-standalone/，入口文件改名为 index.html，
   资源用相对于根的路径（Capacitor 从 https://localhost/ 提供文件）。
   不注册 Service Worker，不代理 /api，不复制 public/ 里的 PWA 文件。
   ═══════════════════════════════════════════════════════════════════ */

const ENTRY = 'standalone.html'
const OUT_DIR = 'dist-standalone'
const CMAP_DIR = fileURLToPath(new URL('./node_modules/pdfjs-dist/cmaps/', import.meta.url))
const CMAP_PATH = '/pdfjs/cmaps/'

/** 开发时页面导航都返回 standalone.html；构建后把它改名为 index.html。 */
function standaloneEntry() {
  let outDir = OUT_DIR
  return {
    name: 'studyloop-standalone-entry',
    configResolved(config) {
      outDir = config.build.outDir
    },
    configureServer(server) {
      server.middlewares.use((req, _res, next) => {
        const path = (req.url ?? '/').split('?')[0]
        const isNavigation = (req.method === 'GET' || req.method === 'HEAD')
          && String(req.headers.accept ?? '').includes('text/html')
          && !path.startsWith('/@')
          && !path.slice(path.lastIndexOf('/')).includes('.')
        if (isNavigation) req.url = `/${ENTRY}`
        next()
      })
    },
    writeBundle() {
      const from = join(outDir, ENTRY)
      if (existsSync(from)) renameSync(from, join(outDir, 'index.html'))
    },
  }
}

/**
 * pdf.js 读取使用预定义 CMap 的中文字体时要用到 CMap 文件：
 * 构建时复制到 pdfjs/cmaps/，开发时从 node_modules 直接提供。
 */
function pdfCMaps() {
  return {
    name: 'studyloop-pdf-cmaps',
    configureServer(server) {
      server.middlewares.use(CMAP_PATH, (req, res, next) => {
        const name = decodeURIComponent((req.url ?? '').split('?')[0]).replace(/^\/+/, '')
        if (!/^[\w.-]+$/.test(name) || !existsSync(join(CMAP_DIR, name))) {
          next()
          return
        }
        res.setHeader('Content-Type', 'application/octet-stream')
        createReadStream(join(CMAP_DIR, name)).pipe(res)
      })
    },
    generateBundle() {
      for (const name of readdirSync(CMAP_DIR)) {
        this.emitFile({
          type: 'asset',
          fileName: `${CMAP_PATH.slice(1)}${name}`,
          source: readFileSync(join(CMAP_DIR, name)),
        })
      }
    },
  }
}

export default defineConfig({
  plugins: [react(), standaloneEntry(), pdfCMaps()],
  base: '/',
  publicDir: false,
  // pdf.js 以模块方式（type: module）创建 worker，worker 也按 ES 模块打包。
  worker: { format: 'es' },
  build: {
    outDir: OUT_DIR,
    emptyOutDir: true,
    // pdf.js 和它的 worker 本身就有 0.5MB、1.2MB，只在导入 PDF 时按需加载。
    chunkSizeWarningLimit: 1300,
    rolldownOptions: {
      input: ENTRY,
    },
  },
})
