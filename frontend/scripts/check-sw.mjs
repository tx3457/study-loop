// 检查生产构建产出的 Service Worker：占位符都已替换，预缓存清单不为空、包含外壳
// index.html，并且清单里的每个文件都真的在 dist 里。先运行 npm run build。
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const dist = new URL('../dist/', import.meta.url)
const swPath = fileURLToPath(new URL('sw.js', dist))
const problems = []

if (!existsSync(swPath)) {
  console.error(`没有找到 ${swPath}，请先运行 npm run build。`)
  process.exit(1)
}

const source = readFileSync(swPath, 'utf8')
if (source.includes('__STUDYLOOP_')) problems.push('sw.js 里还有未替换的构建占位符')

const precacheMatch = source.match(/const PRECACHE_URLS = (\[[^\n]*\])/)
let precache = []
if (!precacheMatch) {
  problems.push('sw.js 里找不到 PRECACHE_URLS')
} else {
  try {
    precache = JSON.parse(precacheMatch[1])
  } catch {
    problems.push('PRECACHE_URLS 不是合法的 JSON 数组')
  }
}

if (!Array.isArray(precache) || precache.length === 0) problems.push('预缓存清单为空')
if (!precache.includes('/index.html')) problems.push('预缓存清单里没有 /index.html')
for (const url of precache) {
  if (typeof url !== 'string' || !url.startsWith('/')) {
    problems.push(`预缓存清单里有无效的地址：${JSON.stringify(url)}`)
    continue
  }
  if (!existsSync(fileURLToPath(new URL(url.slice(1), dist)))) {
    problems.push(`预缓存清单里的 ${url} 不在 dist 里`)
  }
}

if (problems.length > 0) {
  for (const problem of problems) console.error(`✗ ${problem}`)
  process.exit(1)
}
console.log(`✓ dist/sw.js 检查通过：预缓存 ${precache.length} 个文件，包含 /index.html`)
