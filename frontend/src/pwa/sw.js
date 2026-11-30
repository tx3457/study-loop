/**
 * StudyLoop Service Worker。
 *
 * 源文件是 src/pwa/sw.js，不被任何模块 import：生产构建时 vite.config.js 里的插件
 * 填入本次构建的版本号和预缓存清单，输出为 /sw.js。开发服务器不注册它。
 *
 * 缓存策略：
 * - /api/、非 GET、跨源请求一律不拦截，交给浏览器直接走网络。
 * - 页面导航先走网络；离线、4 秒内没有响应或服务器返回 5xx 时，改用缓存的外壳。
 *   校园网门户这类"能 ping 不能连"的网络会让请求挂几十秒，不能干等。
 * - 外壳只用安装时预缓存的那份 index.html，它和同一版本预缓存的脚本、样式配套；
 *   运行时拿到的 HTML 不写回缓存，免得新外壳配上旧资源（或反过来）。
 * - /assets/ 下带哈希的文件（脚本、样式、字体）和图标缓存优先。
 * - 每次构建一个缓存版本，激活时删除旧版本；新版本装好后立即接管。
 */

const BUILD_ID = '__STUDYLOOP_BUILD_ID__'
const PRECACHE_URLS = ['__STUDYLOOP_PRECACHE_URLS__']

const CACHE_PREFIX = 'studyloop-'
const CACHE_NAME = `${CACHE_PREFIX}${BUILD_ID}`
// 所有前端路由返回的都是同一个 index.html，预缓存清单里的这一份就是离线外壳
const SHELL_URL = '/index.html'
const NAVIGATION_TIMEOUT_MS = 4000

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME)
    // 外壳绕过 HTTP 缓存向服务器确认；带哈希的文件内容不会变，可直接复用 HTTP 缓存。
    await cache.addAll(PRECACHE_URLS.map(url => (
      url === SHELL_URL ? new Request(url, { cache: 'no-cache' }) : url
    )))
    await self.skipWaiting()
  })())
})

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const names = await caches.keys()
    await Promise.all(
      names
        .filter(name => name.startsWith(CACHE_PREFIX) && name !== CACHE_NAME)
        .map(name => caches.delete(name)),
    )
    await self.clients.claim()
  })())
})

self.addEventListener('fetch', event => {
  const { request } = event
  if (request.method !== 'GET') return

  const url = new URL(request.url)
  if (url.origin !== self.location.origin) return
  if (url.pathname === '/api' || url.pathname.startsWith('/api/')) return

  if (request.mode === 'navigate') {
    event.respondWith(networkFirstShell(event))
    return
  }
  if (isCacheFirstPath(url.pathname)) {
    event.respondWith(cacheFirst(event))
  }
})

function isCacheFirstPath(pathname) {
  return pathname.startsWith('/assets/')
    || pathname.startsWith('/icons/')
    || pathname === '/favicon.svg'
}

function isHtml(response) {
  return (response.headers.get('Content-Type') || '').includes('text/html')
}

async function networkFirstShell(event) {
  const network = fetch(event.request)
  // 超时后改用外壳时网络请求还在继续，它之后失败也不要成为未处理的拒绝。
  network.catch(() => {})
  let timer
  const timeout = new Promise(resolve => {
    timer = setTimeout(() => resolve(null), NAVIGATION_TIMEOUT_MS)
  })

  let response = null
  try {
    response = await Promise.race([network, timeout])
  } catch {
    response = null
  } finally {
    clearTimeout(timer)
  }
  if (response && response.status < 500) return response

  const shell = await caches.match(SHELL_URL, { cacheName: CACHE_NAME })
  if (shell) return shell
  // 没有外壳可用（还没装好）：只能把网络的结果交出去，哪怕要继续等。
  return response || network
}

async function cacheFirst(event) {
  const cache = await caches.open(CACHE_NAME)
  const cached = await cache.match(event.request)
  if (cached) return cached

  const response = await fetch(event.request)
  // 文件不存在时 SPA 回退可能返回 index.html，不能把它当成脚本或图片缓存起来
  if (response.ok && !isHtml(response)) {
    event.waitUntil(cache.put(event.request, response.clone()))
  }
  return response
}
