/**
 * 生成应用图标：深海军蓝底 + 金色打开的书（与侧栏 BrandMark 同一个图形）。
 *
 * 用法：在 frontend/ 下运行 `node scripts/generate-icons.mjs`。
 * 用已安装的 Playwright Chromium 把 SVG 渲染成 PNG，输出到 public/icons/，
 * 同时重写 public/favicon.svg，让浏览器标签页和主屏幕图标保持一致。
 * 可重复运行；改了颜色或比例后重跑一次，把生成的文件一起提交。
 * 与 playwright.config.js 一样，可用 PLAYWRIGHT_EXECUTABLE_PATH 指定本机已有的 Chromium。
 */
import { mkdir, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from '@playwright/test'

// 取自 src/index.css 的色板：--bg-sidebar 与 --accent-gold
const NAVY = '#1B2838'
const GOLD = '#C9A853'

// Layout.jsx 中 BrandMark 的两条路径（24×24 坐标系，图形中心在 12,12）
const BOOK_PATHS = [
  'M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z',
  'M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z',
]
// 书形在 24 坐标系里宽 20（x: 2–22）
const BOOK_WIDTH = 20

const publicDir = fileURLToPath(new URL('../public/', import.meta.url))
const iconsDir = fileURLToPath(new URL('../public/icons/', import.meta.url))

/**
 * size: 画布边长；markRatio: 书形宽度占画布的比例；
 * radius: 底板圆角占边长的比例（0 表示铺满方形，交给系统裁切）。
 */
function iconSvg({ size, markRatio, radius, strokeWidth = 1.6 }) {
  const scale = (size * markRatio) / BOOK_WIDTH
  const offset = size / 2 - 12 * scale
  const corner = radius ? ` rx="${(size * radius).toFixed(2)}"` : ''
  const paths = BOOK_PATHS.map(d => `<path d="${d}"/>`).join('')
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">`,
    `<rect width="${size}" height="${size}"${corner} fill="${NAVY}"/>`,
    `<g transform="translate(${offset.toFixed(3)} ${offset.toFixed(3)}) scale(${scale.toFixed(4)})"`,
    ` fill="none" stroke="${GOLD}" stroke-width="${strokeWidth}" stroke-linecap="round" stroke-linejoin="round">`,
    paths,
    '</g></svg>',
  ].join('')
}

const PNG_ICONS = [
  // 通用图标：圆角底板，桌面安装和不支持 maskable 的启动器使用
  { file: 'icon-192.png', size: 192, markRatio: 0.6, radius: 0.22 },
  { file: 'icon-512.png', size: 512, markRatio: 0.6, radius: 0.22 },
  // maskable：铺满底色，书形宽 50%，四角离中心约 36% 边长，留在中心 80% 安全区内
  { file: 'icon-maskable-512.png', size: 512, markRatio: 0.5, radius: 0 },
  // iOS 主屏幕：不能有透明区域，圆角由系统裁切
  { file: 'apple-touch-icon.png', size: 180, markRatio: 0.58, radius: 0 },
]

async function main() {
  await mkdir(iconsDir, { recursive: true })

  const browser = await chromium.launch({
    executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH || undefined,
  })
  try {
    for (const icon of PNG_ICONS) {
      const page = await browser.newPage({
        viewport: { width: icon.size, height: icon.size },
        deviceScaleFactor: 1,
      })
      await page.setContent(
        '<!doctype html><html><head><style>html,body{margin:0;background:transparent}'
        + 'svg{display:block}</style></head><body>'
        + iconSvg(icon)
        + '</body></html>',
      )
      await page.screenshot({
        path: `${iconsDir}${icon.file}`,
        omitBackground: true,
        clip: { x: 0, y: 0, width: icon.size, height: icon.size },
      })
      await page.close()
      console.log(`public/icons/${icon.file}  ${icon.size}×${icon.size}`)
    }
  } finally {
    await browser.close()
  }

  // 标签页图标尺寸很小，书形放大一些、线条加粗，16px 下仍能看清
  const favicon = iconSvg({ size: 48, markRatio: 0.7, radius: 0.22, strokeWidth: 2 })
  await writeFile(`${publicDir}favicon.svg`, `${favicon}\n`)
  console.log('public/favicon.svg')
}

main().catch(error => {
  console.error(error)
  process.exitCode = 1
})
