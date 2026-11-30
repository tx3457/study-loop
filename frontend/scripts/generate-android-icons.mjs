/**
 * 生成安卓 app 的启动器图标和启动图，输出到 android/app/src/main/res/。
 *
 * 用法：在 frontend/ 下运行 `node scripts/generate-android-icons.mjs`。
 * 图形和颜色与 scripts/generate-icons.mjs 一致：深海军蓝底 + 金色打开的书。
 * 用已安装的 Playwright Chromium 渲染；可用 PLAYWRIGHT_EXECUTABLE_PATH 指定本机已有的 Chromium。
 * 可重复运行；改了颜色或比例后重跑一次，把生成的文件一起提交。
 */
import { mkdir } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from '@playwright/test'

// 取自 src/index.css 的色板：--bg-sidebar、--accent-gold、--bg-primary
const NAVY = '#1B2838'
const GOLD = '#C9A853'
const PAPER = '#F5F0E8'

// Layout.jsx 中 BrandMark 的两条路径（24×24 坐标系，图形中心在 12,12，书形宽 20）
const BOOK_PATHS = [
  'M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z',
  'M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z',
]
const BOOK_WIDTH = 20

const resDir = fileURLToPath(new URL('../android/app/src/main/res/', import.meta.url))

/** 以 (cx, cy) 为中心、宽度为 width 的书形。 */
function book({ cx, cy, width, strokeWidth = 1.6 }) {
  const scale = width / BOOK_WIDTH
  const paths = BOOK_PATHS.map(d => `<path d="${d}"/>`).join('')
  return (
    `<g transform="translate(${(cx - 12 * scale).toFixed(3)} ${(cy - 12 * scale).toFixed(3)}) scale(${scale.toFixed(4)})"`
    + ` fill="none" stroke="${GOLD}" stroke-width="${strokeWidth}" stroke-linecap="round" stroke-linejoin="round">`
    + `${paths}</g>`
  )
}

function svg(width, height, body) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${body}</svg>`
}

// 旧版启动器用的方形图标：圆角底板
function legacyIcon(size) {
  return svg(size, size,
    `<rect width="${size}" height="${size}" rx="${(size * 0.22).toFixed(2)}" fill="${NAVY}"/>`
    + book({ cx: size / 2, cy: size / 2, width: size * 0.6 }))
}

// 圆形图标
function roundIcon(size) {
  return svg(size, size,
    `<circle cx="${size / 2}" cy="${size / 2}" r="${size / 2}" fill="${NAVY}"/>`
    + book({ cx: size / 2, cy: size / 2, width: size * 0.52 }))
}

// 自适应图标的前景层：透明底。系统会按各自的形状裁切，只有中心约 61% 保证可见，
// 书形宽 40% 时四角离中心约 27% 边长，留在安全区内。底色在 values/ic_launcher_background.xml。
function adaptiveForeground(size) {
  return svg(size, size, book({ cx: size / 2, cy: size / 2, width: size * 0.4 }))
}

// 启动图：纸张底色，中间是图标
function splash(width, height) {
  const icon = Math.round(Math.min(width, height) * 0.28)
  const x = (width - icon) / 2
  const y = (height - icon) / 2
  return svg(width, height,
    `<rect width="${width}" height="${height}" fill="${PAPER}"/>`
    + `<rect x="${x}" y="${y}" width="${icon}" height="${icon}" rx="${(icon * 0.22).toFixed(2)}" fill="${NAVY}"/>`
    + book({ cx: width / 2, cy: height / 2, width: icon * 0.6 }))
}

const DENSITIES = [
  ['mdpi', 48, 108],
  ['hdpi', 72, 162],
  ['xhdpi', 96, 216],
  ['xxhdpi', 144, 324],
  ['xxxhdpi', 192, 432],
]
const SPLASHES = [
  ['drawable', 480, 320],
  ['drawable-land-mdpi', 480, 320],
  ['drawable-land-hdpi', 800, 480],
  ['drawable-land-xhdpi', 1280, 720],
  ['drawable-land-xxhdpi', 1600, 960],
  ['drawable-land-xxxhdpi', 1920, 1280],
  ['drawable-port-mdpi', 320, 480],
  ['drawable-port-hdpi', 480, 800],
  ['drawable-port-xhdpi', 720, 1280],
  ['drawable-port-xxhdpi', 960, 1600],
  ['drawable-port-xxxhdpi', 1280, 1920],
]

async function main() {
  const jobs = []
  for (const [density, legacy, foreground] of DENSITIES) {
    const dir = `mipmap-${density}`
    jobs.push({ dir, file: 'ic_launcher.png', width: legacy, height: legacy, markup: legacyIcon(legacy), transparent: true })
    jobs.push({ dir, file: 'ic_launcher_round.png', width: legacy, height: legacy, markup: roundIcon(legacy), transparent: true })
    jobs.push({ dir, file: 'ic_launcher_foreground.png', width: foreground, height: foreground, markup: adaptiveForeground(foreground), transparent: true })
  }
  for (const [dir, width, height] of SPLASHES) {
    jobs.push({ dir, file: 'splash.png', width, height, markup: splash(width, height), transparent: false })
  }

  const browser = await chromium.launch({
    executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH || undefined,
  })
  try {
    for (const job of jobs) {
      await mkdir(`${resDir}${job.dir}`, { recursive: true })
      const page = await browser.newPage({
        viewport: { width: job.width, height: job.height },
        deviceScaleFactor: 1,
      })
      await page.setContent(
        '<!doctype html><html><head><style>html,body{margin:0;background:transparent}'
        + `svg{display:block}</style></head><body>${job.markup}</body></html>`,
      )
      await page.screenshot({
        path: `${resDir}${job.dir}/${job.file}`,
        omitBackground: job.transparent,
        clip: { x: 0, y: 0, width: job.width, height: job.height },
      })
      await page.close()
    }
  } finally {
    await browser.close()
  }
  console.log(`✓ 生成 ${jobs.length} 个文件到 android/app/src/main/res/`)
}

await main()
