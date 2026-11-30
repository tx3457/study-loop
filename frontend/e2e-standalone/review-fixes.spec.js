import { readFile } from 'node:fs/promises'
import { strToU8, zipSync } from 'fflate'
import { INSUFFICIENT_BALANCE_MESSAGE } from '../src/standalone/engine/llm.js'
import {
  chooseMaterialFile,
  expect,
  longMarkdown,
  materialItem,
  mockModel,
  printPdf,
  saveModelSettings,
  test,
} from './support.js'

const DOC = '力学讲义.md'
const OUTBOX_KEY = 'study-loop.practice.outbox.v1'
const DAY_MS = 24 * 60 * 60 * 1000

function markdownWithUnusableSection() {
  const sentence = index => `第${index}节说明：物体在不受外力作用时保持静止或匀速直线运动状态，这一性质叫做惯性。`
  const paragraphs = Array.from({ length: 6 }, (_, index) => (
    index === 2
      ? `## 第 3 节\n\n【出不了题】${'这一段只有排版说明，没有可以考的内容。'.repeat(12)}`
      : `## 第 ${index + 1} 节\n\n${sentence(index + 1).repeat(7)}`
  ))
  return `# 力学讲义\n\n${paragraphs.join('\n\n')}\n`
}

test('有内容没能出题时，材料页和今日页都说明跳过了几段', async ({ page }) => {
  const model = await mockModel(page, { unusable: prompt => prompt.includes('【出不了题】') })
  await saveModelSettings(page)
  await page.goto('/documents')
  await chooseMaterialFile(page, { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(markdownWithUnusableSection(), 'utf8') })

  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-status')).toHaveText('已全部出题')
  await expect(item.locator('.materials-counts')).toHaveText('新题 6 · 待复习 0 · 已掌握 0')
  await expect(item.locator('.materials-skipped')).toHaveText('有 1 段内容没能出题')
  expect(model.requests).toHaveLength(3)

  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.locator('.today-deck-skipped')).toHaveText('有 1 段内容没能出题')
})

test('手机日期比之前记录到的早时，今日页顶部提醒检查系统时间', async ({ page }) => {
  const now = Date.now()
  await page.clock.setFixedTime(new Date(now + 3 * DAY_MS))
  await page.goto('/today')
  await expect(page.getByRole('heading', { name: '还没有学习材料' })).toBeVisible()
  const warning = page.getByText('手机的日期好像不对（比之前记录到的日期早），复习安排可能不准。请检查系统时间。')
  await expect(warning).toHaveCount(0)

  await page.clock.setFixedTime(new Date(now))
  await page.reload()
  await expect(warning).toBeVisible()
  // 提醒在页面最上面，标题之前
  const order = await page.evaluate(() => {
    const items = [...document.querySelectorAll('.today-page > *')]
    return items.findIndex(node => node.textContent.includes('手机的日期好像不对'))
      < items.findIndex(node => node.classList.contains('page-header'))
  })
  expect(order).toBe(true)

  // 关掉后当天不再提示，刷新也不出现
  await page.getByRole('button', { name: '知道了，今天不再提示日期问题' }).click()
  await expect(warning).toHaveCount(0)
  await page.reload()
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  await expect(page.getByRole('heading', { name: '还没有学习材料' })).toBeVisible()
  await expect(warning).toHaveCount(0)

  // 第二天日期仍然早于记录到的日期：再提示一次
  await page.clock.setFixedTime(new Date(now + DAY_MS))
  await page.reload()
  await expect(warning).toBeVisible()
})

test('模型服务返回 429 额度不足时，显示引擎给出的原话', async ({ page }) => {
  await mockModel(page, {
    failure: {
      status: 429,
      message: 'You exceeded your current quota, please check your plan and billing details.',
      type: 'insufficient_quota',
    },
  })
  await saveModelSettings(page)
  await page.goto('/documents')
  await chooseMaterialFile(page, { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(longMarkdown(), 'utf8') })

  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-status')).toHaveText('生成失败')
  await expect(item.locator('.materials-error')).toHaveText(INSUFFICIENT_BALANCE_MESSAGE)
  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.locator('.today-error-text')).toHaveText(INSUFFICIENT_BALANCE_MESSAGE)
})

test('本地引擎抛出不带 status 的错误时，作答逐条重试后进入可放弃的状态', async ({ page }) => {
  await page.goto('/settings')
  await expect(page.getByRole('heading', { name: '设置', level: 1 })).toBeVisible()
  // 让引擎保存作答时抛出没有 status 的错误，并放进一条已经重试过 7 次的作答。
  await page.evaluate(async key => {
    const { getEngine } = await import('/src/standalone/engine/index.js')
    getEngine().submitReview = async () => { throw new TypeError('IndexedDB 事务意外中止') }
    window.localStorage.setItem(key, JSON.stringify([{
      review_id: 'rv_stuck_entry_01',
      session_id: null,
      card_id: 'pc_0123456789abcdef01234567',
      selected_index: 0,
      retry: false,
      local_date: '2026-11-30',
      queued_at: Date.now() - 60_000,
      attempts: 7,
      next_attempt_at: 0,
    }]))
  }, OUTBOX_KEY)

  await page.getByRole('link', { name: '今日' }).click()
  const stalled = page.locator('.today-notice', { hasText: '条作答暂时无法保存' })
  await expect(stalled).toHaveText(/1 条作答暂时无法保存/)
  await expect(page.locator('.today-notice', { hasText: '服务器' })).toHaveCount(0)

  await page.getByRole('button', { name: '放弃这些作答' }).click()
  await expect(stalled).toHaveCount(0)
  expect(await page.evaluate(key => window.localStorage.getItem(key), OUTBOX_KEY)).toBeNull()
})

test('压缩率极高的 .docx 解压后超过上限时拒绝导入', async ({ page }) => {
  await page.goto('/documents')
  const filler = ' '.repeat(50 * 1024 * 1024 + 1)
  const xml = `<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>${filler}</w:t></w:r></w:p></w:body></w:document>`
  const bomb = Buffer.from(zipSync({ 'word/document.xml': [strToU8(xml), { level: 9 }] }))
  expect(bomb.length).toBeLessThan(1024 * 1024)

  await chooseMaterialFile(page, {
    name: '炸弹.docx',
    mimeType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    buffer: bomb,
  })
  await expect(page.locator('.sa-message-error')).toHaveText(
    '没有导入「炸弹.docx」：这份 Word 文档解压后太大了（正文超过 50MB），请拆成几份再导入。',
  )
  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()
})

test('读大 PDF 时显示读到第几页，可以停止；离开材料页也会停止读取', async ({ page, context }) => {
  test.slow()
  await page.goto('/documents')
  const pages = Array.from({ length: 400 }, (_, index) => (
    `<section style="break-after: page"><p>第 ${index + 1} 页：物体在不受外力作用时保持静止或匀速直线运动状态。</p></section>`
  )).join('')
  const pdf = await printPdf(context, `<!doctype html><html lang="zh-CN"><body>${pages}</body></html>`)
  const button = page.locator('.materials-import-button')
  // 放慢页面所在进程（含 pdf.js 的 worker），读 400 页要好几秒，来得及停止和离开。
  const cdp = await context.newCDPSession(page)
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 12 })

  await chooseMaterialFile(page, { name: '长书.pdf', mimeType: 'application/pdf', buffer: pdf })
  await expect(button).toHaveText(/^正在读取第 \d+ \/ 400 页…$/)
  await expect(button).toBeDisabled()
  await page.getByRole('button', { name: '停止读取' }).click()
  await expect(page.locator('.sa-message-info')).toHaveText('已停止读取「长书.pdf」，没有导入。')
  await expect(button).toHaveText('导入材料')
  await expect(button).toBeEnabled()

  // 读取中离开材料页：读取停止，回来后可以重新导入，不会多出材料。
  await chooseMaterialFile(page, { name: '长书.pdf', mimeType: 'application/pdf', buffer: pdf })
  await expect(button).toHaveText(/^正在读取第 \d+ \/ 400 页…$/)
  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  await page.getByRole('link', { name: '材料', exact: true }).click()
  await expect(page.locator('.sa-message-info')).toHaveText('已停止读取「长书.pdf」，没有导入。')
  await expect(button).toHaveText('导入材料')
  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()
})

test('超过 2000 页的 PDF 直接拒绝', async ({ page, context }) => {
  test.slow()
  await page.goto('/documents')
  const pages = '<section style="break-after: page">页</section>'.repeat(2001)
  const pdf = await printPdf(context, `<!doctype html><html lang="zh-CN"><body>${pages}</body></html>`)
  await chooseMaterialFile(page, { name: '超长.pdf', mimeType: 'application/pdf', buffer: pdf })
  await expect(page.locator('.sa-message-error')).toHaveText(
    '没有导入「超长.pdf」：这份 PDF 有 2001 页，超过了 2000 页的上限，请拆成几份再导入。',
  )
  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()
})

test('确认框被系统直接关掉（如安卓返回手势）时，按取消处理，不会卡在等待确认', async ({ page }) => {
  await mockModel(page)
  await saveModelSettings(page)
  await page.goto('/documents')
  const markdown = { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(longMarkdown(), 'utf8') }
  await chooseMaterialFile(page, markdown)
  await expect(materialItem(page, DOC).locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')

  await chooseMaterialFile(page, markdown)
  const replace = page.getByRole('dialog', { name: `替换「${DOC}」？` })
  await expect(replace).toBeVisible()
  // 不经过 cancel 事件，直接关闭原生对话框
  await page.evaluate(() => document.querySelector('dialog[open]').close())
  await expect(replace).toBeHidden()
  await expect(page.locator('.sa-message-info')).toHaveText(`没有导入「${DOC}」，原来的材料保持不变。`)
  await expect(page.locator('.materials-import-button')).toBeEnabled()

  // 删除确认框同样处理：关掉后可以再打开
  const item = materialItem(page, DOC)
  await item.getByRole('button', { name: `删除：${DOC}` }).click()
  const remove = page.getByRole('dialog', { name: `删除「${DOC}」？` })
  await expect(remove).toBeVisible()
  await page.evaluate(() => document.querySelector('dialog[open]').close())
  await expect(remove).toBeHidden()
  await item.getByRole('button', { name: `删除：${DOC}` }).click()
  await expect(remove).toBeVisible()
  await remove.getByRole('button', { name: '取消' }).click()
  await expect(page.locator('.materials-item')).toHaveCount(1)
})

test('导出备份前先把还没保存的作答存进进度', async ({ page }) => {
  await mockModel(page)
  await saveModelSettings(page)
  await page.goto('/documents')
  await chooseMaterialFile(page, { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(longMarkdown(), 'utf8') })
  await expect(materialItem(page, DOC).locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')

  await page.getByRole('link', { name: '设置' }).click()
  // 放进一条还没发给引擎的作答（作答队列只在答题、启动、取题时发送）
  const reviewId = await page.evaluate(async key => {
    const { getEngine } = await import('/src/standalone/engine/index.js')
    const today = new Date()
    const localDate = [today.getFullYear(), String(today.getMonth() + 1).padStart(2, '0'), String(today.getDate()).padStart(2, '0')].join('-')
    const session = await getEngine().startSession({ count: 1, localDate })
    const card = session.cards[0]
    const entry = {
      review_id: 'rv_export_flush_01',
      session_id: session.session_id,
      card_id: card.card_id,
      selected_index: card.answer_index,
      retry: false,
      local_date: localDate,
      queued_at: Date.now(),
      attempts: 0,
      next_attempt_at: 0,
    }
    window.localStorage.setItem(key, JSON.stringify([entry]))
    return entry.review_id
  }, OUTBOX_KEY)

  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: '导出备份' }).click()
  const backup = JSON.parse(await readFile(await (await downloadPromise).path(), 'utf8'))
  expect(backup.applied).toContain(reviewId)
  expect(Object.values(backup.days).reduce((sum, day) => sum + day.answered, 0)).toBe(1)
  expect(await page.evaluate(key => window.localStorage.getItem(key), OUTBOX_KEY)).toBeNull()
})

test('启动时申请持久存储，被拒绝也不影响使用', async ({ page }) => {
  await page.addInitScript(() => {
    window.__persistCalls = 0
    if (navigator.storage) {
      navigator.storage.persist = () => {
        window.__persistCalls += 1
        return Promise.reject(new Error('denied'))
      }
    }
  })
  await page.goto('/today')
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  expect(await page.evaluate(() => window.__persistCalls)).toBe(1)
})

test.describe('旧版 WebView', () => {
  test.use({
    userAgent: 'Mozilla/5.0 (Linux; Android 9; MI 8 Build/PKQ1.180729.001; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/95.0.4638.74 Mobile Safari/537.36',
  })

  test('内核版本低于 100 时不启动应用，说明怎么更新', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByRole('alert')).toHaveText(
      '手机系统的 WebView 版本太旧（版本 95），请在应用商店更新「Android System WebView」或「Chrome」后再打开。',
    )
    await expect(page.getByRole('navigation', { name: '底部导航' })).toHaveCount(0)
    await expect(page.getByRole('heading', { name: '今日' })).toHaveCount(0)
  })
})

test.describe('新版 WebView', () => {
  test.use({
    userAgent: 'Mozilla/5.0 (Linux; Android 14; Pixel 8; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/131.0.6778.39 Mobile Safari/537.36',
  })

  test('内核版本够新时照常启动', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
    await expect(page.getByText('WebView 版本太旧')).toHaveCount(0)
  })
})
