import { strToU8, zipSync } from 'fflate'
import { expect, test as base } from '@playwright/test'

/* ═══════════════════════════════════════════════════════════════════
   独立版本端到端测试的共用部分

   - 每个用例自动检查：没有任何发往 /api/ 的请求，页面没有报错。
   - 模型服务用 page.route 拦截 **\/chat/completions 模拟，题目按请求现场生成：
     选择题的正确选项以"正确选项"开头，干扰项以"干扰项"开头；判断题的答案总是"正确"。
   ═══════════════════════════════════════════════════════════════════ */

export const MODEL_BASE_URL = 'https://llm.example.com/v1'
export const MODEL_NAME = 'test-model'

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
}

export const test = base.extend({
  apiRequests: [async ({ context }, use) => {
    const requests = []
    context.on('request', request => {
      const { pathname } = new URL(request.url())
      if (pathname === '/api' || pathname.startsWith('/api/')) {
        requests.push(`${request.method()} ${request.url()}`)
      }
    })
    await use(requests)
    expect(requests, '独立版本不应请求任何 /api/ 地址').toEqual([])
  }, { auto: true }],

  pageProblems: [async ({ page }, use) => {
    const problems = []
    page.on('pageerror', error => problems.push(`pageerror: ${error.message}`))
    page.on('console', message => {
      if (message.type() !== 'error') return
      // 模拟模型服务返回 401 等错误时，浏览器会把失败的请求记成资源错误。
      if (/Failed to load resource/.test(message.text())) return
      problems.push(`console: ${message.text()}`)
    })
    await use(problems)
    expect(problems, '页面不应报错').toEqual([])
  }, { auto: true }],
})

export { expect }

/**
 * 模拟 OpenAI 兼容的 chat completions。返回的 state 可以在用例中途修改：
 * state.failure = { status, message, type } 让之后的请求失败，设为 null 恢复；
 * state.unusable = 原文 => boolean：为 true 的窗口返回不是 JSON 的内容（这段出不了题）。
 */
export async function mockModel(page, { failure = null, unusable = null } = {}) {
  const state = { failure, unusable, requests: [], questionCount: 0 }
  await page.route('**/chat/completions', async route => {
    const request = route.request()
    if (request.method() === 'OPTIONS') {
      await route.fulfill({ status: 204, headers: CORS_HEADERS })
      return
    }
    const body = request.postDataJSON()
    state.requests.push({ authorization: request.headers().authorization, body })
    if (state.failure) {
      await route.fulfill({
        status: state.failure.status,
        headers: CORS_HEADERS,
        contentType: 'application/json',
        body: JSON.stringify({
          error: { message: state.failure.message ?? 'error', type: state.failure.type ?? null },
        }),
      })
      return
    }
    const system = body.messages[0]?.content ?? ''
    const user = body.messages.at(-1)?.content ?? ''
    let content
    if (system.includes('连接测试')) {
      content = JSON.stringify({ ok: true })
    } else if (state.unusable?.(user)) {
      content = '这段内容出不了题。'
    } else {
      const trueFalse = user.includes('道 true_false 题')
      const original = user.split('原文段落：\n')[1]?.split('\n\n出题要求')[0] ?? ''
      const source = original.replace(/\s+/g, ' ').slice(0, 60)
      const questions = [0, 1, 2].map(() => {
        state.questionCount += 1
        const n = state.questionCount
        return trueFalse
          ? {
              question: `判断第 ${n} 题：材料里的这个说法成立。`,
              options: ['正确', '错误'],
              answer: '正确',
              explanation: `第 ${n} 题的解析：原文直接这样写。`,
              source,
            }
          : {
              question: `第 ${n} 题：下面哪一项是材料里提到的要点？`,
              options: [`正确选项 ${n}`, `干扰项甲 ${n}`, `干扰项乙 ${n}`, `干扰项丙 ${n}`],
              answer: `正确选项 ${n}`,
              explanation: `第 ${n} 题的解析：原文直接这样写。`,
              source,
            }
      })
      content = JSON.stringify({ questions })
    }
    await route.fulfill({
      status: 200,
      headers: CORS_HEADERS,
      contentType: 'application/json',
      body: JSON.stringify({
        id: `chatcmpl-${state.requests.length}`,
        object: 'chat.completion',
        choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
      }),
    })
  })
  return state
}

/** 在设置页填好模型服务并保存。 */
export async function saveModelSettings(page, { apiKey = 'sk-test-key' } = {}) {
  await page.goto('/settings')
  await page.getByLabel('API Key', { exact: true }).fill(apiKey)
  await page.getByLabel('接口地址').fill(MODEL_BASE_URL)
  await page.getByLabel('模型名').fill(MODEL_NAME)
  await page.getByRole('button', { name: '保存', exact: true }).first().click()
  await expect(page.getByText('已保存。')).toBeVisible()
}

/** 一份够长的 Markdown：6 段，每段约 300 字，切成 6 个片段、3 个出题窗口。 */
export function longMarkdown(topic = '力学') {
  const paragraphs = Array.from({ length: 6 }, (_, index) => {
    const sentence = `${topic}第${index + 1}节说明：物体在不受外力作用时保持静止或匀速直线运动状态，这一性质叫做惯性。`
    return `## 第 ${index + 1} 节\n\n${sentence.repeat(7)}`
  })
  return `# ${topic}讲义\n\n${paragraphs.join('\n\n')}\n`
}

/** 用 fflate 现场生成一个最小的 .docx：几段正文加一张表。 */
export function minimalDocx() {
  const paragraph = text => `<w:p><w:r><w:t xml:space="preserve">${text}</w:t></w:r></w:p>`
  const cell = text => `<w:tc>${paragraph(text)}</w:tc>`
  const body = [
    paragraph('热学讲义'),
    ...Array.from({ length: 4 }, (_, index) => paragraph(
      `第${index + 1}部分：温度是表示物体冷热程度的物理量，热量总是自发地从高温物体传到低温物体。`.repeat(6),
    )),
    `<w:tbl><w:tr>${cell('物理量')}${cell('单位')}</w:tr><w:tr>${cell('热量')}${cell('焦耳')}</w:tr></w:tbl>`,
  ].join('')
  const xml = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>${body}</w:body></w:document>`
  return Buffer.from(zipSync({
    '[Content_Types].xml': strToU8('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>'),
    'word/document.xml': strToU8(xml),
  }))
}

/** 用浏览器现场打印一份 PDF。footer 为 true 时每页底部带"Page n of N"。 */
export async function printPdf(context, html, { footer = false } = {}) {
  const page = await context.newPage()
  try {
    await page.setContent(html)
    return await page.pdf({
      format: 'A4',
      printBackground: true,
      displayHeaderFooter: footer,
      headerTemplate: '<span></span>',
      footerTemplate: '<div style="width:100%;font-size:10px;text-align:center">Page <span class="pageNumber"></span> of <span class="totalPages"></span></div>',
      margin: { top: '15mm', bottom: '20mm', left: '12mm', right: '12mm' },
    })
  } finally {
    await page.close()
  }
}

/** 在材料页选择一个文件导入。 */
export async function chooseMaterialFile(page, file) {
  await page.locator('#materials-file').setInputFiles(file)
}

/** 回答当前这道题：correct 为 true 时选正确答案，否则选一个错的。 */
export async function answerCurrent(page, { correct }) {
  await expect(page.locator('.practice-option').first()).toBeVisible()
  const texts = await page.locator('.practice-option-text').allTextContents()
  const right = texts.findIndex(text => text.startsWith('正确选项') || text === '正确')
  expect(right, `找不到正确选项：${texts.join(' / ')}`).toBeGreaterThanOrEqual(0)
  const index = correct ? right : texts.findIndex((_, position) => position !== right)
  await page.locator('.practice-option').nth(index).click()
  await expect(page.locator('.practice-feedback')).toBeVisible()
}

export async function expectNoHorizontalScroll(page) {
  const size = await page.evaluate(() => ({
    width: window.innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }))
  expect(size.scrollWidth).toBeLessThanOrEqual(size.width)
}

/** 材料页里某份材料的那一项。 */
export function materialItem(page, name) {
  return page.locator('.materials-item').filter({ has: page.getByRole('heading', { name, exact: true }) })
}
