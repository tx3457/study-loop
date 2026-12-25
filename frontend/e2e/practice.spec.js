import { randomUUID } from 'node:crypto'
import { expect, test } from '@playwright/test'

const API_PREFIX = '/api'
const OUTBOX_KEY = 'study-loop.practice.outbox.v1'
const COUNT_KEY = 'study-loop.practice.count.v1'
const TODAY_CACHE_KEY = 'study-loop.practice.today.v1'
const CARD_ID_PATTERN = /^pc_[0-9a-f]{24}$/
const UUID_V4_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i
const LOCAL_DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/
const DOC_A = '线性代数 第一章.pdf'
const DOC_B = 'notes.v2 概率.md'

const CARDS = [
  {
    card_id: 'pc_a1a1a1a1a1a1a1a1a1a1a1a1',
    document_id: DOC_A,
    type: 'choice',
    question: '方阵 A 可逆的充要条件是什么？',
    options: ['行列式不为零', '所有元素非负', '是对称矩阵', '有一行全为零'],
    answer_index: 0,
    explanation: '方阵可逆当且仅当它的行列式不等于零。',
    source: '定理 2.3：n 阶方阵 A 可逆的充分必要条件是 det(A) ≠ 0。',
    page_number: 12,
    kind: 'review',
    streak: 2,
  },
  {
    card_id: 'pc_b2b2b2b2b2b2b2b2b2b2b2b2',
    document_id: DOC_A,
    type: 'choice',
    question: '同阶方阵相乘一般满足哪条运算律？',
    options: ['交换律', '结合律', '消去律', '以上都满足'],
    answer_index: 1,
    explanation: '矩阵乘法满足结合律，但一般不满足交换律。',
    source: '矩阵乘法满足结合律 (AB)C = A(BC)。',
    page_number: null,
    kind: 'new',
    streak: 0,
  },
  {
    card_id: 'pc_c3c3c3c3c3c3c3c3c3c3c3c3',
    document_id: DOC_B,
    type: 'true_false',
    question: '概率为零的事件一定不会发生。',
    options: ['正确', '错误'],
    answer_index: 1,
    explanation: '连续型随机变量取某个具体值的概率为零，但这个值仍可能被取到。',
    source: '',
    page_number: null,
    kind: 'new',
    streak: 0,
  },
]

test.beforeEach(async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.route('https://fonts.googleapis.com/**', route => route.fulfill({
    status: 200,
    contentType: 'text/css',
    body: '',
  }))
  await page.route('https://fonts.gstatic.com/**', route => route.fulfill({
    status: 204,
    body: '',
  }))
})

function localDate(offsetDays = 0) {
  const now = new Date()
  now.setDate(now.getDate() + offsetDays)
  return [
    now.getFullYear(),
    String(now.getMonth() + 1).padStart(2, '0'),
    String(now.getDate()).padStart(2, '0'),
  ].join('-')
}

function deck(documentId, { build = {}, ...counts } = {}) {
  return {
    document_id: documentId,
    total: 0,
    new: 0,
    due: 0,
    mastered: 0,
    ...counts,
    build: {
      status: 'not_started',
      covered_chunks: 0,
      total_chunks: 20,
      error: null,
      ...build,
    },
  }
}

function todayBody(overrides = {}) {
  return {
    date: localDate(),
    due_count: 0,
    new_count: 0,
    answered_today: 0,
    correct_today: 0,
    daily_goal: 10,
    streak_days: 0,
    suggested_document_id: null,
    decks: [],
    ...overrides,
  }
}

function sessionBody(cards, overrides = {}) {
  return {
    session_id: 'ps_round1',
    date: localDate(),
    cards,
    remaining_due: 0,
    remaining_new: 0,
    deck: null,
    ...overrides,
  }
}

// Failed requests are part of the offline scenarios; the browser logs them as
// resource errors, which say nothing about the page itself.
function trackBrowserProblems(page, { allowFailedRequests = false } = {}) {
  const problems = []
  page.on('console', message => {
    if (message.type() !== 'error' && message.type() !== 'warning') return
    if (allowFailedRequests && /Failed to load resource/.test(message.text())) return
    problems.push(`${message.type()}: ${message.text()}`)
  })
  page.on('pageerror', error => problems.push(`pageerror: ${error.message}`))
  return problems
}

async function mockApi(page, handler) {
  const unexpectedRequests = []
  await page.route(
    url => url.pathname.startsWith(`${API_PREFIX}/`),
    async route => {
      const request = route.request()
      const url = new URL(request.url())
      const path = url.pathname.slice(API_PREFIX.length)
      let response = await handler({ path, request, url })

      if (!response && request.method() === 'GET' && path === '/documents') {
        response = { body: { documents: [] } }
      }
      if (!response && request.method() === 'GET' && path === '/knowledge-bases/capabilities') {
        response = { body: { enabled: false, available: false, web_search_available: false } }
      }
      if (
        !response
        && request.method() === 'GET'
        && path === '/tutor/tasks'
        && url.searchParams.get('active') === 'true'
      ) {
        response = { body: { items: [] } }
      }
      if (!response && request.method() === 'GET' && path === '/learning-paths/current') {
        response = { body: null }
      }
      if (!response && request.method() === 'GET' && path === '/health/providers') {
        response = { body: { status: 'ready', providers: {} } }
      }

      if (!response) {
        unexpectedRequests.push(`${request.method()} ${path}`)
        await route.fulfill({
          status: 500,
          contentType: 'application/json',
          body: JSON.stringify({ detail: `Unexpected E2E API request: ${request.method()} ${path}` }),
        })
        return
      }
      if (response.abort) {
        await route.abort(response.abort)
        return
      }
      await route.fulfill({
        status: response.status || 200,
        contentType: 'application/json',
        body: JSON.stringify(response.body),
      })
    },
  )
  return unexpectedRequests
}

async function expectNoHorizontalScroll(page) {
  const viewport = await page.evaluate(() => ({
    width: window.innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }))
  expect(viewport.scrollWidth).toBe(viewport.width)
}

function readOutbox(page) {
  return page.evaluate(key => JSON.parse(window.localStorage.getItem(key) || '[]'), OUTBOX_KEY)
}

function monthDay(date) {
  const [, month, day] = date.split('-').map(Number)
  return `${month} 月 ${day} 日`
}

function outboxEntry(cardId, overrides = {}) {
  return {
    review_id: randomUUID(),
    session_id: 'ps_seeded',
    card_id: cardId,
    selected_index: 0,
    retry: false,
    local_date: localDate(),
    queued_at: Date.now() - 60_000,
    attempts: 0,
    next_attempt_at: 0,
    ...overrides,
  }
}

// Seeds the outbox once per tab, so a reload does not put the entries back.
async function seedOutbox(page, entries) {
  await page.addInitScript(({ key, value }) => {
    if (window.sessionStorage.getItem('e2e-outbox-seeded')) return
    window.sessionStorage.setItem('e2e-outbox-seeded', '1')
    window.localStorage.setItem(key, value)
  }, { key: OUTBOX_KEY, value: JSON.stringify(entries) })
}

function reviewAccepted(body, today = { answered: 1, correct: 1, daily_goal: 10, streak_days: 1 }) {
  const card = CARDS.find(item => item.card_id === body.card_id)
  return {
    body: {
      review_id: body.review_id,
      card_id: body.card_id,
      correct: body.selected_index === card.answer_index,
      answer_index: card.answer_index,
      applied: true,
      next_due: localDate(1),
      interval_days: 1,
      today,
    },
  }
}

test('mock cards use the backend card id format', () => {
  for (const card of CARDS) expect(card.card_id).toMatch(CARD_ID_PATTERN)
})

test('today is the landing page and explains an empty library and a finished day', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  let today = todayBody()
  const unexpectedRequests = await mockApi(page, ({ path, request, url }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      expect(url.searchParams.get('local_date')).toMatch(LOCAL_DATE_PATTERN)
      return { body: today }
    }
    return null
  })

  await page.goto('/')
  await expect(page).toHaveURL(/\/today$/)
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  await expect(page.getByRole('heading', { name: '还没有学习材料' })).toBeVisible()
  await expect(page.getByRole('link', { name: '去添加材料' })).toHaveAttribute('href', '/documents')
  await expectNoHorizontalScroll(page)

  today = todayBody({
    answered_today: 12,
    correct_today: 10,
    streak_days: 4,
    decks: [deck(DOC_A, { total: 18, mastered: 18, build: { status: 'complete', covered_chunks: 20 } })],
  })
  await page.goto('/some/unknown/page')
  await expect(page).toHaveURL(/\/today$/)
  const done = page.getByRole('region', { name: '今天的题都做完了' })
  await expect(done).toContainText('明天再来')
  await expect(page.getByText('连续学习 4 天')).toBeVisible()
  await expect(page.getByText('今天的目标完成了')).toBeVisible()
  await expect(page.getByText('新题 0 · 待复习 0 · 已掌握 18')).toBeVisible()
  await expect(page.getByRole('link', { name: '开始学习' })).toHaveCount(0)
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today builds cards for the suggested material, polls progress, and stops once ready', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  let phase = 'not_started'
  let todayRequests = 0
  const buildRequests = []
  const sessionRequests = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      todayRequests += 1
      if (phase === 'not_started') {
        return {
          body: todayBody({
            suggested_document_id: DOC_B,
            decks: [deck(DOC_A), deck(DOC_B)],
          }),
        }
      }
      if (phase === 'building') {
        phase = 'ready'
        return {
          body: todayBody({
            suggested_document_id: DOC_B,
            decks: [deck(DOC_A), deck(DOC_B, { build: { status: 'building', covered_chunks: 8 } })],
          }),
        }
      }
      return {
        body: todayBody({
          new_count: 6,
          suggested_document_id: DOC_B,
          decks: [
            deck(DOC_A),
            deck(DOC_B, { total: 6, new: 6, build: { status: 'ready', covered_chunks: 12 } }),
          ],
        }),
      }
    }
    if (request.method() === 'POST' && path === '/practice/decks/build') {
      const body = request.postDataJSON()
      buildRequests.push(body)
      phase = 'building'
      return {
        body: { deck: deck(body.document_id, { build: { status: 'building', covered_chunks: 0 } }) },
      }
    }
    if (request.method() === 'POST' && path === '/practice/sessions') {
      const body = request.postDataJSON()
      sessionRequests.push(body)
      return { body: sessionBody(body.document_id ? [CARDS[2]] : CARDS.slice(0, 2)) }
    }
    return null
  })

  await page.goto('/today')
  const prepare = page.getByRole('region', { name: '先为材料生成题卡' })
  await expect(prepare).toContainText(`根据「${DOC_B}」的内容`)
  await expect(page.getByText('还没有题卡')).toHaveCount(2)
  await prepare.getByRole('button', { name: '生成题卡' }).click()

  const building = page.getByRole('region', { name: '正在准备题卡' })
  await expect(building).toContainText('已覆盖 0 / 20 段')
  expect(buildRequests).toEqual([{ document_id: DOC_B, local_date: expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/) }])

  // Polling every 3 seconds while a deck builds picks up progress, then the ready deck.
  await expect(building).toContainText('已覆盖 8 / 20 段', { timeout: 8_000 })
  const start = page.getByRole('link', { name: '开始学习' })
  await expect(start).toBeVisible({ timeout: 8_000 })
  await expect(page.getByRole('region', { name: '开始今天的学习' })).toContainText('6 张新题')
  // The prefetched group has two cards, so the estimate follows it rather than the group size.
  await expect(page.getByRole('region', { name: '开始今天的学习' })).toContainText('这一组 2 题，约 1 分钟')

  const settledRequests = todayRequests
  await page.waitForTimeout(3_500)
  expect(todayRequests).toBe(settledRequests)

  // A single material is practiced through its own link; the id keeps spaces and dots.
  const practiceThis = page.getByRole('link', { name: `练这份：${DOC_B}` })
  await expect(practiceThis).toHaveAttribute('href', `/practice?${new URLSearchParams({ document: DOC_B, count: '5' })}`)
  await practiceThis.click()
  await expect(page.getByRole('heading', { name: CARDS[2].question })).toBeVisible()
  expect(sessionRequests.at(-1)).toEqual({ count: 5, document_id: DOC_B, local_date: localDate() })
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today shows a failed build with its reason and retries it', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const failure = '这份材料里没有识别出文字，请换一份材料再试。'
  let retried = false
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return {
        body: todayBody({
          decks: [deck(DOC_A, {
            build: retried
              ? { status: 'building', covered_chunks: 1 }
              : { status: 'failed', error: failure },
          })],
        }),
      }
    }
    if (request.method() === 'POST' && path === '/practice/decks/build') {
      expect(request.postDataJSON()).toEqual({ document_id: DOC_A, local_date: expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/) })
      retried = true
      return { body: { deck: deck(DOC_A, { build: { status: 'building', covered_chunks: 0 } }) } }
    }
    return null
  })

  await page.goto('/today')
  const failed = page.getByRole('region', { name: '题卡没有生成成功' })
  await expect(failed).toContainText(failure)
  await expect(page.getByText('生成失败', { exact: true })).toBeVisible()
  await failed.getByRole('button', { name: '重试生成' }).click()
  await expect(page.getByRole('region', { name: '正在准备题卡' })).toContainText('已覆盖 0 / 20 段')
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today keeps the last data, tells offline from server errors, and keeps the group size', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  let mode = 'online'
  let sessionRequests = 0
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      if (mode === 'offline') return { abort: 'internetdisconnected' }
      if (mode === 'server-error') return { status: 500, body: { detail: '数据库暂时不可用' } }
      return {
        body: todayBody(mode === 'online'
          ? {
            due_count: 4, new_count: 12, answered_today: 5, correct_today: 4, streak_days: 3,
            suggested_document_id: DOC_A,
            decks: [deck(DOC_A, { total: 18, new: 12, due: 4, mastered: 1, build: { status: 'ready', covered_chunks: 6 } })],
          }
          : {
            due_count: 0, new_count: 12, answered_today: 6, correct_today: 5, streak_days: 3,
            decks: [deck(DOC_A, { total: 18, new: 12, due: 0, mastered: 1, build: { status: 'ready', covered_chunks: 6 } })],
          }),
      }
    }
    if (request.method() === 'POST' && path === '/practice/sessions') {
      if (mode === 'offline') return { abort: 'internetdisconnected' }
      sessionRequests += 1
      return { body: sessionBody(CARDS) }
    }
    return null
  })

  await page.goto('/today')
  const action = page.getByRole('region', { name: '开始今天的学习' })
  await expect(action).toContainText('4 张到期复习 · 12 张新题')
  await expect(page.getByText('连续学习 3 天')).toBeVisible()
  await expect(page.getByRole('progressbar', { name: '今日目标进度' })).toHaveAttribute('aria-valuenow', '5')
  const sizes = page.getByRole('group', { name: '每组题量' })
  await expect(sizes.getByRole('button', { name: '5 题' })).toHaveAttribute('aria-pressed', 'true')
  await sizes.getByRole('button', { name: '10 题' }).click()
  await expect(sizes.getByRole('button', { name: '10 题' })).toHaveAttribute('aria-pressed', 'true')
  // The prefetched group only has three cards; that is what the estimate shows.
  await expect(action).toContainText('这一组 3 题，约 2 分钟')
  await expect(page.getByRole('link', { name: '开始学习' })).toHaveAttribute('href', '/practice?count=10')
  await expect.poll(() => sessionRequests).toBeGreaterThan(0)

  mode = 'offline'
  await page.reload()
  await expect(page.getByText('当前连不上服务器，显示的是上次的数据')).toBeVisible()
  await expect(page.getByRole('region', { name: '开始今天的学习' })).toContainText('4 张到期复习 · 12 张新题')
  await expect(page.getByRole('group', { name: '每组题量' }).getByRole('button', { name: '10 题' }))
    .toHaveAttribute('aria-pressed', 'true')
  // Without a prefetch the estimate is due cards plus the suggested material's new cards.
  await expect(page.getByRole('region', { name: '开始今天的学习' })).toContainText('这一组 10 题，约 7 分钟')

  mode = 'server-error'
  await page.getByRole('button', { name: '重试' }).click()
  await expect(page.getByText('服务器返回了错误（数据库暂时不可用），显示的是上次的数据')).toBeVisible()
  await expect(page.getByText('当前连不上服务器，显示的是上次的数据')).toHaveCount(0)

  mode = 'reviews-done'
  await page.getByRole('button', { name: '重试' }).click()
  await expect(page.locator('.today-notice')).toHaveCount(0)
  const more = page.getByRole('region', { name: '今天没有待复习的题了' })
  await expect(more).toContainText('12 张新题')
  await expect(more.getByRole('link', { name: '继续学新题' })).toBeVisible()
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('a full round reveals answers on one tap, repeats the missed card last, and finishes', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  await page.addInitScript(key => window.localStorage.setItem(key, '3'), COUNT_KEY)
  const sessionRequests = []
  const reviews = []
  const stats = { answered: 5, correct: 4 }
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return {
        body: todayBody({
          due_count: 1, new_count: 2, answered_today: 5, correct_today: 4, streak_days: 3,
          decks: [
            deck(DOC_A, { total: 2, new: 1, due: 1, build: { status: 'ready', covered_chunks: 4 } }),
            deck(DOC_B, { total: 1, new: 1, build: { status: 'ready', covered_chunks: 2 } }),
          ],
        }),
      }
    }
    if (request.method() === 'POST' && path === '/practice/sessions') {
      sessionRequests.push(request.postDataJSON())
      return sessionRequests.length === 1
        ? { body: sessionBody(CARDS, { remaining_new: 4 }) }
        : {
          body: sessionBody([], {
            session_id: 'ps_round2',
            deck: deck(DOC_B, { total: 1, build: { status: 'building', covered_chunks: 3 } }),
          }),
        }
    }
    if (request.method() === 'POST' && path === '/practice/reviews') {
      const body = request.postDataJSON()
      reviews.push(body)
      const card = CARDS.find(item => item.card_id === body.card_id)
      const correct = body.selected_index === card.answer_index
      if (!body.retry) {
        stats.answered += 1
        if (correct) stats.correct += 1
      }
      return {
        body: {
          review_id: body.review_id,
          card_id: body.card_id,
          correct,
          answer_index: card.answer_index,
          applied: true,
          next_due: '2026-12-01',
          interval_days: 1,
          today: { ...stats, daily_goal: 10, streak_days: 3 },
        },
      }
    }
    return null
  })

  const prefetched = page.waitForResponse(response => (
    new URL(response.url()).pathname === `${API_PREFIX}/practice/sessions`
  ))
  await page.goto('/today')
  await prefetched
  await expect(page.getByRole('region', { name: '开始今天的学习' })).toContainText('1 张到期复习 · 2 张新题')
  await page.getByRole('link', { name: '开始学习' }).click()
  await expect(page).toHaveURL(/\/practice\?count=3$/)

  // The practice screen is immersive on phones and starts from the prefetched cards.
  await expect(page.locator('.tab-bar')).toBeHidden()
  await expect(page.locator('.mobile-header')).toBeHidden()
  const question = page.getByRole('heading', { level: 1 })
  await expect(question).toHaveText(CARDS[0].question)
  expect(sessionRequests).toEqual([{ count: 3, document_id: null, local_date: localDate() }])
  await expect(page.getByText('1 / 3', { exact: true })).toBeVisible()
  await expect(page.getByText('复习', { exact: true })).toBeVisible()
  await expect(page.getByText(DOC_A, { exact: true })).toBeVisible()
  await expectNoHorizontalScroll(page)

  const options = page.getByRole('group', { name: CARDS[0].question }).getByRole('button')
  await expect(options).toHaveCount(4)
  for (const box of await Promise.all((await options.all()).map(option => option.boundingBox()))) {
    expect(box.height).toBeGreaterThanOrEqual(52)
  }
  await expect(page.getByRole('button', { name: '下一题' })).toHaveCount(0)

  // Q1: one tap reveals the answer, the explanation and a collapsed source.
  await options.filter({ hasText: '行列式不为零' }).click()
  await expect(options.filter({ hasText: '行列式不为零' })).toContainText('正确答案')
  const feedback = page.getByRole('region', { name: '解析' })
  await expect(feedback).toContainText('答对了')
  await expect(feedback).toContainText(CARDS[0].explanation)
  const next = page.getByRole('button', { name: '下一题' })
  await expect(next).toBeFocused()
  await expect(page.getByText(CARDS[0].source)).toBeHidden()
  await feedback.getByText('原文依据').click()
  await expect(page.getByText(CARDS[0].source)).toBeVisible()
  await expect(feedback).toContainText('第 12 页')
  const nextBox = await next.boundingBox()
  expect(nextBox.height).toBeGreaterThanOrEqual(52)
  expect(nextBox.y + nextBox.height).toBeGreaterThan(844 - 90)
  await page.waitForTimeout(400)
  await expect(question).toHaveText(CARDS[0].question)
  // Answers that reach the server within a moment never flash a "pending sync" hint.
  await expect(page.getByText('条作答待同步')).toHaveCount(0)
  await next.click()

  // Q2: a wrong tap marks both options and queues the card for one more try.
  await expect(question).toHaveText(CARDS[1].question)
  await expect(page.getByText('新题', { exact: true })).toBeVisible()
  const options2 = page.getByRole('group', { name: CARDS[1].question }).getByRole('button')
  await options2.filter({ hasText: '交换律' }).click()
  await expect(options2.filter({ hasText: '交换律' })).toContainText('你的选择')
  await expect(options2.filter({ hasText: '结合律' })).toContainText('正确答案')
  await expect(page.getByRole('region', { name: '解析' }))
    .toContainText('答错了，正确答案是 B。这题会在本组最后再出现一次。')
  await expect(page.getByText('2 / 4', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: '下一题' }).click()

  // Q3: keyboard answers with a digit and moves on with Enter.
  await expect(question).toHaveText(CARDS[2].question)
  await page.keyboard.press('2')
  await expect(page.getByRole('region', { name: '解析' })).toContainText('答对了')
  await expect(page.getByRole('region', { name: '解析' }).getByText('原文依据')).toHaveCount(0)
  await page.keyboard.press('Enter')

  // Q4: the missed card comes back once, labelled as a retry.
  await expect(question).toHaveText(CARDS[1].question)
  await expect(page.getByText('再做一遍', { exact: true })).toBeVisible()
  await expect(page.getByText('4 / 4', { exact: true })).toBeVisible()
  await page.getByRole('group', { name: CARDS[1].question }).getByRole('button', { name: /结合律/ }).click()
  await expect(page.getByRole('region', { name: '解析' })).toContainText('答对了')
  await page.getByRole('button', { name: '查看结果' }).click()

  await expect(page.getByRole('heading', { name: '这一组做完了' })).toBeVisible()
  await expect(page.locator('.practice-done-score')).toHaveText('做了 3 题，答对 2 题')
  await expect(page.getByText('再做一遍 1 题，答对 1 题')).toBeVisible()
  await expect(page.locator('.practice-done-progress')).toContainText('已答 8 / 10 题')
  await expect(page.locator('.practice-done-progress')).toContainText('连续学习 3 天')
  await expect(page.getByRole('progressbar', { name: '今日目标进度' })).toHaveAttribute('aria-valuenow', '8')
  await expect(page.getByRole('link', { name: '回到今日' })).toHaveAttribute('href', '/today')
  await expectNoHorizontalScroll(page)

  expect(reviews.map(({ card_id: cardId, selected_index: selected, retry }) => [cardId, selected, retry])).toEqual([
    ['pc_a1a1a1a1a1a1a1a1a1a1a1a1', 0, false],
    ['pc_b2b2b2b2b2b2b2b2b2b2b2b2', 0, false],
    ['pc_c3c3c3c3c3c3c3c3c3c3c3c3', 1, false],
    ['pc_b2b2b2b2b2b2b2b2b2b2b2b2', 1, true],
  ])
  for (const review of reviews) {
    expect(review.review_id).toMatch(UUID_V4_PATTERN)
    expect(review.session_id).toBe('ps_round1')
    expect(review.local_date).toBe(localDate())
  }
  expect(new Set(reviews.map(review => review.review_id)).size).toBe(4)
  expect(await readOutbox(page)).toEqual([])

  // Another round asks the server again; an empty round explains that new cards are on the way.
  await page.getByRole('button', { name: '再来一组' }).click()
  await expect(page.getByRole('heading', { name: '现在没有要练的题' })).toBeVisible()
  await expect(page.getByText('新题正在准备中，稍后回来就能开始。')).toBeVisible()
  expect(sessionRequests).toHaveLength(2)
  await page.getByRole('link', { name: '回到今日', exact: true }).click()
  await expect(page).toHaveURL(/\/today$/)
  await expect(page.locator('.tab-bar')).toBeVisible()
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('one card that keeps failing backs off without blocking the others and ends up unsyncable', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  await page.clock.install()
  const [cardA, cardB, cardC] = CARDS.map(card => card.card_id)
  const attempts = []
  let network = 'down'
  let brokenCard = cardB
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'POST' && path === '/practice/sessions') {
      return { body: sessionBody(CARDS) }
    }
    if (request.method() === 'GET' && path === '/practice/today') {
      return { body: todayBody({ decks: [deck(DOC_A, { total: 3, build: { status: 'complete' } })] }) }
    }
    if (request.method() === 'POST' && path === '/practice/reviews') {
      const body = request.postDataJSON()
      if (network === 'down') {
        attempts.push({ ...body, outcome: 'offline' })
        return { abort: 'internetdisconnected' }
      }
      if (body.card_id === brokenCard) {
        attempts.push({ ...body, outcome: '503' })
        return { status: 503, body: { detail: '作答暂时没有保存成功，请稍后重试' } }
      }
      attempts.push({ ...body, outcome: 'ok' })
      return reviewAccepted(body)
    }
    return null
  })
  const attemptsFor = cardId => attempts.filter(attempt => attempt.card_id === cardId)

  await page.goto('/practice?count=3')
  const question = page.locator('.practice-question')
  await expect(question).toHaveText(CARDS[0].question)

  // Offline: the result shows at once, the answer waits in the queue and a hint appears.
  await page.getByRole('button', { name: '行列式不为零' }).click()
  await expect(page.getByRole('region', { name: '解析' })).toContainText('答对了')
  await expect(page.getByText('1 条作答待同步')).toBeVisible()
  const [queued] = await readOutbox(page)
  expect(queued).toMatchObject({ card_id: cardA, selected_index: 0, retry: false, session_id: 'ps_round1' })
  expect(queued.review_id).toMatch(UUID_V4_PATTERN)

  // Back online: the online event resends it with the same review id.
  network = 'up'
  await page.evaluate(() => window.dispatchEvent(new Event('online')))
  await expect(page.getByText('条作答待同步')).toHaveCount(0)
  expect(await readOutbox(page)).toEqual([])

  // A 503 only holds back its own card: the next card is sent straight away.
  await page.getByRole('button', { name: '下一题' }).click()
  await expect(question).toHaveText(CARDS[1].question)
  const questionTop = () => question.evaluate(element => element.offsetTop)
  const topBeforeHint = await questionTop()
  await page.getByRole('button', { name: '结合律' }).click()
  await expect.poll(() => attemptsFor(cardB).length).toBe(1)
  await expect(page.getByText('1 条作答待同步')).toBeVisible()
  // The hint sits at the end of the card's info line, so the question does not move.
  expect(await questionTop()).toBe(topBeforeHint)
  await page.getByRole('button', { name: '下一题' }).click()
  await expect(question).toHaveText(CARDS[2].question)
  await page.getByRole('button', { name: '错误' }).click()
  await expect.poll(() => attemptsFor(cardC).map(attempt => attempt.outcome)).toEqual(['ok'])
  expect(attemptsFor(cardB)).toHaveLength(1)
  await page.getByRole('button', { name: '查看结果' }).click()
  await expect(page.getByText('1 条作答待同步，联网后会自动补发，统计以同步后为准。')).toBeVisible()

  // With the device online all along, a timer retries it with growing delays up to the limit.
  for (let attempt = 2; attempt <= 8; attempt += 1) {
    await page.clock.fastForward(5 * 60_000)
    await expect.poll(() => attemptsFor(cardB).length).toBe(attempt)
  }
  await page.clock.fastForward(30 * 60_000)
  await page.waitForTimeout(300)
  expect(attemptsFor(cardB)).toHaveLength(8)
  expect(await readOutbox(page)).toEqual([expect.objectContaining({ card_id: cardB, attempts: 8 })])

  // Today offers to retry or discard it; a retry after the server recovers clears it.
  await page.getByRole('link', { name: '回到今日', exact: true }).click()
  const notice = page.getByRole('alert').filter({ hasText: '1 条作答暂时无法同步' })
  await expect(notice).toBeVisible()
  await expect(notice.getByRole('button', { name: '放弃' })).toBeVisible()
  brokenCard = null
  await notice.getByRole('button', { name: '重试' }).click()
  await expect(notice).toHaveCount(0)
  await expect.poll(() => readOutbox(page)).toEqual([])

  expect(attemptsFor(cardA).map(attempt => attempt.outcome)).toEqual(['offline', 'ok'])
  expect(attemptsFor(cardB).map(attempt => attempt.outcome)).toEqual([...Array(8).fill('503'), 'ok'])
  for (const cardId of [cardA, cardB]) {
    const group = attemptsFor(cardId)
    expect(new Set(group.map(attempt => attempt.review_id)).size).toBe(1)
    expect(new Set(group.map(attempt => attempt.local_date))).toEqual(new Set([localDate()]))
  }
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('a 422 answer is dropped while a 403 from the origin check stays queued with a hint', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  const [cardA, cardB] = CARDS.map(card => card.card_id)
  const attempts = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'POST' && path === '/practice/sessions') {
      return { body: sessionBody(CARDS.slice(0, 2)) }
    }
    if (request.method() === 'GET' && path === '/practice/today') {
      return { body: todayBody({ decks: [deck(DOC_A, { total: 2, build: { status: 'complete' } })] }) }
    }
    if (request.method() === 'POST' && path === '/practice/reviews') {
      const body = request.postDataJSON()
      attempts.push(body)
      if (body.card_id === cardA) {
        return { status: 422, body: { detail: '所选选项不在这张题卡上' } }
      }
      return {
        status: 403,
        body: { error: '请求被拒绝', detail: '请求来源不受信任', code: 'origin_not_allowed' },
      }
    }
    return null
  })

  await page.goto('/practice?count=2')
  await page.getByRole('button', { name: '行列式不为零' }).click()
  await expect.poll(() => attempts.length).toBe(1)
  await expect.poll(() => readOutbox(page)).toEqual([])
  await expect(page.getByText('条作答待同步')).toHaveCount(0)

  await page.getByRole('button', { name: '下一题' }).click()
  await page.getByRole('button', { name: '结合律' }).click()
  await expect(page.getByText('1 条作答待同步')).toBeVisible()
  expect(await readOutbox(page)).toEqual([expect.objectContaining({ card_id: cardB })])
  await page.getByRole('button', { name: '查看结果' }).click()
  await expect(page.locator('.practice-done-note')).toContainText('STUDYLOOP_TRUSTED_ORIGINS')

  await page.getByRole('link', { name: '回到今日', exact: true }).click()
  await expect(page.getByText('服务器不接受从这个网址发来的作答，1 条作答已保留在本机')).toBeVisible()
  expect(await readOutbox(page)).toEqual([expect.objectContaining({ card_id: cardB })])
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('a round made only of answers still waiting to sync says so instead of claiming the day is done', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  const seeded = [outboxEntry(CARDS[0].card_id), outboxEntry(CARDS[1].card_id)]
  await seedOutbox(page, seeded)
  let network = 'down'
  const sent = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'POST' && path === '/practice/sessions') {
      return { body: sessionBody(CARDS.slice(0, 2)) }
    }
    if (request.method() === 'POST' && path === '/practice/reviews') {
      if (network === 'down') return { abort: 'internetdisconnected' }
      const body = request.postDataJSON()
      sent.push(body.review_id)
      return reviewAccepted(body)
    }
    return null
  })

  await page.goto('/practice?count=2')
  await expect(page.getByRole('heading', { name: '刚答的题还在等待同步' })).toBeVisible()
  await expect(page.getByText('今天的题都做完了')).toHaveCount(0)

  network = 'up'
  await page.getByRole('button', { name: '重试' }).click()
  await expect(page.locator('.practice-question')).toHaveText(CARDS[0].question)
  expect(sent).toEqual(seeded.map(entry => entry.review_id))
  expect(await readOutbox(page)).toEqual([])
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('a cached day from yesterday is labelled with its date instead of passing for today', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  const yesterday = localDate(-1)
  await page.addInitScript(({ key, value }) => window.localStorage.setItem(key, value), {
    key: TODAY_CACHE_KEY,
    value: JSON.stringify(todayBody({
      date: yesterday,
      due_count: 2,
      answered_today: 7,
      correct_today: 6,
      streak_days: 2,
      decks: [deck(DOC_A, { total: 5, due: 2, build: { status: 'ready', covered_chunks: 4 } })],
    })),
  })
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') return { abort: 'internetdisconnected' }
    return null
  })

  await page.goto('/today')
  await expect(page.getByText(`当前连不上服务器，显示的是${monthDay(yesterday)}的数据`)).toBeVisible()
  await expect(page.getByRole('heading', { name: `${monthDay(yesterday)}的进度` })).toBeVisible()
  await expect(page.getByRole('heading', { name: '今日进度' })).toHaveCount(0)
  await expect(page.getByText(`这是 ${monthDay(yesterday)}的数据，今天的进度还没取到。`)).toBeVisible()
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today reloads when it comes back into view or online after a while, not on every switch', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  await page.clock.install()
  let todayRequests = 0
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      todayRequests += 1
      return {
        body: todayBody({
          answered_today: todayRequests,
          decks: [deck(DOC_A, { total: 5, mastered: 5, build: { status: 'complete' } })],
        }),
      }
    }
    return null
  })

  await page.goto('/today')
  await expect(page.getByRole('region', { name: '今天的题都做完了' })).toBeVisible()
  await page.waitForTimeout(500)
  const settled = todayRequests
  const showPage = () => page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')))

  await showPage()
  await page.waitForTimeout(500)
  expect(todayRequests).toBe(settled)

  await page.clock.fastForward(61_000)
  await showPage()
  await expect.poll(() => todayRequests).toBe(settled + 1)
  await expect(page.locator('.today-progress-value strong')).toHaveText(String(settled + 1))

  await page.clock.fastForward(61_000)
  await page.evaluate(() => window.dispatchEvent(new Event('online')))
  await expect.poll(() => todayRequests).toBe(settled + 2)
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('a 401 keeps the answer queued and the token screen handles a wrong token, no connection and success', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  const token = 'study-token'
  let authRequired = false
  let documentsDown = false
  const reviewAttempts = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    const authorized = !authRequired || request.headers().authorization === `Bearer ${token}`
    if (request.method() === 'GET' && path === '/documents') {
      if (documentsDown) return { abort: 'internetdisconnected' }
      return authorized ? { body: { documents: [] } } : { status: 401, body: { detail: '需要访问令牌' } }
    }
    if (request.method() === 'POST' && path === '/practice/reviews') {
      const body = request.postDataJSON()
      reviewAttempts.push({ ...body, authorization: request.headers().authorization ?? null, outcome: authorized ? 'ok' : '401' })
      return authorized ? reviewAccepted(body) : { status: 401, body: { detail: '需要访问令牌' } }
    }
    if (!authorized) return { status: 401, body: { detail: '需要访问令牌' } }
    if (request.method() === 'POST' && path === '/practice/sessions') {
      return { body: sessionBody([CARDS[0]]) }
    }
    return null
  })

  await page.goto('/practice?count=1')
  await expect(page.locator('.practice-question')).toHaveText(CARDS[0].question)

  // The server starts requiring a token: the answer is kept and the token screen takes over.
  authRequired = true
  await page.getByRole('button', { name: '行列式不为零' }).click()
  await expect(page.getByRole('heading', { name: '输入访问令牌' })).toBeVisible()
  expect(await readOutbox(page)).toEqual([expect.objectContaining({ card_id: CARDS[0].card_id })])

  const input = page.getByLabel('访问令牌', { exact: true })
  await input.fill('wrong-token')
  await page.getByRole('button', { name: '进入' }).click()
  await expect(page.getByText('令牌不正确，请检查后重新输入。')).toBeVisible()

  documentsDown = true
  await input.fill(token)
  await page.getByRole('button', { name: '进入' }).click()
  await expect(page.getByText('连不上服务器，请检查网络后再试。')).toBeVisible()

  documentsDown = false
  await page.getByRole('button', { name: '进入' }).click()
  await expect(page.locator('.practice-question')).toHaveText(CARDS[0].question)
  await expect.poll(() => reviewAttempts.at(-1)?.outcome).toBe('ok')
  await expect.poll(() => readOutbox(page)).toEqual([])
  expect(reviewAttempts[0]).toMatchObject({ authorization: null, outcome: '401' })
  expect(reviewAttempts.at(-1).authorization).toBe(`Bearer ${token}`)
  expect(new Set(reviewAttempts.map(attempt => attempt.review_id)).size).toBe(1)
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('queued answers are resent at start-up, and ones that never sync can be discarded', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const stalled = outboxEntry(CARDS[0].card_id, { attempts: 8, next_attempt_at: Date.now() - 1_000 })
  const fresh = outboxEntry(CARDS[1].card_id)
  await seedOutbox(page, [stalled, fresh])
  const sent = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'POST' && path === '/practice/reviews') {
      const body = request.postDataJSON()
      sent.push(body.review_id)
      return reviewAccepted(body)
    }
    if (request.method() === 'GET' && path === '/practice/today') {
      return { body: todayBody({ decks: [deck(DOC_A, { total: 2, build: { status: 'complete' } })] }) }
    }
    return null
  })

  // Opening any page (here the materials page) resends what is queued, except the stalled one.
  await page.goto('/documents')
  await expect.poll(() => sent).toEqual([fresh.review_id])
  await expect.poll(() => readOutbox(page)).toEqual([expect.objectContaining({ review_id: stalled.review_id })])

  await page.getByRole('navigation', { name: '底部导航' }).getByRole('link', { name: '今日' }).click()
  const notice = page.getByRole('alert').filter({ hasText: '1 条作答暂时无法同步' })
  await expect(notice).toBeVisible()
  await notice.getByRole('button', { name: '放弃' }).click()
  await expect(notice).toHaveCount(0)
  expect(await readOutbox(page)).toEqual([])
  expect(sent).toEqual([fresh.review_id])
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('when the browser refuses storage, answers stay in memory and the token works for this visit', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  await page.addInitScript(() => {
    window.Storage.prototype.setItem = function setItem() {
      throw new DOMException('存储已被禁用', 'SecurityError')
    }
  })
  const token = 'study-token'
  const todayAuth = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    const authorized = request.headers().authorization === `Bearer ${token}`
    if (request.method() === 'GET' && path === '/practice/today') todayAuth.push(authorized)
    if (path === '/knowledge-bases/capabilities') return null
    if (!authorized) return { status: 401, body: { detail: '需要访问令牌' } }
    if (request.method() === 'GET' && path === '/practice/today') {
      return { body: todayBody({ decks: [deck(DOC_A, { total: 2, build: { status: 'complete' } })] }) }
    }
    return null
  })

  await page.goto('/today')
  await page.getByLabel('访问令牌', { exact: true }).fill(token)
  await page.getByRole('button', { name: '进入' }).click()
  await expect(page.getByText('令牌验证通过。浏览器禁止保存数据，刷新后需要重新输入令牌。')).toBeVisible()
  await page.getByRole('button', { name: '继续使用' }).click()
  await expect(page.getByRole('region', { name: '今天的题都做完了' })).toBeVisible()
  await expect(page.getByText('这个浏览器不允许保存数据：作答只保存在本页，关闭前请保持联网。')).toBeVisible()
  expect(todayAuth.at(-1)).toBe(true)
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('desktop: the today page and a practice round work at 1280 wide', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  await page.setViewportSize({ width: 1280, height: 800 })
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return {
        body: todayBody({
          due_count: 1, suggested_document_id: DOC_A,
          decks: [deck(DOC_A, { total: 3, due: 1, build: { status: 'ready', covered_chunks: 5 } })],
        }),
      }
    }
    if (request.method() === 'POST' && path === '/practice/sessions') {
      return { body: sessionBody([CARDS[0]]) }
    }
    if (request.method() === 'POST' && path === '/practice/reviews') {
      return reviewAccepted(request.postDataJSON())
    }
    return null
  })

  await page.goto('/today')
  await expect(page.getByRole('navigation', { name: '学习功能' }).getByRole('link', { name: '今日' }))
    .toHaveAttribute('aria-current', 'page')
  await expect(page.locator('.tab-bar')).toBeHidden()
  await expectNoHorizontalScroll(page)
  await page.getByRole('link', { name: '开始学习' }).click()
  await expect(page.locator('.practice-question')).toHaveText(CARDS[0].question)
  await expectNoHorizontalScroll(page)
  await page.keyboard.press('a')
  await expect(page.getByRole('region', { name: '解析' })).toContainText('答对了')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('heading', { name: '这一组做完了' })).toBeVisible()
  await expect(page.locator('.practice-done-score')).toHaveText('做了 1 题，答对 1 题')
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('the bottom tab bar reaches the main sections and 更多 opens the drawer', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const decks = Array.from({ length: 7 }, (_, index) => deck(`第 ${index + 1} 章 讲义.pdf`, {
    total: 6, mastered: 6, build: { status: 'complete', covered_chunks: 20 },
  }))
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return { body: todayBody({ decks }) }
    }
    return null
  })

  await page.goto('/today')
  const tabBar = page.getByRole('navigation', { name: '底部导航' })
  await expect(tabBar).toBeVisible()
  await expect(page.getByRole('button', { name: '打开导航' })).toHaveCount(0)
  const tabs = [
    tabBar.getByRole('link', { name: '今日' }),
    tabBar.getByRole('link', { name: '材料' }),
    tabBar.getByRole('link', { name: '答题' }),
    tabBar.getByRole('link', { name: '报告' }),
    tabBar.getByRole('button', { name: '更多' }),
  ]
  for (const tab of tabs) {
    const box = await tab.boundingBox()
    expect(box.width).toBeGreaterThanOrEqual(44)
    expect(box.height).toBeGreaterThanOrEqual(44)
  }
  await expect(tabs[0]).toHaveAttribute('aria-current', 'page')
  const barBox = await tabBar.boundingBox()
  expect(Math.round(barBox.y + barBox.height)).toBe(844)

  // The last item on a long page can scroll clear of the fixed tab bar.
  await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
  const lastDeck = await page.locator('.today-deck').last().boundingBox()
  expect(lastDeck.y + lastDeck.height).toBeLessThanOrEqual(barBox.y)
  await expectNoHorizontalScroll(page)

  await tabs[1].click()
  await expect(page).toHaveURL(/\/documents$/)
  await expect(tabs[1]).toHaveAttribute('aria-current', 'page')
  await expectNoHorizontalScroll(page)
  await tabs[2].click()
  await expect(page).toHaveURL(/\/quiz$/)
  await expect(tabs[2]).toHaveAttribute('aria-current', 'page')

  const more = tabs[4]
  await expect(more).toHaveAttribute('aria-expanded', 'false')
  await more.click()
  const drawer = page.getByRole('dialog', { name: '主要导航' })
  await expect(drawer).toHaveAttribute('aria-modal', 'true')
  await expect(drawer.getByRole('button', { name: '关闭导航' })).toBeFocused()
  await expect(page.locator('.tab-bar')).toHaveJSProperty('inert', true)
  await expect(drawer.getByRole('link').first()).toHaveText('今日')
  await page.keyboard.press('Escape')
  await expect(more).toBeFocused()
  await expect(more).toHaveAttribute('aria-expanded', 'false')

  // On a page that lives under 更多, the button says which page it stands for.
  await more.click()
  await drawer.getByRole('link', { name: '学习路径' }).click()
  await expect(page).toHaveURL(/\/learning-path$/)
  await expect(tabBar.getByRole('button', { name: '更多，当前页面：学习路径' })).toBeVisible()
  await expect(tabBar.getByRole('button', { name: '更多，当前页面：学习路径' })).toBeFocused()

  await more.click()
  await drawer.getByRole('link', { name: '今日' }).click()
  await expect(page).toHaveURL(/\/today$/)
  await expect(page.locator('.sidebar')).toHaveAttribute('aria-hidden', 'true')
  await expect(tabs[0]).toHaveAttribute('aria-current', 'page')
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('a successful upload starts preparing practice cards without waiting on them', async ({ page }) => {
  const problems = trackBrowserProblems(page, { allowFailedRequests: true })
  let documents = []
  const buildRequests = []
  const unexpectedRequests = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/documents') {
      return { body: { documents } }
    }
    if (request.method() === 'POST' && path === '/documents/upload') {
      documents = [DOC_B]
      return { body: { document_id: DOC_B, chunks: 3 } }
    }
    if (request.method() === 'POST' && path === '/practice/decks/build') {
      buildRequests.push(request.postDataJSON())
      return { status: 500, body: { detail: '题卡服务暂时不可用' } }
    }
    return null
  })

  await page.goto('/documents')
  const fileInput = page.locator('input[type="file"]')
  await expect(fileInput).toBeEnabled()
  await fileInput.setInputFiles({
    name: DOC_B,
    mimeType: 'text/markdown',
    buffer: Buffer.from('# 概率'),
  })
  await expect(page.getByText(`材料 ${DOC_B} 已上传并建立索引`)).toBeVisible()
  await expect.poll(() => buildRequests).toEqual([{ document_id: DOC_B, local_date: expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/) }])
  await expect(page.getByText('题卡服务暂时不可用')).toHaveCount(0)
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})
