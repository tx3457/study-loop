import { expect, test } from '@playwright/test'

const API_PREFIX = '/api'
const QUIZ_RECOVERY_KEY = 'study-loop.quiz.recovery.v1'
const ADAPTIVE_RECOVERY_KEY = 'study-loop.adaptive.recovery.v1'
const FUTURE_EXPIRES_AT = 4_102_444_800
const PAST_EXPIRES_AT = 1_000_000_000
const DOC_A = '线性代数 第一章.pdf'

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

function localDate() {
  const now = new Date()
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
      total_chunks: 12,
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

function trackBrowserProblems(page) {
  const problems = []
  page.on('console', message => {
    if (message.type() === 'error' || message.type() === 'warning') {
      problems.push(`${message.type()}: ${message.text()}`)
    }
  })
  page.on('pageerror', error => problems.push(`pageerror: ${error.message}`))
  return problems
}

async function mockApi(page, handler) {
  const requests = []
  const unexpectedRequests = []
  await page.route(
    url => url.pathname.startsWith(`${API_PREFIX}/`),
    async route => {
      const request = route.request()
      const url = new URL(request.url())
      const path = url.pathname.slice(API_PREFIX.length)
      let response = await handler({ path, request, url })
      if (!response && request.method() === 'GET' && path === '/knowledge-bases/capabilities') {
        response = { body: { enabled: false, available: false, web_search_available: false } }
      } else if (
        !response
        && request.method() === 'GET'
        && path === '/tutor/tasks'
        && url.searchParams.get('active') === 'true'
      ) {
        response = { body: { items: [] } }
      } else {
        requests.push(`${request.method()} ${path}`)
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
      await route.fulfill({
        status: response.status || 200,
        contentType: 'application/json',
        body: JSON.stringify(response.body),
      })
    },
  )
  return { requests, unexpectedRequests }
}

async function expectNoHorizontalScroll(page) {
  const viewport = await page.evaluate(() => ({
    width: window.innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }))
  expect(viewport.scrollWidth).toBe(viewport.width)
}

function activeQuizRecovery({
  count = 4,
  acknowledgedAnswerCount = 1,
  pendingAnswer = null,
  expiresAt = FUTURE_EXPIRES_AT,
} = {}) {
  return {
    schema_version: 1,
    intent: {
      kind: 'standard',
      request: {
        document_id: DOC_A,
        description: '矩阵可逆性',
        count,
        difficulty: 'medium',
        type: 'choice',
        user_id: 'default_user',
      },
    },
    launch_id: null,
    launch_preset: null,
    start_idempotency_key: '11111111-1111-4111-8111-111111111111',
    session: {
      session_id: 'quiz_active_001',
      revision: 2,
      expires_at: expiresAt,
    },
    acknowledged_answer_count: acknowledgedAnswerCount,
    pending_answer: pendingAnswer,
  }
}

function adaptiveRecovery({
  done = false,
  expiresAt = FUTURE_EXPIRES_AT,
} = {}) {
  const snapshot = done
    ? {
      schema_version: 1,
      adaptive_session_id: 'adapt_done_001',
      turn: 1,
      done: true,
      turn_type: 'quiz',
      questions: [],
      lesson: null,
      decision: {
        action: 'finish',
        topic: '特征值与特征向量',
        difficulty_score: 0.6,
        reason: '已达到掌握目标',
        target_weak_points: [],
      },
      last_report_score: 1,
      last_report_gaps: [],
      last_report_feedback: [],
      mastery: 0.9,
      trajectory: [{
        turn: 1,
        action: 'finish',
        topic: '特征值与特征向量',
        difficulty_score: 0.6,
        reason: '已达到掌握目标',
        score: 1,
        mastery_after: 0.9,
        knowledge_gaps: [],
      }],
      summary: '已完成本轮自适应学习。',
      terminate_reason: 'agent_finish',
      learning_path: null,
      learning_path_id: null,
      revision: 2,
      expires_at: expiresAt,
      busy: false,
    }
    : {
      schema_version: 1,
      adaptive_session_id: 'adapt_active_001',
      turn: 2,
      done: false,
      turn_type: 'quiz',
      questions: [{
        index: 0,
        question: '特征值满足哪条方程？',
        options: ['det(A - λI) = 0', 'det(A + λI) = 0'],
        type: 'choice',
      }],
      lesson: null,
      decision: {
        action: 'continue',
        topic: '特征值与特征向量',
        difficulty_score: 0.5,
        reason: '继续巩固薄弱点',
        target_weak_points: [],
      },
      last_report_score: 0.5,
      last_report_gaps: [],
      last_report_feedback: [{
        index: 0,
        question: '上一题',
        your_answer: '错误选项',
        correct_answer: 'SECRET_ADAPTIVE_ANSWER',
        is_correct: false,
        ai_feedback: null,
        knowledge_gap: null,
      }],
      mastery: 0.5,
      trajectory: [
        {
          turn: 1,
          action: 'continue',
          topic: '特征值与特征向量',
          difficulty_score: 0.5,
          reason: '',
          score: 0.5,
          mastery_after: 0.5,
          knowledge_gaps: [],
        },
        {
          turn: 2,
          action: 'continue',
          topic: '特征值与特征向量',
          difficulty_score: 0.5,
          reason: '继续巩固薄弱点',
          score: null,
          mastery_after: 0.5,
          knowledge_gaps: [],
        },
      ],
      summary: '',
      terminate_reason: '',
      learning_path: null,
      learning_path_id: null,
      revision: 2,
      expires_at: expiresAt,
      busy: false,
    }

  return {
    schema_version: 1,
    intent: {
      user_id: 'default_user',
      document_id: DOC_A,
      goal: '掌握特征值',
    },
    start_idempotency_key: 'adaptive-start-key-1234',
    session: { adaptive_session_id: snapshot.adaptive_session_id },
    snapshot,
    pending_submit: null,
  }
}

test('empty today page keeps primary add-material CTA and shows concise onboarding steps without extra requests', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const { requests, unexpectedRequests } = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return { body: todayBody() }
    }
    return null
  })

  await page.goto('/today')

  const emptyCard = page.getByRole('region', { name: '还没有学习材料' })
  await expect(emptyCard).toBeVisible()
  await expect(emptyCard.getByRole('link', { name: '去添加材料' })).toHaveAttribute('href', '/documents')
  await expect(emptyCard).toContainText('示例')
  await expect(emptyCard.getByRole('link', { name: '学习路径' })).toHaveAttribute('href', '/learning-path')
  await expect(emptyCard.getByRole('link', { name: '专项测验' })).toHaveAttribute('href', '/quiz')
  await expect(emptyCard.getByRole('link', { name: '学习报告与记忆管理' })).toHaveAttribute('href', '/dashboard')
  await expectNoHorizontalScroll(page)

  expect(requests).toEqual(['GET /practice/today'])
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today prioritizes a valid resumable quiz session, explains due priority, and links to memory management without leaking answers', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const seededQuiz = JSON.stringify(activeQuizRecovery({
    count: 4,
    acknowledgedAnswerCount: 1,
    pendingAnswer: {
      idempotency_key: '22222222-2222-4222-8222-222222222222',
      question_index: 1,
      answer: 'SECRET_QUIZ_ANSWER',
    },
  }))
  await page.addInitScript(({ key, value }) => {
    window.sessionStorage.setItem(key, value)
  }, { key: QUIZ_RECOVERY_KEY, value: seededQuiz })

  const { requests, unexpectedRequests } = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return {
        body: todayBody({
          due_count: 3,
          new_count: 5,
          answered_today: 2,
          correct_today: 2,
          streak_days: 2,
          suggested_document_id: DOC_A,
          decks: [deck(DOC_A, { total: 8, new: 5, due: 3, build: { status: 'ready', covered_chunks: 6 } })],
        }),
      }
    }
    if (request.method() === 'POST' && path === '/practice/sessions') {
      return {
        body: {
          session_id: 'ps_prefetch_1',
          date: localDate(),
          cards: [],
          remaining_due: 3,
          remaining_new: 5,
          deck: null,
        },
      }
    }
    return null
  })

  await page.goto('/today')

  const handoff = page.getByRole('region', { name: '继续未完成的测验' })
  await expect(handoff).toBeVisible()
  await expect(handoff).toContainText(DOC_A)
  await expect(handoff).toContainText('已答 1 / 4 题')
  await expect(handoff.getByRole('link', { name: '继续测验' })).toHaveAttribute('href', '/quiz')
  await expect(page.locator('body')).not.toContainText('SECRET_QUIZ_ANSWER')

  const action = page.getByRole('region', { name: '开始今天的学习' })
  await expect(action).toContainText('优先安排 3 张到期复习')
  await expect(action.getByRole('link', { name: '开始学习' })).toBeVisible()
  await expect(page.getByRole('link', { name: '查看学习报告与记忆管理' })).toHaveAttribute('href', '/dashboard')
  await expectNoHorizontalScroll(page)

  const storedAfter = await page.evaluate(key => window.sessionStorage.getItem(key), QUIZ_RECOVERY_KEY)
  expect(storedAfter).toBe(seededQuiz)
  expect(requests.filter(item => item !== 'GET /practice/today' && item !== 'POST /practice/sessions')).toEqual([])
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today shows a valid resumable adaptive session and explains pending card generation without extra requests', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const seededAdaptive = JSON.stringify(adaptiveRecovery({ done: false }))
  await page.addInitScript(({ key, value }) => {
    window.sessionStorage.setItem(key, value)
  }, { key: ADAPTIVE_RECOVERY_KEY, value: seededAdaptive })

  const { requests, unexpectedRequests } = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return {
        body: todayBody({
          suggested_document_id: DOC_A,
          decks: [deck(DOC_A)],
        }),
      }
    }
    return null
  })

  await page.goto('/today')

  const handoff = page.getByRole('region', { name: '继续未完成的自适应学习' })
  await expect(handoff).toBeVisible()
  await expect(handoff).toContainText(DOC_A)
  await expect(handoff).toContainText('特征值与特征向量')
  await expect(handoff).toContainText('第 2 轮')
  await expect(handoff.getByRole('link', { name: '继续自适应学习' })).toHaveAttribute('href', '/adaptive')
  await expect(page.locator('body')).not.toContainText('SECRET_ADAPTIVE_ANSWER')

  const prepare = page.getByRole('region', { name: '先为材料生成题卡' })
  await expect(prepare).toContainText('根据答题情况安排复习')

  const storedAfter = await page.evaluate(key => window.sessionStorage.getItem(key), ADAPTIVE_RECOVERY_KEY)
  expect(storedAfter).toBe(seededAdaptive)
  expect(requests).toEqual(['GET /practice/today'])
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})

test('today hides corrupted, expired, and completed recovery records without overwriting storage', async ({ page }) => {
  const problems = trackBrowserProblems(page)
  const corruptedQuiz = '{not valid json'
  const expiredAdaptive = JSON.stringify(adaptiveRecovery({ done: false, expiresAt: PAST_EXPIRES_AT }))
  await page.addInitScript(({ quizKey, quizVal, adaptiveKey, adaptiveVal }) => {
    if (window.sessionStorage.getItem('e2e-handoff-seeded')) return
    window.sessionStorage.setItem('e2e-handoff-seeded', '1')
    window.sessionStorage.setItem(quizKey, quizVal)
    window.sessionStorage.setItem(adaptiveKey, adaptiveVal)
  }, {
    quizKey: QUIZ_RECOVERY_KEY,
    quizVal: corruptedQuiz,
    adaptiveKey: ADAPTIVE_RECOVERY_KEY,
    adaptiveVal: expiredAdaptive,
  })

  const { requests, unexpectedRequests } = await mockApi(page, ({ path, request }) => {
    if (request.method() === 'GET' && path === '/practice/today') {
      return {
        body: todayBody({
          answered_today: 5,
          correct_today: 5,
          decks: [deck(DOC_A, { total: 5, mastered: 5, build: { status: 'complete', covered_chunks: 12 } })],
        }),
      }
    }
    return null
  })

  await page.goto('/today')
  await expect(page.getByRole('region', { name: '今天的题都做完了' })).toBeVisible()
  await expect(page.locator('.today-handoff')).toHaveCount(0)

  const storageAfterInvalid = await page.evaluate(({ quizKey, adaptiveKey }) => ({
    quiz: window.sessionStorage.getItem(quizKey),
    adaptive: window.sessionStorage.getItem(adaptiveKey),
  }), { quizKey: QUIZ_RECOVERY_KEY, adaptiveKey: ADAPTIVE_RECOVERY_KEY })
  expect(storageAfterInvalid).toEqual({ quiz: corruptedQuiz, adaptive: expiredAdaptive })

  const completedQuiz = JSON.stringify(activeQuizRecovery({ count: 2, acknowledgedAnswerCount: 2, pendingAnswer: null }))
  const completedAdaptive = JSON.stringify(adaptiveRecovery({ done: true }))
  await page.evaluate(({ quizKey, quizVal, adaptiveKey, adaptiveVal }) => {
    window.sessionStorage.setItem(quizKey, quizVal)
    window.sessionStorage.setItem(adaptiveKey, adaptiveVal)
  }, {
    quizKey: QUIZ_RECOVERY_KEY,
    quizVal: completedQuiz,
    adaptiveKey: ADAPTIVE_RECOVERY_KEY,
    adaptiveVal: completedAdaptive,
  })

  await page.reload()
  await expect(page.getByRole('region', { name: '今天的题都做完了' })).toBeVisible()
  await expect(page.locator('.today-handoff')).toHaveCount(0)
  expect(requests.every(item => item === 'GET /practice/today')).toBe(true)
  expect(unexpectedRequests).toEqual([])
  expect(problems).toEqual([])
})
