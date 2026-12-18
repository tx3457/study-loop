import { expect, test } from '@playwright/test'

const API_PREFIX = '/api'

test.beforeEach(async ({ page }) => {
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

test('Quiz distinguishes untouched defaults from manually selected medium/choice and preserves flags across recovery', async ({ page }) => {
  const startCalls = []
  let failNextStart = true
  let sessionSeq = 0

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ documents: ['calc.pdf'] }),
      })
    }
    if (req.method() === 'POST' && path === '/session/start') {
      const payload = req.postDataJSON()
      startCalls.push({
        payload,
        key: req.headers()['idempotency-key'],
      })
      if (failNextStart) {
        failNextStart = false
        return route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'temporary error' }),
        })
      }
      sessionSeq += 1
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          schema_version: 1,
          session_id: `sess_r3_${sessionSeq}`,
          revision: 1,
          expires_at: Date.now() / 1000 + 3600,
          total: 1,
          questions: [
            { index: 0, question: 'Q1?', options: ['A. 1', 'B. 2'], type: payload.type || 'choice' },
          ],
          learning_path_source: null,
        }),
      })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/quiz')
  await page.selectOption('#quiz-document', 'calc.pdf')
  await page.getByRole('button', { name: '开始答题' }).click()

  // First start fails with 503 -> recovery record must preserve explicit=false
  await expect(page.getByRole('button', { name: '重试恢复' })).toBeVisible()
  expect(startCalls).toHaveLength(1)
  expect(startCalls[0].payload.difficulty).toBe('medium')
  expect(startCalls[0].payload.type).toBe('choice')
  expect(startCalls[0].payload.difficulty_explicit).toBe(false)
  expect(startCalls[0].payload.type_explicit).toBe(false)

  const storedBeforeRetry = await page.evaluate(() =>
    JSON.parse(sessionStorage.getItem('study-loop.quiz.recovery.v1'))
  )
  expect(storedBeforeRetry.intent.request.difficulty_explicit).toBe(false)
  expect(storedBeforeRetry.intent.request.type_explicit).toBe(false)

  // Retry recovery -> replays same idempotency key with explicit=false preserved
  await page.getByRole('button', { name: '重试恢复' }).click()
  await expect(page.locator('.question-text')).toContainText('Q1?')
  expect(startCalls).toHaveLength(2)
  expect(startCalls[1].key).toBe(startCalls[0].key)
  expect(startCalls[1].payload).toEqual(startCalls[0].payload)
  expect(startCalls[1].payload.difficulty_explicit).toBe(false)
  expect(startCalls[1].payload.type_explicit).toBe(false)

  // Clear and start again by explicitly clicking 进阶 (medium) and 选择题 (choice),
  // then reload after a transient failure to verify the exact request and key replay.
  await page.evaluate(() => sessionStorage.clear())
  failNextStart = true
  await page.goto('/quiz')
  await page.selectOption('#quiz-document', 'calc.pdf')
  await page.getByRole('button', { name: '进阶' }).click()
  await page.getByRole('button', { name: '选择题' }).click()
  await page.getByRole('button', { name: '开始答题' }).click()

  await expect(page.getByRole('button', { name: '重试恢复' })).toBeVisible()
  expect(startCalls).toHaveLength(3)
  expect(startCalls[2].key).toBeTruthy()
  expect(startCalls[2].key).not.toBe(startCalls[0].key)
  expect(startCalls[2].payload).toEqual({
    document_id: 'calc.pdf',
    description: '全文',
    count: 5,
    difficulty: 'medium',
    type: 'choice',
    user_id: 'default_user',
    difficulty_explicit: true,
    type_explicit: true,
  })

  const storedExplicitBeforeReload = await page.evaluate(() =>
    JSON.parse(sessionStorage.getItem('study-loop.quiz.recovery.v1'))
  )
  expect(storedExplicitBeforeReload.intent.request.difficulty_explicit).toBe(true)
  expect(storedExplicitBeforeReload.intent.request.type_explicit).toBe(true)
  expect(storedExplicitBeforeReload.start_idempotency_key).toBe(startCalls[2].key)

  await page.reload()
  await expect(page.locator('.question-text')).toContainText('Q1?')
  expect(startCalls).toHaveLength(4)
  expect(startCalls[3].key).toBe(startCalls[2].key)
  expect(startCalls[3].payload).toEqual(startCalls[2].payload)
  expect(startCalls[3].payload.difficulty).toBe('medium')
  expect(startCalls[3].payload.type).toBe('choice')
  expect(startCalls[3].payload.difficulty_explicit).toBe(true)
  expect(startCalls[3].payload.type_explicit).toBe(true)
})

test('Dashboard prevents cross-document overwrite on out-of-order responses and load failures', async ({ page }) => {
  const putPrefCalls = []
  let releaseDocA = null
  let failDocB = false

  const makePrefs = (docId, language) => ({
    revision: 1,
    control_revision: 0,
    document_id: docId,
    personalization_paused: false,
    effective: {
      language: {
        value: language || 'zh',
        source: language ? 'explicit' : 'default',
        source_label: language ? '你设置的' : '默认',
        effective_reason: 'test',
      },
    },
    explicit_global: docId ? {} : (language ? { language: { value: language } } : {}),
    explicit_document: docId && language ? { language: { value: language } } : {},
    prompt_safe_hints: {},
  })

  const makeOverview = (docId) => ({
    user_id: 'default_user',
    document_id: docId,
    personalization_paused: false,
    control_revision: 0,
    preference_revision: 1,
    learning_data_retained: true,
    preferences: {},
    weak_points: [],
    paused_documents: [],
    ignored_weak_points: [],
    sources_summary: { session_count: 0, unresolved_error_count: 0, active_weak_count: 0, ignored_weak_count: 0 },
  })

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)
    const docId = url.searchParams.get('document_id')

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          documents: ['doc-a.pdf', 'doc-b.pdf'],
        }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/sessions') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify([]) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/profile') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(null) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/reviews/due') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ items: [], total: 0 }) })
    }
    if (req.method() === 'GET' && path === '/usage') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ operations: [], totals: { calls: 0 } }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      if (docId === 'doc-a.pdf') {
        await new Promise(resolve => { releaseDocA = resolve })
        return route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(makePrefs('doc-a.pdf', 'en')),
        })
      }
      if (docId === 'doc-b.pdf') {
        if (failDocB) {
          return route.fulfill({
            status: 500,
            contentType: 'application/json',
            body: JSON.stringify({ detail: 'doc B load failed' }),
          })
        }
        return route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(makePrefs('doc-b.pdf', 'bilingual')),
        })
      }
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(makePrefs(null, 'zh')),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory') {
      if (docId === 'doc-b.pdf' && failDocB) {
        return route.fulfill({
          status: 500,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'doc B overview failed' }),
        })
      }
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(makeOverview(docId)),
      })
    }
    if (req.method() === 'PUT' && path === '/user/default_user/memory/preferences') {
      putPrefCalls.push(req.postDataJSON())
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ revision: 2 }),
      })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/dashboard')
  const card = page.locator('.memory-control-card')
  await expect(card).toBeVisible()

  // 1. Switch to doc-a.pdf (held pending), then quickly switch to doc-b.pdf (resolves immediately)
  await page.getByLabel('学习偏好作用域').selectOption('doc-a.pdf')
  await page.getByLabel('学习偏好作用域').selectOption('doc-b.pdf')
  await expect(page.getByLabel('回答语言')).toHaveValue('bilingual')

  // Release delayed doc-a.pdf response -> MUST NOT overwrite doc-b.pdf form
  if (releaseDocA) releaseDocA()
  await page.waitForTimeout(150)
  await expect(page.getByLabel('回答语言')).toHaveValue('bilingual')

  // 2. Switch to global, then switch to doc-b.pdf when doc-b.pdf FAILS -> form cleared & save disabled
  await page.getByLabel('学习偏好作用域').selectOption('')
  await expect(page.getByLabel('回答语言')).toHaveValue('zh')

  failDocB = true
  await page.getByLabel('学习偏好作用域').selectOption('doc-b.pdf')
  await expect(card).toContainText('加载失败')
  await expect(page.getByLabel('回答语言')).toHaveValue('')
  await expect(page.getByRole('button', { name: '确认保存偏好' })).toBeDisabled()
  expect(putPrefCalls).toHaveLength(0)
})
