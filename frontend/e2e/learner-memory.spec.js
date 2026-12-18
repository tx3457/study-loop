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

test('Dashboard displays preference source badges, requires draft confirmation, and applies memory controls', async ({ page }) => {
  let prefRevision = 1
  let controlRevision = 0
  let paused = false
  let ignored = false
  const putPrefCalls = []
  const putControlCalls = []

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)
    const docId = url.searchParams.get('document_id')

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ documents: [{ document_id: 'algorithms.pdf', chunk_count: 10 }] }),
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
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ operations: [], totals: { calls: 0 } }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          revision: prefRevision,
          control_revision: controlRevision,
          document_id: docId,
          personalization_paused: paused,
          effective: {
            example_language: {
              value: prefRevision > 1 ? 'cpp' : 'python',
              source: 'explicit',
              source_label: '你设置的',
              effective_reason: '你在学习偏好中显式设置了该项',
            },
            difficulty: {
              value: 'hard',
              source: 'inferred',
              source_label: '根据练习推断',
              effective_reason: '根据近期练习表现推断',
            },
            question_type: {
              value: 'choice',
              source: 'legacy_unknown',
              source_label: '历史来源未知',
              effective_reason: '历史偏好记录（来源未标注）',
            },
          },
          explicit_global: { example_language: { value: prefRevision > 1 ? 'cpp' : 'python' } },
          explicit_document: {},
          prompt_safe_hints: {},
        }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          user_id: 'default_user',
          document_id: docId,
          personalization_paused: paused,
          control_revision: controlRevision,
          preference_revision: prefRevision,
          learning_data_retained: true,
          preferences: {},
          weak_points: [
            {
              point: '递归基条件',
              document_id: 'algorithms.pdf',
              error_count: 2,
              last_seen: '2026-12-15',
              status: ignored ? 'ignored' : 'active',
              next_due: '2026-12-16',
              recommendation_reason: ignored ? '你已手动忽略该弱点' : '近期练习中出现 2 次薄弱记录',
            },
          ],
          paused_documents: paused ? ['algorithms.pdf'] : [],
          ignored_weak_points: [],
          sources_summary: { session_count: 2, unresolved_error_count: 2, active_weak_count: ignored ? 0 : 1, ignored_weak_count: ignored ? 1 : 0 },
        }),
      })
    }
    if (req.method() === 'POST' && path === '/user/default_user/memory/preferences/draft') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          draft: { example_language: 'cpp', explanation_style: 'hint_first' },
          requires_confirmation: true,
          needs_manual_selection: false,
          reason: null,
          matched_rules: ['example_language=cpp', 'explanation_style=hint_first'],
        }),
      })
    }
    if (req.method() === 'PUT' && path === '/user/default_user/memory/preferences') {
      const payload = req.postDataJSON()
      putPrefCalls.push({ payload, key: req.headers()['idempotency-key'] })
      prefRevision += 1
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ revision: prefRevision }),
      })
    }
    if (req.method() === 'PUT' && path === '/user/default_user/memory/controls') {
      const payload = req.postDataJSON()
      putControlCalls.push({ payload, key: req.headers()['idempotency-key'] })
      controlRevision += 1
      if (payload.pause_document_id) paused = true
      if (payload.resume_document_id) paused = false
      if (payload.ignore_weak_points?.length) ignored = true
      if (payload.restore_weak_points?.length) ignored = false
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ revision: controlRevision, learning_data_retained: true }),
      })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/dashboard')
  const card = page.locator('.memory-control-card')
  await expect(card).toBeVisible()
  await expect(card).toContainText('你设置的')
  await expect(card).toContainText('根据练习推断')
  await expect(card).toContainText('历史来源未知')

  // Generate unsaved draft -> MUST NOT write until confirm clicked
  await page.fill('#pref-draft-input', '以后用 C++ 举例，答题先提示')
  await page.getByRole('button', { name: '生成草稿' }).click()
  await expect(card).toContainText('未保存草稿')
  expect(putPrefCalls).toHaveLength(0)

  // Confirm save writes with Idempotency-Key & expected_revision
  await page.getByRole('button', { name: '确认保存偏好' }).click()
  await expect(card).toContainText('学习偏好已保存并生效')
  expect(putPrefCalls).toHaveLength(1)
  expect(putPrefCalls[0].key).toBeTruthy()
  expect(putPrefCalls[0].payload.set_preferences.example_language).toBe('cpp')

  // Ignore weak point retains history and updates badge
  await page.getByRole('button', { name: '忽略弱点' }).click()
  await expect(card).toContainText('已忽略')
  expect(putControlCalls).toHaveLength(1)

  // Switch to document scope and pause personalization
  await page.getByLabel('学习偏好作用域').selectOption('algorithms.pdf')
  await page.getByRole('button', { name: '暂停本文档个性化' }).click()
  await expect(card).toContainText('恢复本文档个性化')
  expect(putControlCalls).toHaveLength(2)
})

test('Dashboard isolates cross-doc weak points, handles 200-char prefixes, restores global ignores with null, and refreshes due/next plan', async ({ page }) => {
  const prefix200 = '复合函数高阶偏导数与链式法则推导过程中的边界条件分析'.repeat(9).slice(0, 200)
  const longA = `${prefix200}_ALPHA_EXACT`
  const longB = `${prefix200}_BETA_EXACT`
  const pidDocA = `wp_${'1'.repeat(32)}`
  const pidDocB = `wp_${'2'.repeat(32)}`
  const pidLongA = `wp_${'3'.repeat(32)}`
  const pidLongB = `wp_${'4'.repeat(32)}`
  const pidGlobal = `wp_${'5'.repeat(32)}`

  let controlRevision = 0
  let ignoredDocA = false
  let ignoredLongA = false
  let globalIgnored = true
  let dueFetches = 0
  let nextPlanFetches = 0
  const controlCalls = []

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)
    const docId = url.searchParams.get('document_id')

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ documents: ['doc-a.pdf', 'doc-b.pdf'] }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/sessions') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify([]) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/profile') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ topic_mastery: { 'doc-a.pdf': 0.5, 'doc-b.pdf': 0.6 }, weak_points: ['链式法则'], total_sessions: 2 }),
      })
    }
    if (req.method() === 'GET' && path === '/usage') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ operations: [], totals: { calls: 0 } }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/reviews/due') {
      dueFetches += 1
      const items = [
        ...(!ignoredDocA ? [{
          target_id: `due_${'a'.repeat(32)}`,
          point: '链式法则',
          document_id: 'doc-a.pdf',
          due: '2026-12-10',
          overdue_days: 2,
          interval: 1,
          streak: 0,
        }] : []),
        {
          target_id: `due_${'b'.repeat(32)}`,
          point: '链式法则',
          document_id: 'doc-b.pdf',
          due: '2026-12-10',
          overdue_days: 2,
          interval: 1,
          streak: 0,
        },
      ]
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ items, total: items.length }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/next-plan') {
      nextPlanFetches += 1
      const items = [
        ...(!ignoredDocA ? [{
          item_id: 'plan-a',
          kind: 'due_review',
          document_id: 'doc-a.pdf',
          target: '链式法则',
          evidence_summary: 'doc-a 到期',
        }] : []),
        {
          item_id: 'plan-b',
          kind: 'due_review',
          document_id: 'doc-b.pdf',
          target: '链式法则',
          evidence_summary: 'doc-b 到期',
        },
      ]
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ observe_only: true, personalization_paused: false, items }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/strategy-replay') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ observe_only: true, personalization_paused: false, items: [], metrics: {} }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          revision: 0,
          control_revision: controlRevision,
          document_id: docId,
          personalization_paused: false,
          controls_unavailable: false,
          preferences_unavailable: false,
          effective: {},
          explicit_global: {},
          explicit_document: {},
          prompt_safe_hints: {},
        }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory') {
      const allRows = [
        {
          point: '链式法则',
          display_point: '链式法则',
          point_id: pidDocA,
          point_truncated: false,
          document_id: 'doc-a.pdf',
          source_document_id: 'doc-a.pdf',
          error_count: 2,
          last_seen: '2026-12-15',
          status: ignoredDocA ? 'ignored' : 'active',
          ignore_scope: ignoredDocA ? 'document' : null,
          ignore_document_id: ignoredDocA ? 'doc-a.pdf' : null,
          action_ref: { document_id: 'doc-a.pdf', point: '链式法则', point_id: pidDocA },
          next_due: '2026-12-16',
          recommendation_reason: 'doc-a 记录',
        },
        {
          point: '链式法则',
          display_point: '链式法则',
          point_id: pidDocB,
          point_truncated: false,
          document_id: 'doc-b.pdf',
          source_document_id: 'doc-b.pdf',
          error_count: 1,
          last_seen: '2026-12-15',
          status: 'active',
          ignore_scope: null,
          ignore_document_id: null,
          action_ref: { document_id: 'doc-b.pdf', point: '链式法则', point_id: pidDocB },
          next_due: '2026-12-16',
          recommendation_reason: 'doc-b 记录',
        },
        {
          point: prefix200,
          display_point: prefix200,
          point_id: pidLongA,
          point_truncated: true,
          document_id: 'doc-a.pdf',
          source_document_id: 'doc-a.pdf',
          error_count: 1,
          last_seen: '2026-12-15',
          status: ignoredLongA ? 'ignored' : 'active',
          ignore_scope: ignoredLongA ? 'document' : null,
          ignore_document_id: ignoredLongA ? 'doc-a.pdf' : null,
          action_ref: { document_id: 'doc-a.pdf', point: longA, point_id: pidLongA },
          next_due: null,
          recommendation_reason: '长弱点 A',
        },
        {
          point: prefix200,
          display_point: prefix200,
          point_id: pidLongB,
          point_truncated: true,
          document_id: 'doc-a.pdf',
          source_document_id: 'doc-a.pdf',
          error_count: 1,
          last_seen: '2026-12-15',
          status: 'active',
          ignore_scope: null,
          ignore_document_id: null,
          action_ref: { document_id: 'doc-a.pdf', point: longB, point_id: pidLongB },
          next_due: null,
          recommendation_reason: '长弱点 B',
        },
        {
          point: '全局概念',
          display_point: '全局概念',
          point_id: pidGlobal,
          point_truncated: false,
          document_id: 'doc-a.pdf',
          source_document_id: 'doc-a.pdf',
          error_count: 1,
          last_seen: '2026-12-14',
          status: globalIgnored ? 'ignored' : 'active',
          ignore_scope: globalIgnored ? 'global' : null,
          ignore_document_id: null,
          action_ref: globalIgnored
            ? { document_id: null, point: '全局概念', point_id: pidGlobal }
            : { document_id: 'doc-a.pdf', point: '全局概念', point_id: pidGlobal },
          next_due: null,
          recommendation_reason: globalIgnored ? '已全局忽略' : '生效中',
        },
      ]
      const weakPoints = docId ? allRows.filter(r => r.document_id === docId) : allRows
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          user_id: 'default_user',
          document_id: docId,
          personalization_paused: false,
          controls_unavailable: false,
          preferences_unavailable: false,
          control_revision: controlRevision,
          preference_revision: 0,
          learning_data_retained: true,
          preferences: {},
          weak_points: weakPoints,
          paused_documents: [],
          ignored_weak_points: [],
          sources_summary: { session_count: 2, unresolved_error_count: 4, active_weak_count: 4, ignored_weak_count: 1 },
        }),
      })
    }
    if (req.method() === 'PUT' && path === '/user/default_user/memory/controls') {
      const payload = req.postDataJSON()
      controlCalls.push({ payload, key: req.headers()['idempotency-key'] })
      controlRevision += 1
      for (const ref of payload.ignore_weak_points || []) {
        if (ref.document_id === 'doc-a.pdf' && ref.point === '链式法则') ignoredDocA = true
        if (ref.point === longA) ignoredLongA = true
      }
      for (const ref of payload.restore_weak_points || []) {
        if (ref.document_id === null && ref.point === '全局概念') globalIgnored = false
      }
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ revision: controlRevision, control_revision: controlRevision, learning_data_retained: true }),
      })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/dashboard')
  const card = page.locator('.memory-control-card')
  await expect(card).toBeVisible()
  const rows = card.locator('.memory-weak-row')
  await expect(rows).toHaveCount(5)
  await expect(rows.nth(0)).toContainText('文档：doc-a.pdf')
  await expect(rows.nth(1)).toContainText('文档：doc-b.pdf')
  await expect(rows.nth(4)).toContainText('全局忽略')

  // 1. Ignore doc-a's 链式法则 -> exact doc-a ref sent, due reviews & next plan refreshed, doc-b untouched
  const dueBefore = dueFetches
  const planBefore = nextPlanFetches
  await rows.nth(0).getByRole('button', { name: '忽略弱点' }).click()
  await expect(rows.nth(0)).toContainText('已忽略')
  await expect(rows.nth(1)).toContainText('生效中')
  expect(controlCalls[0].payload.ignore_weak_points).toEqual([
    { document_id: 'doc-a.pdf', point: '链式法则', point_id: pidDocA },
  ])
  await expect.poll(() => dueFetches).toBeGreaterThan(dueBefore)
  await expect.poll(() => nextPlanFetches).toBeGreaterThan(planBefore)
  await expect(page.locator('.review-item')).toHaveCount(1)

  // 2. Ignore longA (200-char identical prefix) -> full untruncated point & point_id sent
  await rows.nth(2).getByRole('button', { name: '忽略弱点' }).click()
  await expect(rows.nth(2)).toContainText('已忽略')
  await expect(rows.nth(3)).toContainText('生效中')
  expect(controlCalls[1].payload.ignore_weak_points).toEqual([
    { document_id: 'doc-a.pdf', point: longA, point_id: pidLongA },
  ])

  // 3. Switch to doc-a.pdf and restore globally ignored point -> MUST send document_id: null!
  await page.getByLabel('学习偏好作用域').selectOption('doc-a.pdf')
  const globalRowInDocScope = card.locator('.memory-weak-row').filter({ hasText: '全局概念' })
  await expect(globalRowInDocScope).toContainText('全局忽略')
  await globalRowInDocScope.getByRole('button', { name: '恢复推荐' }).click()
  await expect(globalRowInDocScope).toContainText('生效中')
  expect(controlCalls[2].payload.restore_weak_points).toEqual([
    { document_id: null, point: '全局概念', point_id: pidGlobal },
  ])
})

test('Due review launch failure retry preserves original document_id and target_id', async ({ page }) => {
  const targetId = `due_${'c'.repeat(32)}`
  const launches = []

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ documents: ['doc-a.pdf', 'doc-b.pdf'] }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/sessions') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify([]) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/profile') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ topic_mastery: { 'doc-a.pdf': 0.4 }, weak_points: [], total_sessions: 1 }) })
    }
    if (req.method() === 'GET' && path === '/usage') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ operations: [], totals: { calls: 0 } }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/reviews/due') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          total: 1,
          items: [{ point: '反向传播', document_id: 'doc-a.pdf', target_id: targetId, due: '2026-12-10', overdue_days: 1, streak: 1 }],
        }),
      })
    }
    if (req.method() === 'GET' && ['/user/default_user/memory/next-plan', '/user/default_user/memory/strategy-replay'].includes(path)) {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ observe_only: true, personalization_paused: false, items: [] }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: 0, control_revision: 0, document_id: null, personalization_paused: false, effective: {}, explicit_global: {}, explicit_document: {}, prompt_safe_hints: {} }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ user_id: 'default_user', document_id: null, personalization_paused: false, control_revision: 0, preference_revision: 0, learning_data_retained: true, preferences: {}, weak_points: [], paused_documents: [], ignored_weak_points: [], sources_summary: { session_count: 1, unresolved_error_count: 0, active_weak_count: 0, ignored_weak_count: 0 } }) })
    }
    if (req.method() === 'POST' && path === '/wrong-questions/doc-a.pdf/practice') {
      launches.push({ body: req.postDataJSON(), key: req.headers()['idempotency-key'] })
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          session_id: 'due-retry-sess-1',
          revision: 1,
          expires_at: Date.now() / 1000 + 3600,
          total: 1,
          questions: [{ index: 0, question: '反向传播复测题', type: 'choice', options: ['A', 'B'] }],
        }),
      })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/dashboard')
  // Simulate storage failure on first due-review launch
  await page.evaluate(() => {
    window.__origSetItem = Storage.prototype.setItem
    Storage.prototype.setItem = function () { throw new Error('storage temporarily unavailable') }
  })

  await page.getByRole('button', { name: '开始复测' }).click()
  await expect(page).toHaveURL(/\/dashboard$/)
  const alert = page.locator('.review-card [role="alert"]')
  await expect(alert).toBeVisible()
  await expect(alert).toContainText('无法保存重练进度')

  // Restore storage and retry -> must reuse doc-a.pdf and targetId!
  await page.evaluate(() => {
    Storage.prototype.setItem = window.__origSetItem
  })
  await alert.getByRole('button', { name: '重试' }).click()
  await expect(page).toHaveURL(/\/quiz$/)
  await expect(page.getByText('反向传播复测题')).toBeVisible()
  expect(launches).toHaveLength(1)
  expect(launches[0].body).toEqual({ due_target_id: targetId })
})

test('Dashboard disables controls on memory/control read faults instead of faking empty state and recovers on retry', async ({ page }) => {
  let degraded = true
  const mutations = []

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)
    const docId = url.searchParams.get('document_id')

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ documents: ['doc-a.pdf'] }) })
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
    if (req.method() === 'GET' && ['/user/default_user/memory/next-plan', '/user/default_user/memory/strategy-replay'].includes(path)) {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ observe_only: true, personalization_paused: false, items: [] }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          revision: degraded ? 0 : 1,
          control_revision: 0,
          document_id: docId,
          personalization_paused: degraded,
          controls_unavailable: degraded,
          preferences_unavailable: degraded,
          degraded,
          unavailable_sources: degraded ? ['memory_controls', 'declared_preferences'] : [],
          effective: degraded ? {} : {
            language: { value: 'en', source: 'explicit', source_label: '你设置的', effective_reason: '全局偏好' },
          },
          explicit_global: degraded ? {} : { language: { value: 'en' } },
          explicit_document: {},
          prompt_safe_hints: {},
        }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          user_id: 'default_user',
          document_id: docId,
          personalization_paused: degraded,
          controls_unavailable: degraded,
          preferences_unavailable: degraded,
          degraded,
          source_status: degraded
            ? { controls: 'unavailable', preferences: 'unavailable', weak_points: 'unavailable', errors: 'unavailable', sessions: 'unavailable', review_schedule: 'unavailable' }
            : { controls: 'available', preferences: 'available', weak_points: 'available', errors: 'available', sessions: 'available', review_schedule: 'available' },
          unavailable_sources: degraded ? ['controls', 'preferences', 'weak_points', 'errors', 'sessions', 'review_schedule'] : [],
          control_revision: 0,
          preference_revision: degraded ? 0 : 1,
          learning_data_retained: true,
          preferences: {},
          weak_points: degraded ? [] : [{
            point: '链式法则',
            display_point: '链式法则',
            point_id: `wp_${'9'.repeat(32)}`,
            document_id: 'doc-a.pdf',
            source_document_id: 'doc-a.pdf',
            error_count: 1,
            status: 'active',
            action_ref: { document_id: 'doc-a.pdf', point: '链式法则', point_id: `wp_${'9'.repeat(32)}` },
            recommendation_reason: '生效中',
          }],
          paused_documents: [],
          ignored_weak_points: [],
          sources_summary: degraded
            ? { session_count: null, unresolved_error_count: null, active_weak_count: null, ignored_weak_count: null }
            : { session_count: 1, unresolved_error_count: 1, active_weak_count: 1, ignored_weak_count: 0 },
        }),
      })
    }
    if (req.method() === 'PUT') {
      mutations.push(path)
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: 1 }) })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/dashboard')
  const card = page.locator('.memory-control-card')
  await expect(card).toBeVisible()
  await expect(card).toContainText('暂不可用')
  await expect(card.getByRole('button', { name: '确认保存偏好' })).toBeDisabled()
  await expect(card.getByRole('button', { name: '清除主动偏好' })).toBeDisabled()
  await expect(card.getByLabel('回答语言')).toBeDisabled()
  expect(mutations).toHaveLength(0)

  degraded = false
  await card.getByRole('button', { name: '重试加载' }).first().click()
  await expect(card.getByLabel('回答语言')).toHaveValue('en')
  await expect(card.getByRole('button', { name: '确认保存偏好' })).toBeEnabled()
  await expect(card.getByRole('button', { name: '清除主动偏好' })).toBeEnabled()
  await expect(card).toContainText('链式法则')
})

test('Dashboard sends minimal diff, reuses pending keys on 5xx, rotates key on intent change or 409, and guards stale clear with expected_preference_revision', async ({ page }) => {
  let prefRevision = 1
  let controlRevision = 0
  let paused = false
  let ignored = false
  let failNextPref = true
  let staleClearOnce = true
  let failNextClear503 = true
  let failNextPause503 = true
  let failNextIgnore503 = true

  const prefCalls = []
  const controlCalls = []
  const pid = `wp_${'7'.repeat(32)}`

  await page.route(url => url.pathname.startsWith(`${API_PREFIX}/`), async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(API_PREFIX.length)
    const docId = url.searchParams.get('document_id')

    if (req.method() === 'GET' && path === '/documents') {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ documents: ['doc-a.pdf'] }) })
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
    if (req.method() === 'GET' && ['/user/default_user/memory/next-plan', '/user/default_user/memory/strategy-replay'].includes(path)) {
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ observe_only: true, personalization_paused: false, items: [] }) })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          revision: prefRevision,
          control_revision: controlRevision,
          document_id: docId,
          personalization_paused: paused,
          effective: {},
          explicit_global: docId ? {} : {
            learning_goal: { value: '期末冲刺', expires_at: '2099-12-31T23:59:59+00:00' },
            language: { value: 'zh' },
          },
          explicit_document: {},
          prompt_safe_hints: {},
        }),
      })
    }
    if (req.method() === 'GET' && path === '/user/default_user/memory') {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          user_id: 'default_user',
          document_id: docId,
          personalization_paused: paused,
          control_revision: controlRevision,
          preference_revision: prefRevision,
          learning_data_retained: true,
          preferences: {},
          weak_points: [{
            point: '链式法则',
            display_point: '链式法则',
            point_id: pid,
            document_id: 'doc-a.pdf',
            source_document_id: 'doc-a.pdf',
            error_count: 1,
            status: ignored ? 'ignored' : 'active',
            action_ref: { document_id: 'doc-a.pdf', point: '链式法则', point_id: pid },
            recommendation_reason: '测试',
          }],
          paused_documents: paused ? ['doc-a.pdf'] : [],
          ignored_weak_points: [],
          sources_summary: { session_count: 1, unresolved_error_count: 1, active_weak_count: ignored ? 0 : 1, ignored_weak_count: ignored ? 1 : 0 },
        }),
      })
    }
    if (req.method() === 'PUT' && path === '/user/default_user/memory/preferences') {
      const payload = req.postDataJSON()
      prefCalls.push({ payload, key: req.headers()['idempotency-key'] })
      if (failNextPref) {
        failNextPref = false
        return route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'disk busy' }) })
      }
      prefRevision += 1
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: prefRevision }) })
    }
    if (req.method() === 'PUT' && path === '/user/default_user/memory/controls') {
      const payload = req.postDataJSON()
      controlCalls.push({ payload, key: req.headers()['idempotency-key'] })
      if (payload.clear_explicit_preferences_scope) {
        if (staleClearOnce) {
          staleClearOnce = false
          prefRevision += 1
          return route.fulfill({
            status: 409,
            contentType: 'application/json',
            body: JSON.stringify({ code: 'revision_conflict', reason: 'revision_conflict', detail: '偏好版本已变化', current_revision: prefRevision }),
          })
        }
        if (failNextClear503) {
          failNextClear503 = false
          return route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'snapshot busy' }) })
        }
        controlRevision += 1
        return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: controlRevision, learning_data_retained: true }) })
      }
      if (payload.ignore_weak_points?.length) {
        if (failNextIgnore503) {
          failNextIgnore503 = false
          return route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'ignore retryable' }) })
        }
        ignored = true
        controlRevision += 1
        return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: controlRevision, learning_data_retained: true }) })
      }
      if (payload.pause_document_id) {
        if (failNextPause503) {
          failNextPause503 = false
          return route.abort('failed')
        }
        paused = true
        controlRevision += 1
        return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: controlRevision, learning_data_retained: true }) })
      }
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ revision: controlRevision }) })
    }
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'not found' }) })
  })

  await page.goto('/dashboard')
  const card = page.locator('.memory-control-card')
  await expect(card.getByLabel('短期学习目标')).toHaveValue('期末冲刺')

  // 1. Change ONLY difficulty -> sends diff-only { difficulty: 'hard' } (omits unchanged learning_goal & language!)
  await card.getByLabel('默认难度').selectOption('hard')
  await card.getByRole('button', { name: '确认保存偏好' }).click()
  await expect(card).toContainText('disk busy')
  expect(prefCalls).toHaveLength(1)
  expect(prefCalls[0].payload.set_preferences).toEqual({ difficulty: 'hard' })
  expect(prefCalls[0].payload.unset_keys).toEqual([])

  // Retry same intent after 503 -> MUST reuse exact same Idempotency-Key and payload!
  await card.getByRole('button', { name: '确认保存偏好' }).click()
  await expect(card).toContainText('学习偏好已保存并生效')
  expect(prefCalls).toHaveLength(2)
  expect(prefCalls[1].key).toBe(prefCalls[0].key)
  expect(prefCalls[1].payload).toEqual(prefCalls[0].payload)

  // Now fail another save with 503, then CHANGE intent -> MUST rotate Idempotency-Key!
  failNextPref = true
  await card.getByLabel('默认难度').selectOption('easy')
  await card.getByRole('button', { name: '确认保存偏好' }).click()
  await expect(card).toContainText('disk busy')
  const keyForEasy = prefCalls[2].key
  await card.getByLabel('默认难度').selectOption('medium')
  await card.getByRole('button', { name: '确认保存偏好' }).click()
  await expect(card).toContainText('学习偏好已保存并生效')
  expect(prefCalls[3].key).not.toBe(keyForEasy)
  expect(prefCalls[3].payload.set_preferences).toEqual({ difficulty: 'medium' })

  // 2. Stale clear -> sends expected_preference_revision, gets 409, refreshes revision, clears old key;
  //    then next clear hits 503 and retries with the SAME key!
  const clearBefore = controlCalls.length
  await card.getByRole('button', { name: '清除主动偏好' }).click()
  await expect(card).toContainText('偏好版本已变化')
  const staleCall = controlCalls[clearBefore]
  expect(staleCall.payload.expected_preference_revision).toBe(3)
  expect(staleCall.payload.expected_revision).toBe(0)
  expect(staleCall.key).toBeTruthy()

  // Wait for reload to apply prefRevision=4, then clear -> 503 -> retry reuses same key!
  await card.getByRole('button', { name: '清除主动偏好' }).click()
  await expect(card).toContainText('snapshot busy')
  const clear503Call = controlCalls[clearBefore + 1]
  expect(clear503Call.key).not.toBe(staleCall.key)
  expect(clear503Call.payload.expected_preference_revision).toBe(4)

  await card.getByRole('button', { name: '清除主动偏好' }).click()
  await expect(card).toContainText('已清除当前作用域的主动偏好')
  const clearRetryCall = controlCalls[clearBefore + 2]
  expect(clearRetryCall.key).toBe(clear503Call.key)
  expect(clearRetryCall.payload).toEqual(clear503Call.payload)

  // 3. Ignore weak point -> 503 -> retry reuses exact same Idempotency-Key!
  const ignoreIdx = controlCalls.length
  await card.getByRole('button', { name: '忽略弱点' }).click()
  await expect(card).toContainText('ignore retryable')
  await card.getByRole('button', { name: '忽略弱点' }).click()
  await expect(card).toContainText('已忽略')
  expect(controlCalls[ignoreIdx + 1].key).toBe(controlCalls[ignoreIdx].key)
  expect(controlCalls[ignoreIdx + 1].payload).toEqual(controlCalls[ignoreIdx].payload)

  // 4. Pause document -> network error -> retry reuses exact same Idempotency-Key!
  await card.getByLabel('学习偏好作用域').selectOption('doc-a.pdf')
  const pauseIdx = controlCalls.length
  await card.getByRole('button', { name: '暂停本文档个性化' }).click()
  await expect(card.locator('.memory-alert-error')).toBeVisible()
  await card.getByRole('button', { name: '暂停本文档个性化' }).click()
  await expect(card).toContainText('恢复本文档个性化')
  expect(controlCalls[pauseIdx + 1].key).toBe(controlCalls[pauseIdx].key)
  expect(controlCalls[pauseIdx + 1].payload).toEqual(controlCalls[pauseIdx].payload)
})
