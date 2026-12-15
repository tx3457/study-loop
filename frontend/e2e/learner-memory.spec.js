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
