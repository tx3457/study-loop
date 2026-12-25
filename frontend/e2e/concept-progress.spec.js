import { expect, test } from '@playwright/test'

test('知识点档案区分证据、刷新控制状态并预填导师诊断', async ({ page }) => {
  let ignored = false
  let controlRevision = 0
  const controlCalls = []

  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace('/api', '')

    if (request.method() === 'GET' && path === '/documents') {
      return route.fulfill({ json: { documents: [{ document_id: '高等数学.pdf' }] } })
    }
    if (request.method() === 'GET' && path === '/user/default_user/sessions') {
      return route.fulfill({ json: [] })
    }
    if (request.method() === 'GET' && path === '/user/default_user/profile') {
      return route.fulfill({ json: null })
    }
    if (request.method() === 'GET' && path === '/usage') {
      return route.fulfill({ json: { operations: [], totals: { calls: 0 } } })
    }
    if (request.method() === 'GET' && path === '/user/default_user/reviews/due') {
      return route.fulfill({
        json: {
          items: [{
            target_id: 'concept-chain-rule',
            point: '链式法则',
            document_id: '高等数学.pdf',
            overdue_days: 0,
            streak: 1,
            original_available: false,
            variant_available: true,
          }],
          total: 1,
          concept_progress: {
            total: 1,
            control_revision: controlRevision,
            items: [{
              target_id: 'concept-chain-rule',
              point: '链式法则',
              document_id: '高等数学.pdf',
              status: ignored ? 'ignored' : 'active',
              due: '2026-12-26',
              consecutive_correct: 1,
              evidence_session_count: 2,
              evidence_day_count: 2,
              cross_day_pass_count: 1,
              variant_pass_count: 1,
              cross_day_variant_pass_count: 1,
              evidence_status: 'cross_day_variant_verified',
              learning_status: 'cross_day_variant_passed',
              latest_observation_passed: true,
              action_ref: { document_id: '高等数学.pdf', point: '链式法则' },
              recent_evidence: [
                { session_id: 's2', review_date: '2026-12-25', timing: 'cross_day', evidence_kind: 'variant', passed: true },
                { session_id: 's1', review_date: '2026-12-24', timing: 'same_day', evidence_kind: 'original', passed: false },
              ],
            }],
          },
        },
      })
    }
    if (request.method() === 'GET' && path === '/user/default_user/memory/preferences') {
      return route.fulfill({ json: {
        revision: 0, control_revision: controlRevision, document_id: url.searchParams.get('document_id'),
        effective: {}, explicit_global: {}, explicit_document: {}, prompt_safe_hints: {},
      } })
    }
    if (request.method() === 'GET' && path === '/user/default_user/memory') {
      return route.fulfill({ json: {
        user_id: 'default_user', document_id: url.searchParams.get('document_id'),
        control_revision: controlRevision, preference_revision: 0, learning_data_retained: true,
        preferences: {}, weak_points: [], paused_documents: [], ignored_weak_points: [],
        sources_summary: { session_count: 2, unresolved_error_count: 1, active_weak_count: 1, ignored_weak_count: 0 },
      } })
    }
    if (request.method() === 'PUT' && path === '/user/default_user/memory/controls') {
      controlCalls.push({ body: request.postDataJSON(), key: request.headers()['idempotency-key'] })
      ignored = Boolean(request.postDataJSON().ignore_weak_points?.length)
      controlRevision += 1
      return route.fulfill({ json: { revision: controlRevision, learning_data_retained: true } })
    }
    if (request.method() === 'GET' && path === '/tutor/threads') {
      return route.fulfill({ json: { items: [] } })
    }
    if (request.method() === 'GET' && path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    return route.fulfill({ status: 404, json: { detail: `unexpected ${request.method()} ${path}` } })
  })

  await page.goto('/dashboard')
  await expect(page.getByText('原题不可用，可改做变式题')).toBeVisible()
  await expect(page.getByRole('button', { name: '开始复测' })).toHaveCount(0)
  await expect(page.getByRole('button', { name: '变式复测' })).toBeVisible()
  await expect(page.getByRole('button', { name: '找导师诊断' })).toBeVisible()
  const panel = page.getByRole('region', { name: '知识点学习档案' })
  await expect(panel).toContainText('跨日变式通过')
  await expect(panel).toContainText('已有 1 次跨日变式通过')
  await panel.getByText('最近证据（2 次会话）').click()
  await expect(panel).toContainText('跨日')
  await expect(panel).toContainText('变式新题')
  await expect(panel).toContainText('同日')
  await expect(panel).toContainText('原题/同型题')

  await panel.getByRole('button', { name: '忽略知识点' }).click()
  await expect(panel.getByText('已忽略')).toBeVisible()
  expect(controlCalls).toHaveLength(1)
  expect(controlCalls[0].key).toBeTruthy()
  expect(controlCalls[0].body).toMatchObject({
    expected_revision: 0,
    ignore_weak_points: [{ document_id: '高等数学.pdf', point: '链式法则' }],
  })

  await panel.getByRole('button', { name: '找 AI 导师诊断' }).click()
  await expect(page).toHaveURL(/\/tutor$/)
  await expect(page.getByLabel('教学方式')).toHaveValue('diagnose')
  await expect(page.getByLabel('学习材料')).toHaveValue('高等数学.pdf')
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue(/链式法则/)
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue(/当前保守状态：跨日变式通过/)
})
