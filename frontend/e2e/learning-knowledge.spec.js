import { expect, test } from '@playwright/test'

const json = (body, status = 200) => ({
  status,
  contentType: 'application/json',
  body: JSON.stringify(body),
})

test('学习知识模型展示依据并允许纠错、管理范围与关系，但不直接写成绩', async ({ page }) => {
  const mutations = []
  let denied = false
  let disputed = false
  let continued = false
  let scopeVersion = 3
  let prerequisiteVisible = true
  let linkVisible = true
  let boundGlobal = false

  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace('/api', '')

    if (request.method() === 'GET' && path === '/documents') {
      return route.fulfill(json({ documents: [{ document_id: 'algorithms.pdf' }, { document_id: 'notes.pdf' }] }))
    }
    if (request.method() === 'GET' && path === '/user/default_user/sessions') return route.fulfill(json([]))
    if (request.method() === 'GET' && path === '/user/default_user/profile') return route.fulfill(json(null))
    if (request.method() === 'GET' && path === '/user/default_user/reviews/due') return route.fulfill(json({ items: [], total: 0 }))
    if (request.method() === 'GET' && path === '/usage') return route.fulfill(json({ operations: [] }))
    if (request.method() === 'GET' && path.startsWith('/user/default_user/memory')) return route.fulfill(json({}, 404))

    if (request.method() === 'GET' && path === '/learning/knowledge') {
      return route.fulfill(json({
        revision: 7,
        document_id: 'algorithms.pdf',
        goals: [{
          goal_id: 'goal-1', title: '掌握动态规划', document_id: 'algorithms.pdf',
          goal_plan: { status: 'active' },
          bound_scope: {
            goal_id: 'goal-1', title: '掌握动态规划', document_id: 'algorithms.pdf',
            scope_version: scopeVersion,
            concepts: [
              { concept_id: 'overlap', label: '重叠子问题' },
              { concept_id: 'transition', label: '状态转移' },
              { concept_id: 'boundary', label: '边界条件' },
            ],
          },
        }, {
          goal_id: 'goal-global', title: '期末冲刺', document_id: null,
          goal_plan: { status: 'active' },
          bound_scope: boundGlobal ? {
            goal_id: 'goal-global', title: '期末冲刺', document_id: 'algorithms.pdf',
            scope_version: 1, concepts: [{ concept_id: 'dp', label: '动态规划' }],
          } : null,
        }],
        goal_progress: {
          goal_id: 'goal-1', scope_version: scopeVersion,
          verified: 2,
          total: 3,
          items: [
            { concept_id: 'overlap', label: '重叠子问题', status: 'verified', qualifying_dates: ['2026-12-23'], reason: '已有跨日新题证据' },
            { concept_id: 'transition', label: '状态转移', status: 'verified', qualifying_dates: ['2026-12-23'], reason: '已有跨日新题证据' },
            { concept_id: 'boundary', label: '边界条件', status: 'needs_retest', qualifying_dates: [], latest_failure_date: '2026-12-24', reason: '最近一次未通过' },
          ],
        },
        recent_evidence: [{
          evidence_id: 'ev-2', document_id: 'algorithms.pdf', business_date: '2026-12-24',
          question_index: 2, attribution_status: disputed ? 'disputed' : 'verified', hint_status: 'unknown',
          correct: false, concept_id: 'boundary', concept_label: '边界条件', source_kind: 'quiz',
        }],
        inferences: denied ? [] : [{
          inference_id: 'mis-1', label: '混淆终止条件与状态转移', status: 'candidate',
          description: '两次相似错误，仍需核对', evidence_ids: ['ev-1', 'ev-2'],
        }],
        prerequisite_suggestions: continued ? [] : [{
          suggestion_id: 'suggest-1', document_id: 'algorithms.pdf', status: 'pending',
          concept: { concept_id: 'recursion', label: '递归' },
          based_on_evidence_id: 'ev-2', optional: true,
        }],
        prerequisites: prerequisiteVisible ? [{
          prerequisite_id: 'pre-1', status: 'confirmed', document_id: 'algorithms.pdf',
          prerequisite: { concept_id: 'recursion', label: '递归' },
          dependent: { concept_id: 'dp', label: '动态规划' },
        }] : [],
        mappings: linkVisible ? [{
          mapping_id: 'link-1', status: 'confirmed',
          left: { document_id: 'algorithms.pdf', concept_id: 'dp', label: '动态规划' },
          right: { document_id: 'notes.pdf', concept_id: 'dp-notes', label: 'DP 笔记' },
        }] : [],
        teaching_reviews: [{
          review_id: 'review-1', label: '提示引导', method: 'hint', status: 'unknown',
          summary: '暂时没有后续成绩可用于观察', observations: [], causal_claim: false,
        }],
      }))
    }

    if (request.method() !== 'GET') {
      const body = request.postDataJSON?.() || null
      mutations.push({ method: request.method(), path, body })
    }
    if (request.method() === 'POST' && path === '/learning/knowledge/evidence/ev-2/attribution') {
      disputed = request.postDataJSON().disputed
      return route.fulfill(json({ revision: 8 }))
    }
    if (request.method() === 'POST' && path === '/learning/knowledge/inferences/mis-1/deny') {
      denied = true
      return route.fulfill(json({ revision: 8, item: { status: 'denied' } }))
    }
    if (request.method() === 'POST' && path === '/learning/knowledge/prerequisite-suggestions/suggest-1/decision') {
      continued = true
      return route.fulfill(json({ revision: 8, item: { status: 'continued' } }))
    }
    if (request.method() === 'PUT' && path === '/learning/knowledge/goals/goal-1/scope') {
      scopeVersion += 1
      return route.fulfill(json({ revision: 8, item: { goal_id: 'goal-1', scope_version: scopeVersion } }))
    }
    if (request.method() === 'POST' && path === '/learning/knowledge/goals') {
      boundGlobal = true
      return route.fulfill(json({ revision: 8, item: { goal_id: 'goal-global', scope_version: 1 } }))
    }
    if (request.method() === 'DELETE' && path === '/learning/knowledge/prerequisites/pre-1') {
      prerequisiteVisible = false
      return route.fulfill(json({ revision: 8, item: { status: 'withdrawn' } }))
    }
    if (request.method() === 'DELETE' && path === '/learning/knowledge/mappings/link-1') {
      linkVisible = false
      return route.fulfill(json({ revision: 8, item: { status: 'withdrawn' } }))
    }
    return route.fulfill(json({ detail: `Unexpected request: ${request.method()} ${path}` }, 404))
  })

  await page.goto('/dashboard')
  const model = page.getByRole('region', { name: '学习知识模型' })
  await expect(model).toContainText('已验证 2/3')
  await expect(model).toContainText('边界条件')
  await model.getByText('查看依据').click()
  await expect(model).toContainText('algorithms.pdf')
  await expect(model).toContainText('2026-12-24')
  await expect(model).toContainText('第 3 题')
  await expect(model).toContainText('提示情况未知')
  await expect(model).toContainText('教学方式效果未知')
  await model.getByRole('button', { name: '质疑本题归因' }).click()
  await expect(model.getByText('归因有争议', { exact: true })).toBeVisible()
  expect(mutations[0].body).toEqual({ document_id: 'algorithms.pdf', expected_revision: 7, disputed: true })
  await model.getByRole('button', { name: '撤回归因争议' }).click()
  await expect(model.getByText('归因已核验')).toBeVisible()

  await model.getByLabel('知识模型材料范围').selectOption('algorithms.pdf')
  await model.getByLabel('关联已有目标').selectOption('goal-global')
  await model.getByRole('checkbox', { name: '重叠子问题' }).check()
  await model.getByRole('button', { name: '关联到当前材料' }).click()
  expect(mutations.find(call => call.path === '/learning/knowledge/goals').body).toEqual({
    expected_revision: 7,
    goal_id: 'goal-global',
    document_id: 'algorithms.pdf',
    concepts: [{ concept_id: 'overlap', label: '重叠子问题' }],
  })
  await expect(model.getByPlaceholder(/知识点 ID|知识点标识/)).toHaveCount(0)

  await model.getByRole('button', { name: '否认这一推断' }).click()
  await expect(model).not.toContainText('混淆终止条件与状态转移')
  await model.getByRole('button', { name: '继续当前主题' }).click()
  await expect(model).not.toContainText('建议微测：递归')

  await model.getByRole('button', { name: '编辑目标范围' }).click()
  await model.getByRole('button', { name: '保存目标范围' }).click()
  expect(mutations.find(call => call.path.endsWith('/scope')).body).toEqual({
    expected_revision: 7,
    concepts: [
      { concept_id: 'overlap', label: '重叠子问题' },
      { concept_id: 'transition', label: '状态转移' },
      { concept_id: 'boundary', label: '边界条件' },
    ],
  })

  await model.getByRole('button', { name: '撤回先修关系' }).click()
  await expect(model).not.toContainText('递归 → 动态规划')
  await model.getByRole('button', { name: '撤回跨材料映射' }).click()
  await expect(model).not.toContainText('DP 笔记')

  expect(mutations.every(call => !call.path.includes('/sessions') && !call.path.includes('/submit'))).toBe(true)
  expect(mutations.every(call => call.body?.expected_revision === 7 || call.method === 'DELETE')).toBe(true)

  await model.getByRole('button', { name: '跟导师练' }).click()
  await expect(page).toHaveURL(/\/tutor$/)
  expect(await page.evaluate(() => history.state.usr)).toEqual({
    documentId: 'algorithms.pdf',
    goalId: 'goal-1',
    action: 'practice',
    scopeVersion,
    prompt: '请围绕「掌握动态规划」带我练习，并先说明本次会验证哪些知识点。',
    mode: 'guide',
  })
})

test('旧服务没有知识模型接口时 Dashboard 保持可用且隐藏模块', async ({ page }) => {
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    if (request.method() === 'GET' && path === '/documents') return route.fulfill(json({ documents: [] }))
    if (request.method() === 'GET' && path === '/user/default_user/sessions') return route.fulfill(json([]))
    if (request.method() === 'GET' && path === '/user/default_user/profile') return route.fulfill(json(null))
    if (request.method() === 'GET' && path === '/user/default_user/reviews/due') return route.fulfill(json({ items: [], total: 0 }))
    if (request.method() === 'GET' && path === '/usage') return route.fulfill(json({ operations: [] }))
    return route.fulfill(json({ detail: 'not found' }, 404))
  })

  await page.goto('/dashboard')
  await expect(page.getByRole('heading', { name: '学习报告' })).toBeVisible()
  await expect(page.getByText('还没有学习数据')).toBeVisible()
  await expect(page.getByRole('region', { name: '学习知识模型' })).toHaveCount(0)
})
