import { expect, test } from '@playwright/test'

const targetId = 'due_' + '2'.repeat(32)
const doc = '微积分.pdf'

async function mockDay(page, { originalAvailable = true } = {}) {
  const launches = []
  const saved = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.slice(4)
    const goal = saved.at(-1)?.set_preferences.learning_goal
    const goalPlan = saved.at(-1)?.goal_plan
    const active = goal && goalPlan?.status !== 'completed'
    if (path === '/practice/today') return route.fulfill({ json: {
      date: '2026-12-25', decks: [{ document_id: doc, build: { status: 'complete' } }],
      learning_plan: {
        preference_revision: 3 + saved.length, current_goal: goal, goal_plan: goalPlan, last_studied: '2026-12-21',
        items: [
          { item_id: 'p1', kind: 'due_review', target: '链式法则', document_id: doc,
            due_target_id: targetId, variant_available: originalAvailable, original_available: originalAvailable, evidence_summary: '昨天没有答对' },
          ...(active ? [{ item_id: 'p2', kind: 'learning_goal', target: goal }] : []),
        ],
      },
    } })
    if (path === '/user/default_user/memory/preferences') {
      saved.push(request.postDataJSON())
      return route.fulfill({ json: { revision: 4 } })
    }
    if (path === '/documents') return route.fulfill({ json: { documents: [doc] } })
    if (path === '/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (request.method() === 'GET' && path === '/tutor/tasks' && url.searchParams.get('active') === 'true') {
      return route.fulfill({ json: { items: [] } })
    }
    if (path.endsWith('/practice') && request.method() === 'POST') {
      launches.push(request.postDataJSON())
      return route.fulfill({ json: {
        session_id: 'scheduled-variant-1', revision: 1, expires_at: Date.now() / 1000 + 3600,
        total: 1, questions: [{ index: 0, question: '换一个复合函数如何求导？', type: 'short_answer', options: null }],
      } })
    }
    return route.fulfill({ json: { enabled: false, available: false } })
  })
  await page.goto('/today')
  return { launches, saved }
}

test('今日安排按截止日和时长调整，整份计划写回偏好', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  const { saved, launches } = await mockDay(page)
  const panel = page.getByRole('region', { name: '导师安排' })
  await expect(panel).toContainText('隔了几天')
  await panel.getByText('设置目标').click()
  await panel.getByLabel('学习目标').fill('用链式法则解释反向传播')
  await panel.getByLabel('目标日期').fill('2026-12-26')
  await panel.getByLabel('验收标准').fill('独立推导两层网络')
  await panel.getByRole('button', { name: '保存计划' }).click()
  await expect(panel).toContainText('用链式法则解释反向传播')
  expect(saved[0]).toMatchObject({ expected_revision: 3, set_preferences: { learning_goal: '用链式法则解释反向传播' } })
  expect(saved[0].goal_plan).toEqual({
    deadline: '2026-12-26', criteria: '独立推导两层网络', daily_minutes: 20, status: 'active',
  })
  await page.reload()
  await panel.getByRole('button', { name: '只有 5 分钟' }).click()
  await expect(panel.locator('li')).toHaveCount(1)
  await expect(panel).toContainText('预计 5 分钟')
  await panel.getByRole('link', { name: '跟导师学' }).click()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue(/独立推导两层网络/)
  expect(launches).toEqual([])
})

test('到期变式从今日进入持久测验，保留目标和题型标识', async ({ page }) => {
  const { launches } = await mockDay(page)
  await page.getByRole('button', { name: '变式复测' }).click()
  await expect(page.getByText('换一个复合函数如何求导？')).toBeVisible()
  expect(launches).toEqual([{ due_target_id: targetId, variant: true }])
  const record = await page.evaluate(() => JSON.parse(sessionStorage.getItem('study-loop.quiz.recovery.v1')))
  expect(record.intent.request.variant).toBe(true)
})

test('完成、重开与改名不会混用旧目标的验收标准', async ({ page }) => {
  const { saved } = await mockDay(page)
  const panel = page.getByRole('region', { name: '导师安排' })
  await panel.getByText('设置目标').click()
  await panel.getByLabel('学习目标').fill('独立推导分类损失')
  await panel.getByLabel('目标日期').fill('2026-12-26')
  await panel.getByLabel('验收标准').fill('解释梯度')
  await panel.getByText('保存计划').click()
  await panel.getByRole('button', { name: '标记完成' }).click()
  await expect(panel.getByText('跟导师学')).toHaveCount(0)
  await expect(panel).toContainText('自评已完成')
  expect(saved[1]).toMatchObject({ expected_revision: 4, goal_plan: { status: 'completed' } })
  await panel.getByRole('button', { name: '重新开启' }).click()
  await expect(panel.getByText('跟导师学')).toBeVisible()
  await panel.getByText('调整计划').click()
  await panel.getByLabel('学习目标').fill('口语练习')
  await expect(panel.getByLabel('目标日期')).toHaveValue('')
  await expect(panel.getByLabel('验收标准')).toHaveValue('')
  await panel.getByText('保存计划').click()
  await expect.poll(() => saved.length).toBe(4)
  expect(saved[3].goal_plan).toMatchObject({ status: 'active', deadline: null, criteria: '' })
  await panel.getByText('调整计划').click()
  await panel.getByLabel('学习目标').clear()
  await panel.getByText('保存计划').click()
  await expect(panel.getByText('设置目标')).toBeVisible()
  expect(saved[4].unset_keys).toEqual(['learning_goal'])
  expect(saved[4].goal_plan).toBeUndefined()
})

test('没有有效原题时转向导师诊断或专项练习', async ({ page }) => {
  const { launches } = await mockDay(page, { originalAvailable: false })
  const panel = page.getByRole('region', { name: '导师安排' })
  await expect(panel.getByRole('button', { name: '复习原题' })).toHaveCount(0)
  await expect(panel.getByText('专项练习')).toBeVisible()
  await panel.getByText('诊断错因').click()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue(/链式法则/)
  expect(launches).toEqual([])
})

test('旧浏览器日期和标准不会跟随新目标，其他标签修改后不可用旧草稿覆盖', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('study-loop.daily-plan.v1', JSON.stringify({
    minutes: 30, criteria: '不相关的原标准', deadline: '2099-01-01',
  })))
  const { saved } = await mockDay(page)
  const panel = page.getByRole('region', { name: '导师安排' })
  await panel.getByText('设置目标').click()
  await expect(panel.getByLabel('目标日期')).toHaveValue('')
  await expect(panel.getByLabel('验收标准')).toHaveValue('')
  await panel.getByLabel('学习目标').fill('当前草稿')
  await page.route('/api/user/default_user/memory/preferences', route => {
    saved.push({ set_preferences: { learning_goal: '另一台设备的目标' } })
    return route.fulfill({ status: 409, json: { detail: '偏好已变化' } })
  })
  await panel.getByText('保存计划').click()
  await expect(panel).toContainText('已保留草稿')
  await expect(panel.getByLabel('学习目标')).toHaveValue('当前草稿')
  await expect(panel.getByText('保存计划')).toBeDisabled()
  await panel.getByRole('button', { name: '取消', exact: true }).click()
  await expect(panel).toContainText('另一台设备的目标')
})
