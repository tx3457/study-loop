import { expect, test } from '@playwright/test'

const targetId = 'due_' + '2'.repeat(32)
const doc = '微积分.pdf'

async function mockDay(page) {
  const launches = []
  const saved = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.slice(4)
    const goal = saved.at(-1)?.set_preferences.learning_goal
    if (path === '/practice/today') return route.fulfill({ json: {
      date: '2026-12-25', decks: [{ document_id: doc, build: { status: 'complete' } }],
      learning_plan: {
        preference_revision: 3, current_goal: goal, last_studied: '2026-12-21',
        items: [
          { item_id: 'p1', kind: 'due_review', target: '链式法则', document_id: doc,
            due_target_id: targetId, variant_available: true, evidence_summary: '昨天没有答对' },
          ...(goal ? [{ item_id: 'p2', kind: 'learning_goal', target: goal }] : []),
        ],
      },
    } })
    if (path === '/user/default_user/memory/preferences') {
      saved.push(request.postDataJSON())
      return route.fulfill({ json: { revision: 4 } })
    }
    if (path === '/documents') return route.fulfill({ json: { documents: [doc] } })
    if (path === '/tutor/threads') return route.fulfill({ json: { items: [] } })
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

test('今日安排按截止日和时长调整，只把目标写回偏好', async ({ page }) => {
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
