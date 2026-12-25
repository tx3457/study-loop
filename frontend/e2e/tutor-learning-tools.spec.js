import { test, expect } from '@playwright/test'

test('查阅学习记录需要授权和确认，不显示原始工具数据，也不会自动出题', async ({ page }) => {
  const posts = []
  const tools = [
    { name: 'get_learning_evidence', prompt: '查看我的学习进度' },
    { name: 'get_review_focus', prompt: '复盘我的错题和到期复习' },
    { name: 'compare_attempts', prompt: '对比我最近两次作答' },
  ]
  await page.route('/api/**', async route => {
    const req = route.request()
    const url = new URL(req.url())
    const path = url.pathname.slice(4)
    const reply = json => route.fulfill({ json })
    if (req.method() === 'POST') posts.push({ path, body: req.postDataJSON() })
    if (path === '/knowledge-bases/capabilities') return reply({ enabled: false })
    if (path === '/documents') return reply({ documents: ['课程一.pdf'] })
    if (path === '/tutor/tasks') return reply({ items: [] })
    if (path === '/tutor/threads') return reply({ items: [],
      learning_tools: url.searchParams.get('include_tools') === 'true' ? tools : [],
    })
    if (path === '/tutor/next-step') return reply({ suggestion: null })
    if (path === '/tutor/stream') {
      const events = [
        { type: 'learning_tools', items: [
          { name: 'get_learning_evidence', status: 'ok', body: 'PRIVATE-RAW' },
          { name: 'compare_attempts', status: 'empty' },
        ] },
        { type: 'delta', text: '你已经核对过一轮练习。' },
        { type: 'done' },
      ]
      return route.fulfill({ contentType: 'text/event-stream',
        body: events.map(event => 'data: ' + JSON.stringify(event) + '\n\n').join('') })
    }
    return route.fulfill({ status: 500, json: { detail: 'unexpected request' } })
  })
  await page.goto('/tutor')
  const actions = page.getByRole('group', { name: '查阅学习记录' })
  const draft = page.getByLabel('给 AI 导师发消息')
  await expect(actions).toHaveCount(0)
  await page.getByLabel('学习材料').selectOption('课程一.pdf')
  await expect(actions).toBeVisible()
  await page.getByLabel('参考学习记忆').uncheck()
  await expect(actions).toHaveCount(0)
  await page.getByLabel('参考学习记忆').check()
  await page.getByLabel('教学方式').selectOption('exam')
  await expect(actions).toHaveCount(0)
  await page.getByLabel('教学方式').selectOption('guide')
  await actions.getByText('学习进度').click()
  await expect(draft).toHaveValue('查看我的学习进度')
  await actions.getByText('作答对比').click()
  await expect(draft).toHaveValue('查看我的学习进度\n\n对比我最近两次作答')
  expect(posts).toEqual([])
  await page.getByRole('button', { name: '发送', exact: true }).click()
  await expect(page.getByText('学习进度 · 已查阅')).toBeVisible()
  await expect(page.getByText('作答对比 · 记录不足')).toBeVisible()
  await expect(page.getByText('你已经核对过一轮练习。')).toBeVisible()
  await expect(page.locator('body')).not.toContainText('PRIVATE-RAW')
  expect(posts.map(item => item.path)).toEqual(['/tutor/stream'])
  expect(posts[0].body).toMatchObject({ document_id: '课程一.pdf', use_memory: true })
})
