import { expect, test } from '@playwright/test'

const task = {
  task_id: 'task-quiz-1',
  thread_id: null,
  kind: 'quiz',
  document_id: '算法.pdf',
  knowledge_base_id: null,
  context_memory_allowed: false,
  learning_write_policy: 'graded_evidence_only',
  goal_id: 'goal-dp',
  scope_version: 4,
  state: 'active',
  revision: 1,
  engine_ref: 'quiz-session-1',
  engine_revision: 1,
  engine_expires_at: 4_102_444_800,
  updated_at: 1_798_192_800,
  progress: { answered: 0, total: 3 },
}

async function mockTutor(page, onTaskRequest = null) {
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    if (path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/documents') return route.fulfill({ json: { documents: ['算法.pdf'] } })
    if (path === '/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (path === '/tutor/tasks' && request.method() === 'GET') {
      return route.fulfill({ json: { items: [] } })
    }
    if (path === '/tutor/tasks' && request.method() === 'POST') {
      onTaskRequest?.(request)
      return route.fulfill({ json: { ...task, thread_id: request.postDataJSON().thread_id } })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${request.method()} ${path}` } })
  })
}

test('previewing and cancelling a learning action neither starts a task nor consumes the chat draft', async ({ page }) => {
  const taskRequests = []
  await mockTutor(page, request => taskRequests.push(request.postDataJSON()))
  await page.goto('/tutor')
  await page.getByLabel('学习材料').selectOption('算法.pdf')
  await page.getByLabel('给 AI 导师发消息').fill('我还想追问状态转移方程')

  await page.getByRole('button', { name: '带我练' }).click()
  await expect(page.getByRole('dialog', { name: '带我练' })).toBeVisible()
  await page.getByRole('button', { name: '取消' }).click()

  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('我还想追问状态转移方程')
  expect(taskRequests).toEqual([])
})

test('confirmed goal-bound quiz uses the current memory choice and explicit graded policy', async ({ page }) => {
  const taskRequests = []
  await mockTutor(page, request => taskRequests.push({
    body: request.postDataJSON(),
    key: request.headers()['idempotency-key'],
  }))
  await page.goto('/notes')
  await page.evaluate(() => {
    history.pushState({
      usr: {
        documentId: '算法.pdf',
        prompt: '动态规划',
        goalId: 'goal-dp',
        scopeVersion: 4,
        mode: 'guide',
      },
    }, '', '/tutor')
    window.dispatchEvent(new PopStateEvent('popstate', { state: history.state }))
  })
  await page.getByLabel('参考学习记忆').uncheck()
  await page.getByRole('button', { name: '带我练' }).click()
  await expect(page.getByLabel('练习目标')).toHaveValue('动态规划')
  await page.getByRole('radio', { name: '普通客观题' }).check()
  await page.getByRole('button', { name: '确认开始' }).click()

  await expect.poll(() => taskRequests.length).toBe(1)
  expect(taskRequests[0].key).toMatch(/^[0-9a-f-]{36}$/i)
  expect(taskRequests[0].body).toEqual({
    thread_id: taskRequests[0].body.thread_id,
    kind: 'quiz',
    document_id: '算法.pdf',
    goal: '动态规划',
    count: 3,
    context_memory_allowed: false,
    learning_write_policy: 'graded_evidence_only',
    goal_id: 'goal-dp',
    scope_version: 4,
  })
  expect(taskRequests[0].body.thread_id).toMatch(/^[0-9a-f-]{36}$/i)
})

test('read-only research is explicit and task cards can be reconciled without sending chat', async ({ page }) => {
  let taskReads = 0
  let reconciles = 0
  let taskThreadId = null
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    if (path === '/knowledge-bases/capabilities') return route.fulfill({ json: { enabled: false, available: false } })
    if (path === '/documents') return route.fulfill({ json: { documents: ['算法.pdf'] } })
    if (path === '/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (path === '/tutor/tasks' && request.method() === 'GET') {
      taskReads += 1
      taskThreadId = new URL(request.url()).searchParams.get('thread_id')
      return route.fulfill({ json: { items: [{ ...task, thread_id: taskThreadId }] } })
    }
    if (path === '/tutor/tasks/task-quiz-1/reconcile' && request.method() === 'POST') {
      reconciles += 1
      return route.fulfill({ json: { ...task, thread_id: taskThreadId, state: 'completed', revision: 2, progress: { answered: 3, total: 3, score: 1 } } })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${request.method()} ${path}` } })
  })

  await page.goto('/tutor')
  await expect(page.getByRole('region', { name: '学习任务' })).toContainText('已完成')
  await expect(page.getByRole('button', { name: '查看结果' })).toBeVisible()
  await page.getByRole('button', { name: '查资料' }).click()
  await expect(page.getByRole('dialog', { name: '查资料' })).toContainText('只读查询')

  expect(taskReads).toBe(1)
  expect(reconciles).toBe(1)
})

test('restoring a tutor quiz after a hint keeps the task, prompt history and unsent draft', async ({ page }) => {
  await restoreQuizAfterHint(page, false)
})

test('三级提示在刷新后续接已有层级，最后一层不再重复请求', async ({ page }) => {
  await restoreQuizAfterHint(page, true)
})

async function restoreQuizAfterHint(page, progressive) {
  const calls = []
  let current
  let revision = 1
  let level = 0
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    const reply = json => route.fulfill({ json })
    if (path === '/documents') return reply({ documents: ['算法.pdf'] })
    if (path === '/knowledge-bases/capabilities') return reply({ enabled: false })
    if (path === '/tutor/threads') return reply({ items: [] })
    if (path === '/tutor/next-step' && request.method() === 'GET') return reply({ suggestion: null })
    if (path === '/tutor/tasks' && request.method() === 'GET') return reply({ items: current ? [current] : [] })
    if (path === '/tutor/tasks' && request.method() === 'POST') {
      calls.push('start')
      current = { ...task, thread_id: request.postDataJSON().thread_id, progress: { total: 1, answered: 0 } }
      return reply(current)
    }
    if (path === '/session/quiz-session-1') {
      return reply({
        session_id: task.engine_ref, document_id: task.document_id, schema_version: 1,
        status: 'active', origin: 'standard', total: 1, answered_count: 0, revision,
        questions: [{ index: 0, question: '哪种排序稳定？', options: ['归并排序', '快速排序'], type: 'choice' }],
        expires_at: task.engine_expires_at, busy: false,
      })
    }
    if (path === '/tutor/tasks/task-quiz-1/hints') {
      const body = request.postDataJSON()
      calls.push(body.action)
      expect(body.question_index).toBe(0)
      expect(body.revision).toBe(revision)
      if (body.action === 'hint') level += 1
      return reply({
        revision: ++revision, question_index: 0, hint_status: level ? 'shown' : 'none_recorded',
        hint: body.action === 'hint' ? '考虑相等元素的顺序。' : undefined,
        ...(progressive && {
          hint_level: level, max_hint_level: 3, hint: level ? `第 ${level} 层线索` : undefined,
        }),
      })
    }
    if (path === '/tutor/tasks/task-quiz-1/reconcile') return reply({ ...current, engine_revision: revision })
    calls.push(path)
    return route.fulfill({ status: 500, json: { detail: 'unexpected request' } })
  })
  const button = name => page.getByRole('button', { name, exact: true })
  await page.goto('/tutor')
  await page.getByLabel('学习材料').selectOption('算法.pdf')
  await page.getByLabel('给 AI 导师发消息').fill('我还想学排序')
  await button('带我练').click()
  await page.getByLabel('练习目标').fill('排序')
  await page.getByLabel('题量').selectOption('1')
  await button('确认开始').click()
  await button('给我提示').click()
  await expect(page.getByText(progressive ? '第 1 层线索' : '考虑相等元素的顺序。')).toBeVisible()
  if (progressive) {
    await button('再给一点提示（1/3）').click()
    await expect(page.getByText('第 2 层线索')).toBeVisible()
  }
  await page.reload()
  await expect(page.getByText('这道题已使用过提示。')).toBeVisible()
  if (progressive) {
    await expect(page.getByText('第 2 层线索')).toBeVisible()
    await button('再给一点提示（2/3）').click()
    await expect(page.getByText('第 3 层线索')).toBeVisible()
    await expect(page.getByRole('button', { name: /给我提示|再给一点提示/ })).toHaveCount(0)
  }
  await button('返回 AI 导师').click()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('我还想学排序')
  await expect(button('继续')).toBeVisible()
  expect(calls).toEqual(progressive
    ? ['start', 'show', 'hint', 'hint', 'show', 'hint', 'leave']
    : ['start', 'show', 'hint', 'show', 'leave'])
}
