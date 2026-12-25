import { expect, test } from '@playwright/test'

const SYNTHETIC_DOCUMENT = '合成材料-同名.pdf'
const PAGED_DOCUMENT = '合成翻页材料.pdf'

function task({
  taskId,
  threadId,
  kind = 'quiz',
  documentId = SYNTHETIC_DOCUMENT,
  knowledgeBaseId = null,
  summary = null,
}) {
  return {
    task_id: taskId,
    thread_id: threadId,
    kind,
    document_id: documentId,
    knowledge_base_id: knowledgeBaseId,
    context_memory_allowed: false,
    learning_write_policy: kind === 'autonomous' ? 'none' : 'graded_evidence_only',
    goal_id: null,
    scope_version: null,
    state: 'completed',
    revision: 2,
    engine_ref: `${taskId}-engine`,
    engine_revision: 2,
    engine_expires_at: 4_102_444_800,
    updated_at: 1_798_192_800,
    progress: summary
      ? { summary }
      : { answered: 3, total: 3, score: 1 },
  }
}

function taskThread({
  threadId,
  kind = 'quiz',
  documentId = SYNTHETIC_DOCUMENT,
  knowledgeBaseId = null,
  updatedAt,
}) {
  return {
    thread_id: threadId,
    document_id: documentId,
    knowledge_base_id: knowledgeBaseId,
    kind,
    state: 'completed',
    updated_at: updatedAt,
  }
}

test('任务历史分页合并后可按材料发现，并在原线程恢复卡片与草稿', async ({ page }) => {
  const firstPageChats = [
    {
      conversation_id: 'thread-shared',
      document_id: SYNTHETIC_DOCUMENT,
      title: '同日已有对话',
      updated_at: 1_798_192_840,
    },
    ...Array.from({ length: 49 }, (_, index) => ({
      conversation_id: `filler-${index}`,
      document_id: null,
      title: `合成占位会话 ${index}`,
      updated_at: 1_798_190_000 - index,
    })),
  ]
  const summaries = [
    taskThread({ threadId: 'thread-shared', updatedAt: 1_798_192_850 }),
    taskThread({ threadId: 'thread-document-a', updatedAt: 1_798_192_830 }),
    taskThread({ threadId: 'thread-document-b', updatedAt: 1_798_192_820 }),
    taskThread({
      threadId: 'thread-knowledge',
      kind: 'autonomous',
      documentId: null,
      knowledgeBaseId: 'kb-synthetic-only',
      updatedAt: 1_798_192_810,
    }),
  ]
  const tasks = new Map([
    ['thread-shared', [task({ taskId: 'task-shared', threadId: 'thread-shared' })]],
    ['thread-document-a', [task({ taskId: 'task-document-a', threadId: 'thread-document-a' })]],
    ['thread-document-b', [task({ taskId: 'task-document-b', threadId: 'thread-document-b' })]],
    ['thread-knowledge', [task({
      taskId: 'task-knowledge',
      threadId: 'thread-knowledge',
      kind: 'autonomous',
      documentId: null,
      knowledgeBaseId: 'kb-synthetic-only',
      summary: '仅属于合成知识库线程的查询结果',
    })]],
    ['thread-paged', [task({
      taskId: 'task-paged',
      threadId: 'thread-paged',
      documentId: PAGED_DOCUMENT,
    })]],
  ])
  const threadPages = []
  const taskReads = []
  let taskStarts = 0

  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace('/api', '')
    if (request.method() === 'GET' && path === '/documents') {
      return route.fulfill({ json: { documents: [SYNTHETIC_DOCUMENT, PAGED_DOCUMENT] } })
    }
    if (request.method() === 'GET' && path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (request.method() === 'GET' && path === '/tutor/threads') {
      const offset = Number(url.searchParams.get('offset') || 0)
      threadPages.push({
        includeTasks: url.searchParams.get('include_tasks'),
        offset,
      })
      return route.fulfill({
        json: offset === 0
          ? { items: firstPageChats, task_threads: summaries }
          : offset === 50
            ? {
                items: [],
                task_threads: [taskThread({
                  threadId: 'thread-paged',
                  documentId: PAGED_DOCUMENT,
                  updatedAt: 1_798_192_800,
                })],
              }
            : { items: [], task_threads: [] },
      })
    }
    if (request.method() === 'GET' && path.startsWith('/tutor/threads/')) {
      const threadId = decodeURIComponent(path.slice('/tutor/threads/'.length))
      if (threadId === 'thread-shared') {
        return route.fulfill({ json: {
          document_id: SYNTHETIC_DOCUMENT,
          total: 1,
          turns: [{
            user_message: '合成历史问题',
            assistant_message: '合成历史回答',
            sources: [],
          }],
        } })
      }
      const matchingSummary = [...summaries, taskThread({
        threadId: 'thread-paged',
        documentId: PAGED_DOCUMENT,
        updatedAt: 1_798_192_800,
      })].find(item => item.thread_id === threadId)
      return route.fulfill({ json: {
        document_id: matchingSummary?.document_id || null,
        total: 0,
        turns: [],
      } })
    }
    if (path === '/tutor/tasks' && request.method() === 'GET') {
      const threadId = url.searchParams.get('thread_id')
      taskReads.push(threadId)
      return route.fulfill({ json: { items: tasks.get(threadId) || [] } })
    }
    if (path === '/tutor/tasks' && request.method() === 'POST') {
      taskStarts += 1
      return route.fulfill({ status: 500, json: { detail: 'history must not start a task' } })
    }
    return route.fulfill({
      status: 500,
      json: { detail: `unexpected synthetic request: ${request.method()} ${path}` },
    })
  })

  await page.goto('/tutor')

  await expect.poll(() => threadPages).toEqual([
    { includeTasks: 'true', offset: 0 },
    { includeTasks: 'true', offset: 50 },
  ])
  const history = page.getByRole('navigation', { name: '历史对话列表' })
  await expect(history.locator('.tutor-thread').filter({ hasText: '同日已有对话' })).toHaveCount(1)

  const search = page.getByLabel('搜索历史会话')
  await search.fill(SYNTHETIC_DOCUMENT)
  await expect(history.locator('.tutor-thread')).toHaveCount(3)
  await expect(history.locator('.tutor-thread').filter({ hasText: SYNTHETIC_DOCUMENT })).toHaveCount(3)

  await search.fill(PAGED_DOCUMENT)
  await expect(history.locator('.tutor-thread').filter({ hasText: PAGED_DOCUMENT })).toHaveCount(1)

  await search.fill('同日已有对话')
  await history.locator('.tutor-thread').filter({ hasText: '同日已有对话' }).click()
  await expect(page.getByText('合成历史回答')).toBeVisible()
  await expect(page.getByRole('region', { name: '学习任务' })).toContainText('已答 3 / 3 题 · 100%')
  await page.getByLabel('给 AI 导师发消息').fill('保留在普通对话线程的草稿')

  await search.fill('知识库')
  const knowledgeThread = history.locator('.tutor-thread').filter({ hasText: '知识库' })
  await expect(knowledgeThread).toHaveCount(1)
  await knowledgeThread.click()
  await expect(page.getByText('仅属于合成知识库线程的查询结果')).toBeVisible()
  await expect(page.getByText('合成历史回答')).toHaveCount(0)
  await page.getByLabel('给 AI 导师发消息').fill('保留在知识库线程的草稿')

  await search.fill('同日已有对话')
  await history.locator('.tutor-thread').filter({ hasText: '同日已有对话' }).click()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('保留在普通对话线程的草稿')
  await expect(page.getByText('仅属于合成知识库线程的查询结果')).toHaveCount(0)

  await search.fill('知识库')
  await knowledgeThread.click()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('保留在知识库线程的草稿')
  expect(taskReads).toContain('thread-shared')
  expect(taskReads).toContain('thread-knowledge')
  expect(taskStarts).toBe(0)
})

test('旧线程接口没有 task_threads 时仍能恢复普通历史', async ({ page }) => {
  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.replace('/api', '')
    if (path === '/documents') return route.fulfill({ json: { documents: [] } })
    if (path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/tutor/threads') {
      return route.fulfill({ json: { items: [{
        conversation_id: 'legacy-thread',
        document_id: null,
        title: '旧接口合成会话',
        updated_at: 1_798_192_800,
      }] } })
    }
    if (path === '/tutor/threads/legacy-thread') {
      return route.fulfill({ json: {
        document_id: null,
        total: 1,
        turns: [{
          user_message: '旧接口问题',
          assistant_message: '旧接口仍可恢复',
          sources: [],
        }],
      } })
    }
    if (path === '/tutor/tasks' && request.method() === 'GET') {
      return route.fulfill({ json: { items: [] } })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${path}` } })
  })

  await page.goto('/tutor')
  await page.getByRole('button', { name: /旧接口合成会话/ }).click()
  await expect(page.getByText('旧接口仍可恢复')).toBeVisible()
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('从材料发起的知识库查询进入单独会话，原对话草稿不随检索发送', async ({ page }) => {
  const original = { conversation_id: 'doc-thread', document_id: SYNTHETIC_DOCUMENT, title: '原材料讨论', updated_at: 11 }
  const submitted = []
  let result = null
  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.slice(4)
    const reply = json => route.fulfill({ json })
    if (path === '/documents') return reply({ documents: [SYNTHETIC_DOCUMENT] })
    if (path === '/knowledge-bases/capabilities') return reply({ enabled: true, available: true })
    if (path === '/knowledge-bases') return reply({ knowledge_bases: [{ id: 'kb-abc', name: '历史文献' }] })
    if (path === '/tutor/threads') return reply({
      items: [original], task_threads: result ? [taskThread({
        threadId: result.thread_id, kind: 'autonomous', knowledgeBaseId: 'kb-abc', documentId: null, updatedAt: 12,
      })] : [],
    })
    if (path.startsWith('/tutor/threads/')) return reply({
      document_id: path.endsWith('doc-thread') ? SYNTHETIC_DOCUMENT : null, total: 0, turns: [],
    })
    if (path === '/tutor/tasks' && request.method() === 'GET') {
      return reply({ items: result && url.searchParams.get('thread_id') === result.thread_id ? [result] : [] })
    }
    if (path === '/tutor/next-step') return reply({ suggestion: null })
    if (path === '/tutor/tasks' && request.method() === 'POST') {
      const body = request.postDataJSON()
      submitted.push(body)
      result = task({ taskId: 'kb-task', threadId: body.thread_id, kind: 'autonomous',
        documentId: null, knowledgeBaseId: 'kb-abc', summary: '知识库查询的结论' })
      return reply(result)
    }
    return route.fulfill({ status: 404, json: {} })
  })
  await page.goto('/tutor')
  const originalButton = page.getByRole('navigation', { name: '历史对话列表' }).getByText('原材料讨论')
  await originalButton.click()
  const composer = page.getByLabel('给 AI 导师发消息')
  await composer.fill('保留在原材料的草稿')
  await page.getByRole('button', { name: '查资料' }).click()
  await page.getByRole('radio', { name: '知识库' }).check()
  await page.getByLabel('查询问题').fill('查阅时间顺序')
  await page.getByRole('button', { name: '确认开始' }).click()
  await expect(page.getByText('知识库查询的结论')).toBeVisible()
  await expect(composer).toHaveValue('')
  expect(submitted).toHaveLength(1)
  expect(submitted[0]).toMatchObject({ document_id: null, knowledge_base_id: 'kb-abc', goal: '查阅时间顺序',
    context_memory_allowed: false, learning_write_policy: 'none' })
  expect(submitted[0].thread_id).not.toBe(original.conversation_id)
  await originalButton.click()
  await expect(composer).toHaveValue('保留在原材料的草稿')
  await expect(page.getByText('知识库查询的结论')).toHaveCount(0)
})
