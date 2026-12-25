import { expect, test } from '@playwright/test'

async function mockTutorApi(page) {
  const requests = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    if (path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/documents') {
      return route.fulfill({ json: { documents: ['并发编程.pdf'] } })
    }
    if (path === '/tutor/threads' && request.method() === 'GET') {
      return route.fulfill({ json: { items: [] } })
    }
    if (path === '/tutor/stream') {
      requests.push({ body: request.postDataJSON(), key: request.headers()['idempotency-key'] })
      return route.fulfill({
        contentType: 'text/event-stream',
        body: [
          'data: {"type":"delta","text":"volatile 解决的是可见性。"}\n\n',
          'data: {"type":"sources","items":[{"excerpt":"volatile 变量的写入对其他线程可见。","page":12,"chunk_id":"c1"}]}\n\n',
          'data: {"type":"done"}\n\n',
        ].join(''),
      })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${request.method()} ${path}` } })
  })
  return requests
}

test('导师保留用户控制并展示流式回答来源', async ({ page }) => {
  const requests = await mockTutorApi(page)
  await page.goto('/tutor')

  await page.getByLabel('教学方式').selectOption('feynman')
  await page.getByLabel('学习材料').selectOption('并发编程.pdf')
  await page.getByLabel('给 AI 导师发消息').fill('volatile 为什么不能保证 i++ 原子性？')
  await page.getByRole('button', { name: '发送' }).click()

  await expect(page.getByText('volatile 解决的是可见性。')).toBeVisible()
  await page.getByText('参考原文（1）').click()
  await expect(page.getByText('volatile 变量的写入对其他线程可见。')).toBeVisible()
  expect(requests).toHaveLength(1)
  expect(requests[0].body).toMatchObject({
    document_id: '并发编程.pdf',
    mode: 'feynman',
    use_memory: true,
  })
  expect(requests[0].body.conversation_id).toMatch(/^[0-9a-f-]{36}$/i)
  expect(requests[0].key).toMatch(/^[0-9a-f-]{36}$/i)
})

test('位置状态只预填，不自动发送', async ({ page }) => {
  const requests = await mockTutorApi(page)
  await page.goto('/notes')
  await expect(page.getByLabel('笔记内容')).toBeVisible()
  await page.evaluate(() => {
    history.pushState({
      usr: { prompt: '考我链式法则', documentId: '并发编程.pdf', mode: 'exam' },
    }, '', '/tutor')
    window.dispatchEvent(new PopStateEvent('popstate', { state: history.state }))
  })

  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('考我链式法则')
  await expect(page.getByLabel('教学方式')).toHaveValue('exam')
  expect(requests).toHaveLength(0)
})

test('失败后使用同一会话和请求标识重试', async ({ page }) => {
  const attempts = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    if (path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/documents') return route.fulfill({ json: { documents: [] } })
    if (path === '/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (path === '/tutor/stream') {
      attempts.push({ key: request.headers()['idempotency-key'], body: request.postDataJSON() })
      return route.fulfill({
        contentType: 'text/event-stream',
        body: attempts.length === 1
          ? 'data: {"type":"error","message":"模型暂时不可用"}\n\n'
          : 'data: {"type":"delta","text":"已经恢复。"}\n\ndata: {"type":"done"}\n\n',
      })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${path}` } })
  })

  await page.goto('/tutor')
  await page.getByLabel('给 AI 导师发消息').fill('继续刚才的问题')
  await page.getByRole('button', { name: '发送' }).click()
  await page.getByRole('button', { name: '使用原请求重试' }).click()
  await expect(page.getByText('已经恢复。')).toBeVisible()

  expect(attempts).toHaveLength(2)
  expect(attempts[1].key).toBe(attempts[0].key)
  expect(attempts[1].body.conversation_id).toBe(attempts[0].body.conversation_id)
  expect(attempts[1].body.message).toBe(attempts[0].body.message)
})

test('导师历史含原文，搜索与新对话保持材料隔离', async ({ page }) => {
  const attempts = []
  await page.route('/api/**', route => {
    const path = new URL(route.request().url()).pathname
    if (path === '/api/documents') return route.fulfill({ json: { documents: ['概率论.pdf'] } })
    if (path === '/api/tutor/threads') return route.fulfill({ json: { items: [
      { conversation_id: 'history-1', document_id: '概率论.pdf', title: '条件概率' },
      { conversation_id: 'history-2', document_id: null, title: '面试练习' },
    ] } })
    if (path === '/api/tutor/threads/history-1') return route.fulfill({ json: {
      document_id: '概率论.pdf', total: 1,
      turns: [{ user_message: '如何求条件概率？', assistant_message: '**定义**见原文 [1]',
        sources: [{ page: 5, chunk_id: 'c1', excerpt: '给定事件的概率大于零。' }] }],
    } })
    if (path === '/api/tutor/stream') attempts.push(route.request().postDataJSON())
    return route.fulfill({ json: { enabled: false, available: false } })
  })
  await page.goto('/tutor')
  await page.getByLabel('搜索历史会话').fill('条件')
  await expect(page.getByText('面试练习')).toHaveCount(0)
  await page.getByRole('button', { name: /条件概率/ }).click()
  await expect(page.getByLabel('学习材料')).toBeDisabled()
  await expect(page.locator('.tutor-message strong')).toHaveText('定义')
  await page.getByText('参考原文（1）').click()
  await expect(page.getByText('给定事件的概率大于零。')).toBeVisible()
  await page.getByRole('button', { name: '新对话' }).click()
  await expect(page.getByLabel('学习材料')).toHaveValue('')
  await expect(page.getByLabel('学习材料')).toBeEnabled()
  await expect(page.locator('.tutor-message')).toHaveCount(0)
  expect(attempts).toEqual([])
})

test('流意外断开时不能将半段回答当成已保存结果', async ({ page }) => {
  await mockTutorApi(page)
  await page.route('/api/tutor/stream', route => route.fulfill({
    contentType: 'text/event-stream',
    body: 'data: {"type":"delta","text":"不完整的讲解"}\n\n',
  }))
  await page.goto('/tutor')
  await page.getByLabel('给 AI 导师发消息').fill('讲讲链式法则')
  await page.getByRole('button', { name: '发送' }).click()
  await expect(page.getByRole('alert')).toContainText('回复中断')
  await expect(page.getByRole('button', { name: '使用原请求重试' })).toBeVisible()
  await expect(page.getByRole('button', { name: '存入笔记' })).toHaveCount(0)
})
