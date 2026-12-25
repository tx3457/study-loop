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
  await page.getByLabel('给 AI 导师发消息').fill('换个问题')
  await page.getByRole('button', { name: '放弃待恢复请求' }).click()
  await expect(page.getByRole('button', { name: '发送', exact: true })).toBeEnabled()
})

test('刷新后手动沿用原请求完整设置且不覆盖新草稿', async ({ page }) => {
  const attempts = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path === '/api/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/api/documents') return route.fulfill({ json: { documents: ['并发编程.pdf'] } })
    if (path === '/api/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (path.startsWith('/api/tutor/threads/')) {
      return route.fulfill({ status: 404, json: { detail: 'not saved' } })
    }
    if (path === '/api/tutor/stream') {
      attempts.push({ key: request.headers()['idempotency-key'], body: request.postDataJSON() })
      return route.fulfill({
        contentType: 'text/event-stream',
        body: attempts.length === 1
          ? 'data: {"type":"delta","text":"半段回答"}\n\n'
          : 'data: {"type":"delta","text":"恢复完成"}\n\ndata: {"type":"done"}\n\n',
      })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${path}` } })
  })

  await page.goto('/tutor')
  await page.getByLabel('教学方式').selectOption('exam')
  await page.getByLabel('学习材料').selectOption('并发编程.pdf')
  await page.getByLabel('参考学习记忆').uncheck()
  await page.getByLabel('给 AI 导师发消息').fill('原问题')
  await page.getByRole('button', { name: '发送' }).click()
  await expect(page.getByRole('alert')).toContainText('回复中断')

  await page.reload()
  await expect(page.getByText('有一条未确认保存的请求')).toBeVisible()
  await expect(page.getByRole('button', { name: '沿用原设置恢复' })).toBeVisible()
  expect(attempts).toHaveLength(1)

  await page.getByLabel('给 AI 导师发消息').fill('刷新后新写的草稿')
  await page.getByRole('button', { name: '沿用原设置恢复' }).click()
  await expect(page.getByText('恢复完成')).toBeVisible()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('刷新后新写的草稿')
  expect(attempts).toHaveLength(2)
  expect(attempts[1]).toEqual(attempts[0])
  expect(attempts[1].body).toMatchObject({
    document_id: '并发编程.pdf',
    mode: 'exam',
    use_memory: false,
    message: '原问题',
  })
})

test('待恢复请求若已保存则只恢复历史而不重复发送', async ({ page }) => {
  let streamCalls = 0
  await page.addInitScript(() => {
    sessionStorage.setItem('study-loop.tutor.recovery.v1', JSON.stringify({
      version: 1,
      message: '已经保存的问题',
      conversationId: 'recovered-conversation',
      idempotencyKey: '12345678-recovery-key',
      documentId: null,
      mode: 'guide',
      useMemory: true,
      turnCountBefore: 0,
    }))
  })
  await page.route('/api/**', async route => {
    const path = new URL(route.request().url()).pathname
    if (path === '/api/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/api/documents') return route.fulfill({ json: { documents: [] } })
    // The recovery conversation is deliberately absent from the first history page.
    if (path === '/api/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (path === '/api/tutor/threads/recovered-conversation') {
      return route.fulfill({ json: {
        document_id: null,
        total: 1,
        turns: [{
          user_message: '已经保存的问题',
          assistant_message: '已保存的回答',
          request_key: '12345678-recovery-key',
          sources: [],
        }],
      } })
    }
    if (path === '/api/tutor/stream') {
      streamCalls += 1
      return route.fulfill({ contentType: 'text/event-stream', body: 'data: {"type":"done"}\n\n' })
    }
    return route.fulfill({ json: { enabled: false, available: false } })
  })

  await page.goto('/tutor')
  await expect(page.getByText('已保存的回答')).toBeVisible()
  await expect(page.getByText('上次请求已保存，无需重试。')).toBeVisible()
  await expect(page.getByRole('button', { name: '沿用原设置恢复' })).toHaveCount(0)
  expect(streamCalls).toBe(0)
  await expect.poll(() => page.evaluate(() => sessionStorage.getItem('study-loop.tutor.recovery.v1'))).toBeNull()
})

test('相同文字但请求标识不同不能误判为已保存', async ({ page }) => {
  await page.addInitScript(() => {
    sessionStorage.setItem('study-loop.tutor.recovery.v1', JSON.stringify({
      version: 1,
      message: '重复问题',
      conversationId: 'same-text-conversation',
      idempotencyKey: '12345678-pending-key',
      documentId: null,
      mode: 'guide',
      useMemory: true,
      turnCountBefore: 0,
    }))
  })
  await page.route('/api/**', route => {
    const path = new URL(route.request().url()).pathname
    if (path === '/api/documents') return route.fulfill({ json: { documents: [] } })
    if (path === '/api/tutor/threads') return route.fulfill({ json: { items: [] } })
    if (path === '/api/tutor/threads/same-text-conversation') {
      return route.fulfill({ json: {
        document_id: null,
        total: 1,
        turns: [{
          user_message: '重复问题',
          assistant_message: '另一标签页的回答',
          request_key: '12345678-other-tab-key',
          sources: [],
        }],
      } })
    }
    return route.fulfill({ json: { enabled: false, available: false } })
  })

  await page.goto('/tutor')
  await expect(page.getByText('有一条未确认保存的请求')).toBeVisible()
  await expect(page.getByRole('button', { name: '沿用原设置恢复' })).toBeVisible()
  await expect(page.getByText('上次请求已保存，无需重试。')).toHaveCount(0)
  await expect.poll(() => page.evaluate(() => (
    JSON.parse(sessionStorage.getItem('study-loop.tutor.recovery.v1')).idempotencyKey
  ))).toBe('12345678-pending-key')
})

test('切换其他历史不会丢弃待恢复请求，只有明确放弃才清除', async ({ page }) => {
  await page.addInitScript(() => {
    sessionStorage.setItem('study-loop.tutor.recovery.v1', JSON.stringify({
      version: 1,
      message: '待恢复问题',
      conversationId: 'pending-conversation',
      idempotencyKey: '12345678-pending-key',
      documentId: null,
      mode: 'direct',
      useMemory: false,
    }))
  })
  await page.route('/api/**', route => {
    const path = new URL(route.request().url()).pathname
    if (path === '/api/documents') return route.fulfill({ json: { documents: [] } })
    if (path === '/api/tutor/threads') return route.fulfill({ json: { items: [
      { conversation_id: 'older-conversation', document_id: null, title: '旧对话' },
    ] } })
    if (path === '/api/tutor/threads/older-conversation') {
      return route.fulfill({ json: { document_id: null, turns: [] } })
    }
    if (path === '/api/tutor/threads/pending-conversation') {
      return route.fulfill({ status: 404, json: { detail: 'not saved' } })
    }
    if (path === '/api/tutor/stream') {
      return route.fulfill({
        contentType: 'text/event-stream',
        body: 'data: {"type":"delta","text":"恢复完成"}\n\ndata: {"type":"done"}\n\n',
      })
    }
    return route.fulfill({ json: { enabled: false, available: false } })
  })

  await page.goto('/tutor')
  await page.getByLabel('给 AI 导师发消息').fill('只属于待恢复会话的新草稿')
  await page.getByRole('button', { name: /旧对话/ }).click()
  await expect(page.getByText('有一条未确认保存的请求')).toBeVisible()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('')
  await page.getByRole('button', { name: '沿用原设置恢复' }).click()
  await expect(page.getByText('恢复完成')).toBeVisible()
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue('只属于待恢复会话的新草稿')

  // Create another pending item to verify that only an explicit abandon clears it.
  await page.evaluate(() => {
    sessionStorage.setItem('study-loop.tutor.recovery.v1', JSON.stringify({
      version: 1,
      message: '再次待恢复',
      conversationId: 'pending-conversation',
      idempotencyKey: '12345678-second-pending-key',
      documentId: null,
      mode: 'direct',
      useMemory: false,
    }))
  })
  await page.reload()
  await page.getByRole('button', { name: '放弃待恢复请求' }).click()
  await expect(page.getByText('有一条未确认保存的请求')).toHaveCount(0)
  await expect.poll(() => page.evaluate(() => sessionStorage.getItem('study-loop.tutor.recovery.v1'))).toBeNull()
})

test('会话存储不可用仍能提问并明确提示恢复限制', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'sessionStorage', { get() { throw new Error('blocked') } })
  })
  const requests = await mockTutorApi(page)
  await page.goto('/tutor')
  await page.getByLabel('给 AI 导师发消息').fill('解释内存可见性')
  await page.getByRole('button', { name: '发送', exact: true }).click()
  await expect(page.getByText('volatile 解决的是可见性。')).toBeVisible()
  await expect(page.getByText(/当前浏览器无法暂存请求/)).toBeVisible()
  expect(requests).toHaveLength(1)
})
