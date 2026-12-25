import { expect, test } from '@playwright/test'

function step(concept, extra = {}) {
  return {
    concept, action: 'explain', reason: '最近答错过，先看看思路。',
    evidence: { correct: false, business_date: '2026-12-25', question_index: 2, hint_status: 'shown' },
    ...extra,
  }
}

async function setup(page, handle, currentTask = null) {
  const starts = []
  const reads = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.slice(4)
    const respond = json => route.fulfill({ json })
    if (path === '/documents') return respond({ documents: ['数列.pdf', '函数.pdf'] })
    if (path === '/knowledge-bases/capabilities') return respond({ enabled: false })
    if (path === '/tutor/threads') return respond({ items: [] })
    if (path === '/tutor/tasks' && request.method() === 'GET') {
      return respond({ items: currentTask ? [{ ...currentTask, thread_id: url.searchParams.get('thread_id') }] : [] })
    }
    if (path === '/tutor/next-step' && request.method() === 'GET') {
      const documentId = url.searchParams.get('document_id')
      reads.push(documentId)
      const suggestion = await handle(documentId, reads.length)
      return respond({ suggestion })
    }
    if (request.method() === 'POST') starts.push({ path, payload: request.postDataJSON() })
    return route.fulfill({ status: 409, json: { detail: '模拟请求被拒绝' } })
  })
  await page.goto('/tutor')
  return {
    starts, reads, material: page.getByLabel('学习材料'), memory: page.getByLabel('参考学习记忆'),
    card: page.getByRole('region', { name: '下一步建议' }), draft: page.getByLabel('给 AI 导师发消息'),
  }
}

const completedQuiz = {
  task_id: 'task-completed-1', kind: 'quiz', document_id: '数列.pdf', state: 'completed',
  context_memory_allowed: true, revision: 4, updated_at: 10,
  progress: { answered: 3, total: 3, score: 2 / 3 },
}

test('建议只预填，保留已有草稿和模式。正式新题需要独立确认并沿用原目标版本', async ({ page }) => {
  const { starts, material, draft, card } = await setup(page, () => step('递推关系', { goal_id: 'goal-4', scope_version: 3 }))
  await material.selectOption('数列.pdf')
  await expect(card).toContainText('第 3 题')
  await expect(card).toContainText('使用过提示')
  await draft.fill('我原来的想法')
  await page.getByLabel('教学方式').selectOption('direct')
  await card.getByText('追加到草稿').click()
  await expect(draft).toHaveValue(/^我原来的想法\n\n关于「递推关系」/)
  await expect(page.getByLabel('教学方式')).toHaveValue('direct')
  await card.getByText('换一道新题').click()
  await expect(page.getByLabel('练习目标')).toHaveValue(/递推关系/)
  await expect(page.getByLabel('题量')).toHaveValue('1')
  await page.getByRole('button', { name: '取消', exact: true }).click()
  await expect(draft).toHaveValue(/^我原来的想法/)
  expect(starts).toEqual([])
  await card.getByText('换一道新题').click()
  await page.getByRole('button', { name: '确认开始' }).click()
  await expect.poll(() => starts.length).toBe(1)
  expect(starts[0].path).toBe('/tutor/tasks')
  expect(starts[0].payload).toMatchObject({
    kind: 'quiz', count: 1, document_id: '数列.pdf', goal_id: 'goal-4', scope_version: 3,
    learning_write_policy: 'graded_evidence_only',
  })
})

test('当前已完成题的建议可明确启动同知识点变式复测', async ({ page }) => {
  const { starts, material, card } = await setup(page, () => step('递推关系', {
    task_id: 'task-completed-1', goal_id: 'goal-4', scope_version: 3,
    evidence: {
      correct: false, business_date: '2026-12-25', question_index: 2,
      hint_status: 'shown', from_current_task: true,
    },
  }), completedQuiz)
  await material.selectOption('数列.pdf')
  await card.getByRole('button', { name: '同知识点变式复测' }).click()
  const dialog = page.getByRole('dialog', { name: '带我练' })
  await expect(dialog).toContainText('同一知识点生成 1 道新题')
  await expect(dialog.getByLabel('练习目标')).toHaveJSProperty('readOnly', true)
  await expect(dialog.getByRole('radio', { name: '同知识点变式复测' })).toBeChecked()
  await page.getByRole('button', { name: '确认开始' }).click()
  await expect.poll(() => starts.length).toBe(1)
  expect(starts[0].payload).toMatchObject({
    kind: 'quiz', count: 1, goal_id: 'goal-4', scope_version: 3,
    variant_of_task_id: 'task-completed-1', variant_question_index: 2,
  })
})

test('关闭记忆时变式复测不会暗退化或发送原题来源', async ({ page }) => {
  const { starts, material, memory, card } = await setup(page, () => step('递推关系', {
    task_id: 'task-completed-1', goal_id: 'goal-4', scope_version: 3,
    evidence: { question_index: 2, hint_status: 'shown', from_current_task: true },
  }), completedQuiz)
  await material.selectOption('数列.pdf')
  await card.getByRole('button', { name: '同知识点变式复测' }).click()
  await memory.uncheck()
  await page.getByRole('button', { name: '确认开始' }).click()
  await expect(page.getByRole('alert')).toContainText('请重新开启学习记忆，或明确改选普通练习')
  expect(starts).toEqual([])

  await page.getByRole('radio', { name: '改为普通练习' }).check()
  await page.getByRole('button', { name: '确认开始' }).click()
  await expect.poll(() => starts.length).toBe(1)
  expect(starts[0].payload).not.toHaveProperty('variant_of_task_id')
  expect(starts[0].payload).not.toHaveProperty('variant_question_index')
})

test('切换材料和关闭记忆后，迟到的旧回复不会复活或覆盖新草稿', async ({ page }) => {
  const old = Promise.withResolvers()
  const pending = Promise.withResolvers()
  const { material, draft, memory, card, reads, starts } = await setup(page, (_, n) => {
    if (n === 1) return old.promise
    if (n === 3) return pending.promise
    return step('单调性', { action: 'recall' })
  })
  await material.selectOption('数列.pdf')
  await expect.poll(() => reads).toEqual(['数列.pdf'])
  await material.selectOption('函数.pdf')
  await expect(card).toContainText('单调性')
  await draft.fill('我刚输入的想法')
  old.resolve(step('旧材料的私有内容'))
  await expect(draft).toHaveValue('我刚输入的想法')
  await expect(card).not.toContainText('旧材料')
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect.poll(() => reads.length).toBe(3)
  await memory.uncheck()
  pending.resolve(step('迟到的失效建议'))
  await expect(card).toHaveCount(0)
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect(draft).toHaveValue('我刚输入的想法')
  expect(reads).toHaveLength(3)
  await draft.clear()
  await memory.check()
  await card.getByText('我来复述').click()
  await expect(page.getByLabel('教学方式')).toHaveValue('feynman')
  await expect(draft).toHaveValue(/单调性/)
  await card.getByText('暂时跳过').click()
  await expect(card).toHaveCount(0)
  expect(starts).toEqual([])
})

test('严格测验和模拟面试不显示复盘建议，关闭记忆后不请求个人建议', async ({ page }) => {
  const { material, card, reads, memory } = await setup(page, () => step('极限'))
  const mode = page.getByLabel('教学方式')
  await mode.selectOption('exam')
  await material.selectOption('函数.pdf')
  await mode.selectOption('interview')
  await memory.uncheck()
  await mode.selectOption('guide')
  await expect(card).toHaveCount(0)
  expect(reads).toEqual([])
  await memory.check()
  await expect(card).toContainText('极限')
  await mode.selectOption('exam')
  await expect(card).toHaveCount(0)
  expect(reads).toEqual(['函数.pdf'])
})
