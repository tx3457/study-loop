import { expect, test } from '@playwright/test'

const COURSE_KEY = 'study-loop.courses.v1'
const NOTES_KEY = 'study_notebook_confirmed_notes_v1'

async function mockCourseApi(page, state = {}) {
  const requests = []
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    requests.push(`${request.method()} ${path}`)
    if (path === '/knowledge-bases/capabilities') return route.fulfill({ json: { enabled: false, available: false } })
    if (path === '/documents') return route.fulfill({ json: { documents: state.documents || ['微积分.pdf', '线性代数.pdf'] } })
    if (path === '/tutor/threads') return route.fulfill({ json: { items: [
      { conversation_id: 'calc-thread', document_id: '微积分.pdf', title: '极限复习' },
      { conversation_id: 'other-thread', document_id: '其他.pdf', title: '不应出现' },
      { conversation_id: 'global-thread', document_id: null, title: '通用对话' },
    ] } })
    if (path === '/user/default_user/profile') return route.fulfill({ json: state.profile || {
      topic_mastery: { '微积分.pdf': 0.72, '其他.pdf': 0.99 }, weak_points: [], total_sessions: 3,
    } })
    if (path === '/user/default_user/sessions') return route.fulfill({ json: state.sessions || [
      { session_id: 'calc-1', document_id: '微积分.pdf', correct_rate: 0.5 },
      { session_id: 'calc-2', document_id: '微积分.pdf', correct_rate: 1.0 },
      { session_id: 'other-1', document_id: '其他.pdf', correct_rate: 1.0 },
    ] })
    return route.fulfill({ status: 500, json: { detail: `unexpected ${request.method()} ${path}` } })
  })
  return requests
}

test('课程分组只保存在本机并按 document_id 精确汇总', async ({ page }) => {
  const requests = await mockCourseApi(page)
  await page.addInitScript(({ key, notes }) => localStorage.setItem(key, JSON.stringify(notes)), {
    key: NOTES_KEY,
    notes: [
      { id: 'n1', text: '极限定义', documentId: '微积分.pdf', confirmed: true, createdAt: '2026-12-25T00:00:00Z', updatedAt: '2026-12-25T00:00:00Z' },
      { id: 'n2', text: '不能混入', documentId: '其他.pdf', confirmed: true, createdAt: '2026-12-25T00:00:00Z', updatedAt: '2026-12-25T00:00:00Z' },
      { id: 'n3', text: '未绑定', documentId: null, confirmed: true, createdAt: '2026-12-25T00:00:00Z', updatedAt: '2026-12-25T00:00:00Z' },
    ],
  })
  await page.goto('/courses')
  await page.getByRole('button', { name: '新建课程' }).click()
  await page.getByLabel('课程名称').fill('大一数学')
  await page.getByLabel('学习目标').fill('夯实微积分基础')
  await page.getByLabel('微积分.pdf').check()
  await page.getByRole('button', { name: '保存课程' }).click()

  await expect(page.getByRole('heading', { name: '大一数学' })).toBeVisible()
  await expect(page.getByText('近期测验表现').locator('..')).toContainText('72%')
  await expect(page.getByText('可核验成绩样本：2 次已记录测验。')).toBeVisible()
  await expect(page.getByText(/掌握度 72%/)).toHaveCount(0)
  await expect(page.getByText('相关对话').locator('..')).toContainText('1 个')
  await expect(page.getByText('相关笔记').locator('..')).toContainText('1 条')
  await expect(page.getByRole('link', { name: '极限复习' })).toBeVisible()
  await expect(page.getByText('不应出现')).toHaveCount(0)
  await expect(page.getByText('课程按材料汇总笔记和学习记录')).toBeVisible()
  expect(requests.every(item => item.startsWith('GET '))).toBe(true)

  await page.reload()
  await expect(page.getByRole('heading', { name: '大一数学' })).toBeVisible()
  const saved = await page.evaluate(key => JSON.parse(localStorage.getItem(key)), COURSE_KEY)
  expect(saved).toMatchObject([{ name: '大一数学', goal: '夯实微积分基础', documentIds: ['微积分.pdf'] }])
})

test('资料缺失保留绑定，阅读与测验入口保持单材料边界', async ({ page }) => {
  await page.addInitScript(({ key, courses }) => localStorage.setItem(key, JSON.stringify(courses)), {
    key: COURSE_KEY,
    courses: [{ id: 'math', name: '数学', goal: '复习导数', documentIds: ['已删除.pdf', '微积分.pdf'] }],
  })
  await mockCourseApi(page, { documents: ['微积分.pdf'] })
  await page.goto('/courses')

  await expect(page.getByText('已删除.pdf')).toBeVisible()
  await expect(page.getByText('资料缺失', { exact: true })).toBeVisible()
  await expect(page.getByText('请修改课程，选择可用的材料')).toBeVisible()
  await expect(page.getByRole('link', { name: '陪伴阅读' })).toHaveCount(1)
  const quizHref = await page.getByRole('link', { name: '开始测验' }).getAttribute('href')
  expect(quizHref).toBe('/quiz?document_id=%E5%BE%AE%E7%A7%AF%E5%88%86.pdf')

  await page.getByRole('link', { name: '陪伴阅读' }).click()
  await expect(page).toHaveURL(/\/tutor$/)
  await expect(page.getByLabel('教学方式')).toHaveValue('read')
  await expect(page.getByLabel('学习材料')).toHaveValue('微积分.pdf')
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue(/只根据这份材料引导我/)
})

test('单次满分只标为近期测验表现且不臆测分材料样本数', async ({ page }) => {
  await page.addInitScript(({ key, courses }) => localStorage.setItem(key, JSON.stringify(courses)), {
    key: COURSE_KEY,
    courses: [{ id: 'new-course', name: '新课程', goal: '', documentIds: ['微积分.pdf'] }],
  })
  await mockCourseApi(page, {
    profile: { topic_mastery: { '微积分.pdf': 1 }, weak_points: [], total_sessions: 1 },
    sessions: [],
  })
  await page.goto('/courses')

  await expect(page.getByText('近期测验表现').locator('..')).toContainText('100%')
  await expect(page.getByText('当前接口未提供可核验的分材料样本数。')).toBeVisible()
  await expect(page.getByText(/掌握度 100%/)).toHaveCount(0)
})

test('修改或移除分组不会请求删除源资料', async ({ page }) => {
  const requests = await mockCourseApi(page)
  await page.addInitScript(({ key, courses }) => localStorage.setItem(key, JSON.stringify(courses)), {
    key: COURSE_KEY, courses: [{ id: 'c1', name: '旧课程', goal: '', documentIds: ['微积分.pdf'] }],
  })
  await page.goto('/courses')
  await page.getByRole('button', { name: '修改' }).click()
  await page.getByLabel('课程名称').fill('新课程名')
  await page.getByRole('button', { name: '保存课程' }).click()
  await expect(page.getByRole('heading', { name: '新课程名' })).toBeVisible()

  page.once('dialog', dialog => dialog.accept())
  await page.getByRole('button', { name: '移除分组' }).click()
  await expect(page.getByText('选择或新建一门课程')).toBeVisible()
  expect(await page.evaluate(key => JSON.parse(localStorage.getItem(key)), COURSE_KEY)).toEqual([])
  expect(requests.some(item => item.startsWith('DELETE '))).toBe(false)
})

test('损坏的本机课程数据会拒绝覆盖', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem(key, '{broken'), COURSE_KEY)
  await mockCourseApi(page)
  await page.goto('/courses')
  await expect(page.getByRole('alert')).toContainText('不会覆盖原数据')
  await page.getByRole('button', { name: '新建课程' }).click()
  await page.getByLabel('课程名称').fill('不能覆盖')
  await page.getByRole('button', { name: '保存课程' }).click()
  await expect(page.locator('.courses-alert.danger')).toContainText('不会覆盖原数据')
  expect(await page.evaluate(key => localStorage.getItem(key), COURSE_KEY)).toBe('{broken')
})
