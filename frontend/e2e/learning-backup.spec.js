import { expect, test } from '@playwright/test'

const NOTES_KEY = 'study_notebook_confirmed_notes_v1'
const COURSES_KEY = 'study-loop.courses.v1'

const note = (id, text) => ({
  id,
  text,
  documentId: null,
  conversationId: null,
  confirmed: true,
  createdAt: '2026-12-25T00:00:00.000Z',
  updatedAt: '2026-12-25T00:00:00.000Z',
})

const course = (id, name) => ({ id, name, goal: '', documentIds: [] })

test('本机合并不覆盖同 ID，服务器冲突刷新后必须重新确认', async ({ page }) => {
  const learningRequests = []
  let revision = 3
  let snapshot = {
    version: 1,
    notes: [note('local-note', '远端冲突内容'), note('remote-note', '远端新增笔记')],
    courses: [course('remote-course', '远端课程')],
  }
  let rejectFirstPut = true

  await page.addInitScript(({ notesKey, coursesKey, notes, courses }) => {
    localStorage.setItem(notesKey, JSON.stringify(notes))
    localStorage.setItem(coursesKey, JSON.stringify(courses))
  }, {
    notesKey: NOTES_KEY,
    coursesKey: COURSES_KEY,
    notes: [note('local-note', '必须保留的本机内容')],
    courses: [course('local-course', '本机课程')],
  })
  await page.route('/api/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname.replace('/api', '')
    if (path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/learning-backup') {
      learningRequests.push(`${request.method()} ${path}`)
      if (request.method() === 'GET') return route.fulfill({ json: { revision, snapshot } })
      if (request.method() === 'PUT' && rejectFirstPut) {
        rejectFirstPut = false
        revision = 4
        snapshot = { ...snapshot, notes: [...snapshot.notes, note('newer-note', '并发新增')] }
        return route.fulfill({ status: 409, json: { detail: '学习备份版本冲突' } })
      }
      const body = request.postDataJSON()
      revision += 1
      snapshot = body.snapshot
      return route.fulfill({ json: { revision, snapshot } })
    }
    return route.fulfill({ status: 500, json: { detail: `unexpected ${request.method()} ${path}` } })
  })

  await page.goto('/notes')
  await expect(page.getByText('默认保存在本机', { exact: true })).toBeVisible()
  await page.getByText('备份与恢复').click()
  expect(learningRequests).toEqual([])
  await expect(page.getByText(/确认上传后，服务器才会收到这份备份/)).toBeVisible()

  await page.getByRole('button', { name: '查看服务器版本' }).click()
  await expect(page.getByText('服务器版本 3')).toBeVisible()
  await page.getByRole('button', { name: '合并恢复到本机' }).click()
  await expect(page.getByText(/同 ID 项会保留本机版本/)).toBeVisible()
  await page.getByRole('button', { name: '确认执行' }).click()
  await expect(page.getByRole('status')).toContainText('已新增 1 条笔记、1 个课程')
  await expect(page.getByRole('status')).toContainText('跳过 1 条笔记、0 个课程')

  const local = await page.evaluate(({ notesKey, coursesKey }) => ({
    notes: JSON.parse(localStorage.getItem(notesKey)),
    courses: JSON.parse(localStorage.getItem(coursesKey)),
  }), { notesKey: NOTES_KEY, coursesKey: COURSES_KEY })
  expect(local.notes.find(item => item.id === 'local-note').text).toBe('必须保留的本机内容')
  expect(local.notes.map(item => item.id)).toContain('remote-note')
  expect(local.courses.map(item => item.id)).toContain('remote-course')

  await page.getByRole('button', { name: '上传本机版本' }).click()
  await page.getByRole('button', { name: '确认执行' }).click()
  await expect(page.getByRole('status')).toContainText('版本已变化')
  await expect(page.getByText('服务器版本 4')).toBeVisible()
  await expect(page.getByRole('button', { name: '确认执行' })).toHaveCount(0)

  await page.getByRole('button', { name: '上传本机版本' }).click()
  await page.getByRole('button', { name: '确认执行' }).click()
  await expect(page.getByRole('status')).toContainText('本机版本已上传')
  expect(learningRequests).toEqual([
    'GET /learning-backup',
    'PUT /learning-backup',
    'GET /learning-backup',
    'PUT /learning-backup',
  ])
})

test('统一 JSON 导入报告新增和跳过数量且不请求服务器', async ({ page }) => {
  const learningRequests = []
  await page.addInitScript(({ key, notes }) => localStorage.setItem(key, JSON.stringify(notes)), {
    key: NOTES_KEY,
    notes: [note('same-note', '本机优先')],
  })
  await page.route('/api/**', route => {
    const path = new URL(route.request().url()).pathname.replace('/api', '')
    if (path === '/knowledge-bases/capabilities') {
      return route.fulfill({ json: { enabled: false, available: false } })
    }
    if (path === '/learning-backup') learningRequests.push(route.request().method())
    return route.fulfill({ status: 500, json: { detail: `unexpected ${path}` } })
  })
  await page.goto('/notes')
  await page.getByText('备份与恢复').click()
  await page.getByLabel('选择学习备份 JSON').setInputFiles({
    name: 'backup.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify({
      version: 1,
      notes: [note('same-note', '不能覆盖'), note('added-note', '新增内容')],
      courses: [course('added-course', '新增课程')],
    })),
  })

  await expect(page.getByRole('status')).toContainText('已新增 1 条笔记、1 个课程')
  await expect(page.getByRole('status')).toContainText('跳过 1 条笔记、0 个课程')
  await expect(page.getByText('本机优先')).toBeVisible()
  expect(learningRequests).toEqual([])
})
