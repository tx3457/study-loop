import { expect, test } from '@playwright/test'

const STORAGE_KEY = 'study_notebook_confirmed_notes_v1'

test.beforeEach(async ({ page }) => {
  await page.route('/api/knowledge-bases/capabilities', route => route.fulfill({ json: { enabled: false, available: false } }))
  await page.addInitScript(key => localStorage.removeItem(key), STORAGE_KEY)
})

test('笔记只在确认后保存，并支持检索、编辑和删除', async ({ page }) => {
  await page.goto('/notes')
  await page.getByLabel('关联材料（选填）').fill('并发编程.pdf')
  await page.getByLabel('笔记内容').fill('volatile 只保证可见性，不保证复合操作原子性。')
  expect(await page.evaluate(key => localStorage.getItem(key), STORAGE_KEY)).toBeNull()
  await page.getByRole('button', { name: '确认保存' }).click()

  await expect(page.getByText('volatile 只保证可见性')).toBeVisible()
  await page.getByLabel('搜索笔记').fill('原子性')
  await expect(page.locator('.note-card')).toHaveCount(1)
  await page.getByLabel('搜索笔记').fill('不存在')
  await expect(page.getByText('没有匹配的笔记')).toBeVisible()
  await page.getByLabel('搜索笔记').fill('')

  await page.getByRole('button', { name: '编辑' }).click()
  await page.getByLabel('编辑笔记内容').fill('volatile 只保证线程可见性。')
  await page.getByRole('button', { name: '保存修改' }).click()
  await expect(page.getByText('volatile 只保证线程可见性')).toBeVisible()

  page.once('dialog', dialog => dialog.accept())
  await page.getByRole('button', { name: '删除' }).click()
  await expect(page.getByText('还没有笔记')).toBeVisible()
})

test('逐题自测携带材料和笔记预填导师但不自动发送', async ({ page }) => {
  await page.addInitScript(({ key, note }) => localStorage.setItem(key, JSON.stringify([note])), {
    key: STORAGE_KEY,
    note: { id: 'n1', text: '链式法则要从外层向内层求导。', documentId: '微积分.pdf', confirmed: true, createdAt: '2026-12-25T00:00:00Z', updatedAt: '2026-12-25T00:00:00Z' },
  })
  await page.route('/api/**', route => {
    const path = new URL(route.request().url()).pathname
    if (path.endsWith('/documents')) return route.fulfill({ json: { documents: ['微积分.pdf'] } })
    if (path.endsWith('/tutor/threads')) return route.fulfill({ json: { items: [] } })
    return route.fulfill({ status: 500, json: { detail: 'unexpected request' } })
  })
  await page.goto('/notes')
  await page.getByRole('link', { name: '逐题自测' }).click()
  await expect(page).toHaveURL(/\/tutor$/)
  await expect(page.getByLabel('教学方式')).toHaveValue('exam')
  await expect(page.getByLabel('学习材料')).toHaveValue('微积分.pdf')
  await expect(page.getByLabel('给 AI 导师发消息')).toHaveValue(/链式法则/)
})

test('损坏或禁用存储时给出说明且不覆盖草稿', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem(key, '{broken'), STORAGE_KEY)
  await page.goto('/notes')
  await expect(page.getByRole('alert')).toContainText('笔记数据已损坏')
  await page.getByLabel('笔记内容').fill('仍需保留的草稿')
  await page.getByRole('button', { name: '确认保存' }).click()
  await expect(page.getByLabel('笔记内容')).toHaveValue('')
  await expect(page.getByText('仍需保留的草稿')).toBeVisible()
  expect(await page.evaluate(() => localStorage.getItem('study_notebook_corrupted_backup_v1'))).toBe('{broken')

  await page.evaluate(key => {
    const original = Storage.prototype.setItem
    Storage.prototype.setItem = function setItem(blockedKey, value) {
      if (blockedKey === key) throw new DOMException('blocked', 'SecurityError')
      return original.call(this, blockedKey, value)
    }
  }, STORAGE_KEY)
  await page.getByLabel('笔记内容').fill('写入失败也不能丢失')
  await page.getByRole('button', { name: '确认保存' }).click()
  await expect(page.getByRole('alert')).toContainText('草稿仍保留')
  await expect(page.getByLabel('笔记内容')).toHaveValue('写入失败也不能丢失')
})
