import { readFile } from 'node:fs/promises'
import {
  answerCurrent,
  chooseMaterialFile,
  expect,
  expectNoHorizontalScroll,
  longMarkdown,
  materialItem,
  mockModel,
  saveModelSettings,
  test,
} from './support.js'

const DOC = '力学讲义.md'
const DAY_MS = 24 * 60 * 60 * 1000

test('导入 Markdown → 生成题卡 → 做完一组 → 进度、错题、刷新后都在', async ({ page }) => {
  const model = await mockModel(page)
  await saveModelSettings(page)

  // 材料页：空状态说明支持的类型
  await page.getByRole('link', { name: '材料' }).click()
  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()
  await expect(page.locator('.sa-empty')).toContainText('扫描版 PDF 和图片暂不支持')
  await expect(page.locator('#materials-file')).toHaveAttribute('accept', /\.txt,\.md,\.pdf,\.docx/)

  await chooseMaterialFile(page, {
    name: DOC,
    mimeType: 'text/markdown',
    buffer: Buffer.from(longMarkdown(), 'utf8'),
  })
  await expect(page.getByText(`已导入「${DOC}」，共 6 个片段。`)).toBeVisible()

  // 导入后自动生成：三个窗口各出 3 题
  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')
  await expect(item.locator('.materials-status')).toHaveText('已全部出题')
  await expect(item.locator('.materials-meta')).toContainText('6 个片段')
  expect(model.requests).toHaveLength(3)
  await expectNoHorizontalScroll(page)

  // 今日页出现可练的题
  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.getByRole('heading', { name: '开始今天的学习' })).toBeVisible()
  await expect(page.locator('.today-action-summary')).toHaveText('9 张新题')
  await expect(page.locator('.today-deck-name')).toHaveText([DOC])
  await expectNoHorizontalScroll(page)

  // "这一组 N 题"和引擎实际给的一致：5 题时 5 题，10 题时只有 9 张可练
  await expect(page.locator('.today-action-meta')).toHaveText('这一组 5 题，约 3 分钟')
  await page.getByRole('button', { name: '10 题' }).click()
  await expect(page.locator('.today-action-meta')).toHaveText('这一组 9 题，约 6 分钟')
  await page.getByRole('button', { name: '5 题' }).click()
  await expect(page.locator('.today-action-meta')).toHaveText('这一组 5 题，约 3 分钟')

  // 做一组 5 题：第一题答错，最后再做一遍
  await page.getByRole('link', { name: '开始学习' }).click()
  await expect(page).toHaveURL(/\/practice\?count=5$/)
  await expect(page.locator('.sa-header')).toHaveCount(0)
  await expect(page.getByRole('navigation', { name: '底部导航' })).toHaveCount(0)
  await expect(page.locator('.practice-count')).toContainText('1 / 5')

  const wrongQuestion = await page.locator('.practice-question').textContent()
  await answerCurrent(page, { correct: false })
  await expect(page.locator('.practice-verdict')).toContainText('这题会在本组最后再出现一次')
  await expectNoHorizontalScroll(page)
  await page.getByRole('button', { name: '下一题' }).click()
  for (let index = 2; index <= 5; index += 1) {
    await expect(page.locator('.practice-count')).toContainText(`${index} / 6`)
    await answerCurrent(page, { correct: true })
    await page.getByRole('button', { name: '下一题' }).click()
  }
  await expect(page.locator('.practice-kind')).toHaveText('再做一遍')
  await expect(page.locator('.practice-question')).toHaveText(wrongQuestion)
  await answerCurrent(page, { correct: true })
  await page.getByRole('button', { name: '查看结果' }).click()

  await expect(page.getByRole('heading', { name: '这一组做完了' })).toBeVisible()
  await expect(page.locator('.practice-done-score')).toHaveText('做了 5 题，答对 4 题')
  await expect(page.locator('.practice-done-retry')).toHaveText('再做一遍 1 题，答对 1 题')
  await expect(page.locator('.practice-done-progress')).toContainText('已答 5 / 10 题')
  await expect(page.locator('.practice-done')).not.toContainText('同步')
  await page.getByRole('link', { name: '回到今日' }).click()

  await expect(page.locator('.today-progress-value')).toHaveText('5 / 10 题')
  await expect(page.locator('.today-progress-note')).toContainText('答对 4 题')
  await expect(page.locator('.today-deck-counts')).toHaveText('新题 4 · 待复习 0 · 已掌握 0')

  // 刷新后材料、题卡和进度都还在（IndexedDB）
  await page.reload()
  await expect(page.locator('.today-progress-value')).toHaveText('5 / 10 题')
  await expect(page.locator('.today-streak')).toHaveText('连续学习 1 天')
  await page.getByRole('link', { name: '材料' }).click()
  await expect(materialItem(page, DOC).locator('.materials-counts')).toHaveText('新题 4 · 待复习 0 · 已掌握 0')

  // 答错的题出现在错题页
  await page.getByRole('link', { name: '错题' }).click()
  const group = page.locator('.mistakes-group')
  await expect(group).toHaveCount(1)
  await expect(group.locator('.mistakes-group-name')).toHaveText(DOC)
  const mistake = group.locator('.mistakes-item')
  await expect(mistake).toHaveCount(1)
  await expect(mistake.locator('.mistakes-question')).toHaveText(wrongQuestion)
  await expect(mistake.locator('.mistakes-answer')).toContainText(/正确答案\s*[A-D]\. 正确选项 \d+/)
  await expect(mistake.locator('.mistakes-explanation')).toContainText('的解析')
  await expect(mistake.locator('.mistakes-meta')).toContainText('答错 1 次')
  const source = mistake.locator('.mistakes-source')
  await expect(source).not.toHaveAttribute('open', '')
  await expect(source.locator('blockquote')).toBeHidden()
  await source.locator('summary').click()
  await expect(source.locator('blockquote')).toContainText('惯性')
  await expectNoHorizontalScroll(page)

  // 第二天：昨天做过的 5 题都到期（新题答对后隔 1 天复习），答错的那题排在最前；
  // 答对后它从错题页消失
  await page.clock.setFixedTime(new Date(Date.now() + DAY_MS))
  await page.goto('/today')
  await expect(page.locator('.today-action-summary')).toHaveText('5 张到期复习 · 4 张新题')
  await page.getByRole('link', { name: '开始学习' }).click()
  await expect(page.locator('.practice-kind')).toHaveText('复习')
  await expect(page.locator('.practice-question')).toHaveText(wrongQuestion)
  await answerCurrent(page, { correct: true })
  await page.getByRole('link', { name: /关闭练习/ }).click()
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  await page.getByRole('link', { name: '错题' }).click()
  await expect(page.getByRole('heading', { name: '目前没有错题' })).toBeVisible()
})

test('模型服务返回 401 时显示可读的原因，改好后可以重试', async ({ page }) => {
  const model = await mockModel(page, { failure: { status: 401, message: 'Authentication Fails' } })
  await saveModelSettings(page, { apiKey: 'sk-wrong-key' })
  await page.goto('/documents')

  await chooseMaterialFile(page, {
    name: DOC,
    mimeType: 'text/markdown',
    buffer: Buffer.from(longMarkdown(), 'utf8'),
  })
  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-status')).toHaveText('生成失败')
  await expect(item.locator('.materials-error')).toHaveText('API Key 无效，请到“设置”里检查')
  await expect(item.locator('.materials-counts')).toHaveText('还没有题卡')

  // 今日页同样说明原因，并给出重试
  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.getByRole('heading', { name: '题卡没有生成成功' })).toBeVisible()
  await expect(page.locator('.today-error-text')).toHaveText('API Key 无效，请到“设置”里检查')

  // 改好之后在材料页重试
  model.failure = null
  await page.getByRole('link', { name: '材料' }).click()
  await item.getByRole('button', { name: `重试生成：${DOC}` }).click()
  await expect(item.locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')
  await expect(item.locator('.materials-error')).toHaveCount(0)
  await expect(item.getByRole('link', { name: `练这份：${DOC}` })).toHaveAttribute(
    'href',
    `/practice?document=${encodeURIComponent(DOC)}&count=5`,
  )
})

test('没填 API Key 时导入：材料先存下，说明原因；填好后重试就能生成', async ({ page }) => {
  const model = await mockModel(page)
  await page.goto('/documents')
  await chooseMaterialFile(page, { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(longMarkdown(), 'utf8') })
  await expect(page.locator('.sa-message-info')).toHaveText(
    `已导入「${DOC}」，共 6 个片段。还没有填写 API Key，题卡暂时生成不了；填好后点这份材料的"重试生成"。`,
  )
  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-status')).toHaveText('生成失败')
  await expect(item.locator('.materials-error')).toHaveText('还没有填写模型的 API Key，请到“设置”里填写')
  expect(model.requests).toHaveLength(0)

  await page.locator('.sa-key-notice').getByRole('link', { name: '去设置' }).click()
  await saveModelSettings(page)
  await page.getByRole('link', { name: '材料' }).click()
  await item.getByRole('button', { name: `重试生成：${DOC}` }).click()
  await expect(item.locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')
})

test('删除材料前确认，删除后今日页不再列出它；同名再导入前确认替换', async ({ page }) => {
  const model = await mockModel(page)
  await saveModelSettings(page)
  await page.goto('/documents')
  const markdown = { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(longMarkdown(), 'utf8') }
  await chooseMaterialFile(page, markdown)
  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')

  // 先练一题，原来的材料就有了复习进度
  await item.getByRole('link', { name: `练这份：${DOC}` }).click()
  await answerCurrent(page, { correct: true })
  await page.getByRole('link', { name: /关闭练习/ }).click()
  await page.getByRole('link', { name: '材料', exact: true }).click()
  await expect(item.locator('.materials-counts')).toHaveText('新题 8 · 待复习 0 · 已掌握 0')

  // 同名文件再次导入：引擎回 409，界面用引擎给的信息说明会替换什么；取消时什么都不变
  await chooseMaterialFile(page, { ...markdown, buffer: Buffer.from(longMarkdown('热学'), 'utf8') })
  const replace = page.getByRole('dialog', { name: `替换「${DOC}」？` })
  await expect(replace).toContainText('已经有一份同名的材料（6 个片段，')
  await expect(replace.locator('.materials-replace-warning')).toHaveText('原来的题卡和复习进度不保留。')
  await expect(page.locator('.materials-import-button')).toBeDisabled()
  await replace.getByRole('button', { name: '取消' }).click()
  await expect(replace).toBeHidden()
  await expect(page.locator('.sa-message-info')).toHaveText(`没有导入「${DOC}」，原来的材料保持不变。`)
  await expect(page.locator('.materials-item')).toHaveCount(1)
  await expect(item.locator('.materials-counts')).toHaveText('新题 8 · 待复习 0 · 已掌握 0')

  // 确认后替换：旧题卡和进度作废，按新内容重新出题
  const requestsBefore = model.requests.length
  await chooseMaterialFile(page, { ...markdown, buffer: Buffer.from(longMarkdown('热学'), 'utf8') })
  await replace.getByRole('button', { name: '替换' }).click()
  await expect(page.getByText(`已导入「${DOC}」，共 6 个片段。`)).toBeVisible()
  await expect(page.locator('.materials-item')).toHaveCount(1)
  await expect(item.locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')
  expect(model.requests.slice(requestsBefore).map(request => request.body.messages.at(-1).content).join('')).toContain('热学')

  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.locator('.today-deck-name')).toHaveText([DOC])

  // 删除：确认框说明会一起删除题卡和复习进度；先取消一次
  await page.getByRole('link', { name: '材料' }).click()
  await item.getByRole('button', { name: `删除：${DOC}` }).click()
  const dialog = page.getByRole('dialog', { name: `删除「${DOC}」？` })
  await expect(dialog).toContainText('题卡和复习进度会一起删除')
  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(page.locator('.materials-item')).toHaveCount(1)

  await item.getByRole('button', { name: `删除：${DOC}` }).click()
  await dialog.getByRole('button', { name: '删除' }).click()
  await expect(page.getByText(`已删除「${DOC}」和它的题卡、复习进度。`)).toBeVisible()
  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()

  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.getByRole('heading', { name: '还没有学习材料' })).toBeVisible()
  await expect(page.locator('.today-deck')).toHaveCount(0)
  await page.reload()
  await expect(page.getByRole('heading', { name: '还没有学习材料' })).toBeVisible()
})

test('导出备份 → 删除材料 → 导入备份后恢复；备份里没有 API Key', async ({ page }) => {
  const apiKey = 'sk-secret-backup-key-123'
  await mockModel(page)
  await saveModelSettings(page, { apiKey })
  await page.goto('/documents')
  await chooseMaterialFile(page, { name: DOC, mimeType: 'text/markdown', buffer: Buffer.from(longMarkdown(), 'utf8') })
  const item = materialItem(page, DOC)
  await expect(item.locator('.materials-counts')).toHaveText('新题 9 · 待复习 0 · 已掌握 0')

  // 先做一题，确认进度也在备份里
  await item.getByRole('link', { name: `练这份：${DOC}` }).click()
  await answerCurrent(page, { correct: true })
  await page.getByRole('link', { name: /关闭练习/ }).click()
  await expect(page.locator('.today-progress-value')).toHaveText('1 / 10 题')

  await page.getByRole('link', { name: '设置' }).click()
  await expect(page.getByText('备份包含全部材料、题卡和复习进度，不包含 API Key')).toBeVisible()
  const downloadPromise = page.waitForEvent('download')
  await page.getByRole('button', { name: '导出备份' }).click()
  const download = await downloadPromise
  expect(download.suggestedFilename()).toMatch(/^studyloop-backup-\d{4}-\d{2}-\d{2}\.json$/)
  await expect(page.getByText(`已下载 ${download.suggestedFilename()}。`)).toBeVisible()
  const backupText = await readFile(await download.path(), 'utf8')
  expect(backupText).not.toContain(apiKey)
  expect(backupText).not.toContain('api_key')
  const backup = JSON.parse(backupText)
  expect(backup.materials.map(material => material.document_id)).toEqual([DOC])
  expect(backup.cards).toHaveLength(9)

  // 删除材料
  await page.getByRole('link', { name: '材料' }).click()
  await item.getByRole('button', { name: `删除：${DOC}` }).click()
  await page.getByRole('dialog').getByRole('button', { name: '删除' }).click()
  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()

  // 格式不对的备份：提示且不改动现有数据
  await page.getByRole('link', { name: '设置' }).click()
  const backupInput = page.locator('input[type="file"][accept*="json"]')
  await backupInput.setInputFiles({ name: 'broken.json', mimeType: 'application/json', buffer: Buffer.from('{"hello":1}') })
  const confirm = page.getByRole('dialog', { name: '导入备份？' })
  await expect(confirm).toContainText('会替换手机上现有的全部材料和进度')
  await confirm.getByRole('button', { name: '导入并替换' }).click()
  await expect(page.locator('.sa-message-error')).toContainText('导入失败')

  // 导入刚才导出的备份
  await backupInput.setInputFiles({ name: download.suggestedFilename(), mimeType: 'application/json', buffer: Buffer.from(backupText) })
  await expect(confirm).toContainText(download.suggestedFilename())
  await confirm.getByRole('button', { name: '导入并替换' }).click()
  await expect(page.getByText('已恢复 1 份材料、9 张题卡。')).toBeVisible()
  // API Key 不受导入影响
  await expect(page.getByLabel('API Key', { exact: true })).toHaveValue(apiKey)

  await page.getByRole('link', { name: '材料' }).click()
  await expect(item.locator('.materials-counts')).toHaveText('新题 8 · 待复习 0 · 已掌握 0')
  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.locator('.today-progress-value')).toHaveText('1 / 10 题')
  await expect(page.locator('.today-deck-name')).toHaveText([DOC])
})
