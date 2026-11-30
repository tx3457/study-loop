import {
  answerCurrent,
  chooseMaterialFile,
  expect,
  expectNoHorizontalScroll,
  materialItem,
  minimalDocx,
  mockModel,
  printPdf,
  saveModelSettings,
  test,
} from './support.js'

const PAGE_ONE = '第一页讲牛顿第一定律：物体在不受外力作用时保持静止或匀速直线运动状态，这一性质叫做惯性。'
const PAGE_TWO = '第二页讲牛顿第二定律：物体加速度的大小跟作用力成正比，跟物体的质量成反比。'

// 每页约 1000 字，切成两个片段：第 1 页和第 2 页各是一个出题窗口。
function twoPageHtml() {
  const page = (text, last) => `<section style="${last ? '' : 'break-after: page;'}"><p>${text.repeat(10)}</p><p>${text.repeat(10)}</p></section>`
  return `<!doctype html><html lang="zh-CN"><body style="font-size:12px;line-height:1.5">${page(PAGE_ONE, false)}${page(PAGE_TWO, true)}</body></html>`
}

test('导入 .docx 和文字版 PDF：表格文字也取到，PDF 的题卡带页码、页脚页码被去掉', async ({ page, context }) => {
  const model = await mockModel(page)
  await saveModelSettings(page)
  await page.goto('/documents')

  // .docx：段落和表格都进了出题用的原文
  await chooseMaterialFile(page, {
    name: '热学讲义.docx',
    mimeType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    buffer: minimalDocx(),
  })
  await expect(page.getByText(/已导入「热学讲义\.docx」，共 \d+ 个片段。/)).toBeVisible()
  await expect(materialItem(page, '热学讲义.docx').locator('.materials-counts')).toContainText('新题')
  const docxPrompts = model.requests.map(request => request.body.messages.at(-1).content).join('\n')
  expect(docxPrompts).toContain('温度是表示物体冷热程度的物理量')
  expect(docxPrompts).toContain('物理量 | 单位\n热量 | 焦耳')

  // 文字版 PDF：每页一段并带页码；页脚的 "Page n of N" 不进入原文
  const requestsBefore = model.requests.length
  const pdf = await printPdf(context, twoPageHtml(), { footer: true })
  await chooseMaterialFile(page, { name: '力学讲义.pdf', mimeType: 'application/pdf', buffer: pdf })
  await expect(page.getByText(/已导入「力学讲义\.pdf」，共 \d+ 个片段。/)).toBeVisible()
  const pdfItem = materialItem(page, '力学讲义.pdf')
  await expect(pdfItem.locator('.materials-counts')).toContainText('新题')
  const pdfPrompts = model.requests.slice(requestsBefore).map(request => request.body.messages.at(-1).content)
  expect(pdfPrompts.join('\n')).toContain('物体在不受外力作用时保持静止')
  expect(pdfPrompts.join('\n')).toContain('跟物体的质量成反比')
  expect(pdfPrompts.join('\n')).not.toMatch(/Page \d of 2/)
  await expectNoHorizontalScroll(page)

  // 练这份 PDF：原文依据标出页码
  await pdfItem.getByRole('link', { name: '练这份：力学讲义.pdf' }).click()
  await answerCurrent(page, { correct: true })
  const source = page.locator('.practice-source')
  await source.locator('summary').click()
  await expect(source.locator('.practice-source-page')).toHaveText('第 1 页')
  await expectNoHorizontalScroll(page)
  // 后面的题来自第 2 页
  let sawPageTwo = false
  for (let step = 0; step < 4 && !sawPageTwo; step += 1) {
    await page.getByRole('button', { name: /下一题|查看结果/ }).click()
    if (await page.getByRole('heading', { name: '这一组做完了' }).isVisible()) break
    await answerCurrent(page, { correct: true })
    await page.locator('.practice-source summary').click()
    sawPageTwo = (await page.locator('.practice-source-page').textContent()) === '第 2 页'
  }
  expect(sawPageTwo).toBe(true)
})

test('扫描版 PDF、不支持的类型、非 UTF-8 文本给出对应提示，不留下材料', async ({ page, context }) => {
  const model = await mockModel(page)
  await saveModelSettings(page)
  await page.goto('/documents')

  const scanned = await printPdf(
    context,
    '<!doctype html><body><div style="width:320px;height:420px;background:#8a8a8a"></div></body>',
  )
  await chooseMaterialFile(page, { name: '扫描件.pdf', mimeType: 'application/pdf', buffer: scanned })
  await expect(page.locator('.sa-message-error')).toHaveText(
    '没有导入「扫描件.pdf」：这份 PDF 是扫描件，里面没有可以读取的文字。',
  )

  await chooseMaterialFile(page, { name: '照片.png', mimeType: 'image/png', buffer: Buffer.from([0x89, 0x50, 0x4e, 0x47]) })
  await expect(page.locator('.sa-message-error')).toContainText('不支持这种文件。可以导入 .txt、.md、.pdf（文字版）和 .docx 文件。')

  // "中文" 的 GBK 编码
  await chooseMaterialFile(page, { name: '旧笔记.txt', mimeType: 'text/plain', buffer: Buffer.from([0xd6, 0xd0, 0xce, 0xc4]) })
  await expect(page.locator('.sa-message-error')).toContainText('文件编码不是 UTF-8')

  await chooseMaterialFile(page, { name: '坏文件.pdf', mimeType: 'application/pdf', buffer: Buffer.from('not a pdf at all') })
  await expect(page.locator('.sa-message-error')).toHaveText('没有导入「坏文件.pdf」：这份 PDF 打不开，可能已损坏。')

  await expect(page.getByRole('heading', { name: '还没有材料' })).toBeVisible()
  expect(model.requests.filter(request => !request.body.messages[0].content.includes('连接测试'))).toHaveLength(0)
})

test('解析期间显示"正在读取…"，不能重复提交', async ({ page, context }) => {
  await mockModel(page)
  await saveModelSettings(page)
  await page.goto('/documents')

  // 让读取 PDF 的模块晚一点返回，留出观察"正在读取…"的时间。
  let releaseReader
  const readerHeld = new Promise(resolve => { releaseReader = resolve })
  await page.route('**/src/standalone/import/pdfReader.js*', async route => {
    await readerHeld
    await route.continue()
  })

  const pdf = await printPdf(context, twoPageHtml())
  await chooseMaterialFile(page, { name: '慢慢读.pdf', mimeType: 'application/pdf', buffer: pdf })
  const button = page.getByRole('button', { name: '正在读取…' })
  await expect(button).toBeDisabled()
  await expect(page.locator('#materials-file')).toBeDisabled()
  releaseReader()
  await expect(page.getByText(/已导入「慢慢读\.pdf」/)).toBeVisible()
  await expect(page.getByRole('button', { name: '导入材料' })).toBeEnabled()
})
