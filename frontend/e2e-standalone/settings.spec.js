import {
  MODEL_BASE_URL,
  MODEL_NAME,
  expect,
  expectNoHorizontalScroll,
  mockModel,
  test,
} from './support.js'

test('首次打开：没有 API Key 时引导去设置，保存后引导消失', async ({ page }) => {
  const model = await mockModel(page)
  await page.goto('/')

  await expect(page).toHaveURL(/\/today$/)
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  const notice = page.locator('.sa-key-notice')
  await expect(notice).toContainText('还没有填写模型的 API Key，生成题卡前需要先填写')
  await expect(page.getByRole('heading', { name: '还没有学习材料' })).toBeVisible()
  await expect(page.getByText('导入一份讲义、教材或笔记')).toBeVisible()

  // 底部四个标签都指向存在的页面。
  const tabs = page.getByRole('navigation', { name: '底部导航' }).getByRole('link')
  await expect(tabs).toHaveText(['今日', '材料', '错题', '设置'])
  await expectNoHorizontalScroll(page)

  // 没有材料时"去添加材料"进入材料页。
  await page.getByRole('link', { name: '去添加材料' }).click()
  await expect(page).toHaveURL(/\/documents$/)
  await expect(page.getByRole('heading', { name: '材料', level: 1 })).toBeVisible()

  await notice.getByRole('link', { name: '去设置' }).click()
  await expect(page).toHaveURL(/\/settings$/)
  // 已经在设置页：提示还在，但不再给"去设置"的链接。
  await expect(notice).toBeVisible()
  await expect(notice.getByRole('link')).toHaveCount(0)
  await expect(page.getByText('API Key 只保存在这台手机上')).toBeVisible()
  await expect(page.getByText(/StudyLoop 版本 \d+\.\d+\.\d+/)).toBeVisible()
  await expectNoHorizontalScroll(page)

  const keyInput = page.getByLabel('API Key', { exact: true })
  await expect(keyInput).toHaveAttribute('type', 'password')
  await keyInput.fill('sk-first-key')
  await page.getByRole('button', { name: '显示 API Key' }).click()
  await expect(keyInput).toHaveAttribute('type', 'text')
  await page.getByRole('button', { name: '隐藏 API Key' }).click()
  await expect(keyInput).toHaveAttribute('type', 'password')

  // 地址不合法、或者不是 https 时给出说明，引导不消失。
  await page.getByLabel('接口地址').fill('not a url')
  await page.getByRole('button', { name: '保存', exact: true }).first().click()
  await expect(page.locator('.sa-message-error')).toContainText('https://')
  await page.getByLabel('接口地址').fill('http://llm.example.com/v1')
  await page.getByRole('button', { name: '保存', exact: true }).first().click()
  await expect(page.locator('.sa-message-error')).toContainText('https://')
  await expect(notice).toBeVisible()

  await page.getByLabel('接口地址').fill(MODEL_BASE_URL)
  await page.getByLabel('模型名').fill(MODEL_NAME)
  await page.getByRole('button', { name: '保存', exact: true }).first().click()
  await expect(page.getByText('已保存。')).toBeVisible()
  await expect(notice).toHaveCount(0)

  // 测试连接：成功
  await page.getByRole('button', { name: '测试连接' }).click()
  await expect(page.getByText('连接成功。')).toBeVisible()
  expect(model.requests.at(-1).authorization).toBe('Bearer sk-first-key')
  expect(model.requests.at(-1).body.model).toBe(MODEL_NAME)

  // 测试连接：Key 无效
  model.failure = { status: 401, message: 'Authentication Fails' }
  await page.getByRole('button', { name: '测试连接' }).click()
  await expect(page.getByText('连接失败：API Key 无效，请到“设置”里检查')).toBeVisible()

  // 改了表单再测试：先保存再测试。
  model.failure = null
  await page.getByLabel('API Key', { exact: true }).fill('sk-second-key')
  await page.getByRole('button', { name: '测试连接' }).click()
  await expect(page.getByText('已保存，连接成功。')).toBeVisible()
  expect(model.requests.at(-1).authorization).toBe('Bearer sk-second-key')

  // 每日目标
  const goal = page.getByLabel('每天练几题')
  await expect(goal).toHaveValue('10')
  await goal.fill('0')
  await page.getByRole('button', { name: '保存', exact: true }).nth(1).click()
  await expect(page.getByText('每日目标必须是 1 到 200 之间的整数')).toBeVisible()
  await goal.fill('12')
  await page.getByRole('button', { name: '保存', exact: true }).nth(1).click()
  await expect(page.getByText('已保存，每天 12 题。')).toBeVisible()

  // 刷新后设置还在，引导不再出现。
  await page.reload()
  await expect(page.getByLabel('API Key', { exact: true })).toHaveValue('sk-second-key')
  await expect(page.getByLabel('每天练几题')).toHaveValue('12')
  await page.getByRole('link', { name: '今日' }).click()
  await expect(page.getByRole('heading', { name: '今日', level: 1 })).toBeVisible()
  await expect(page.locator('.sa-key-notice')).toHaveCount(0)

  // 独立版本不注册 Service Worker。
  const registrations = await page.evaluate(async () => (
    'serviceWorker' in navigator ? (await navigator.serviceWorker.getRegistrations()).length : 0
  ))
  expect(registrations).toBe(0)
})

test('未知地址回到今日页', async ({ page }) => {
  await page.goto('/learning-path')
  await expect(page).toHaveURL(/\/today$/)
  await page.goto('/mistakes')
  await expect(page.getByRole('heading', { name: '错题', level: 1 })).toBeVisible()
  await expect(page.getByText('这些题会在到期时回到练习里，答对后从这里消失。')).toBeVisible()
  await expect(page.getByRole('heading', { name: '目前没有错题' })).toBeVisible()
  await expectNoHorizontalScroll(page)
})
