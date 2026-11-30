import { defineConfig, devices } from '@playwright/test'

// 不依赖服务器的独立版本：开发服务器只提供网页，数据在浏览器的 IndexedDB 里，
// 模型服务由各用例拦截 **/chat/completions 模拟。
const isCI = Boolean(process.env.CI)
const executablePath = process.env.PLAYWRIGHT_EXECUTABLE_PATH
const PORT = 4183

export default defineConfig({
  testDir: './e2e-standalone',
  fullyParallel: true,
  forbidOnly: isCI,
  retries: isCI ? 1 : 0,
  workers: isCI ? 1 : undefined,
  timeout: 60_000,
  expect: {
    timeout: 10_000,
  },
  outputDir: '../output/playwright/standalone-results',
  reporter: isCI
    ? [
        ['line'],
        ['html', { outputFolder: '../output/playwright/standalone-report', open: 'never' }],
      ]
    : 'list',
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    viewport: { width: 390, height: 844 },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        viewport: { width: 390, height: 844 },
        launchOptions: executablePath ? { executablePath } : undefined,
      },
    },
  ],
  webServer: {
    command: `npm run dev:standalone -- --configLoader runner --host 127.0.0.1 --port ${PORT} --strictPort`,
    url: `http://127.0.0.1:${PORT}`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
})
