import { defineConfig, devices } from '@playwright/test'

const baseURL = process.env.STUDYLOOP_E2E_URL || ''
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(baseURL) || !process.env.STUDYLOOP_RESTART_DIR || !process.env.STUDYLOOP_AUTH_TOKEN) {
  throw new Error('Run with python scripts/run_learning_flow.py')
}
const executablePath = process.env.PLAYWRIGHT_EXECUTABLE_PATH

export default defineConfig({
  testDir: './e2e-real',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 120_000,
  expect: {
    timeout: 15_000,
  },
  outputDir: '../output/playwright/learning-flow/test-results',
  reporter: 'list',
  use: {
    baseURL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: executablePath ? { executablePath } : undefined,
      },
    },
  ],
})
