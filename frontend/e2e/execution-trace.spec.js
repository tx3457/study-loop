import { expect, test } from '@playwright/test'

const BASE_RESPONSE = {
  response_schema_version: 2,
  plan: [],
  steps: [{ round_index: 0, tool_name: 'finalize', tool_args: {}, observation_preview: '' }],
  final_answer: '已完成学习计划总结。',
  rounds_used: 1,
  truncated: false,
  tools_called: ['finalize'],
  awaiting_user_input: false,
  user_question: null,
  conversation_id: null,
  finalize_reason: 'done',
  citations: [],
  invalid_citation_ids: [],
  invalid_citation_count: 0,
  abstained: false,
  grounding_status: 'not_requested',
  grounding_required: false,
  grounding_document_id: null,
}

async function mockBaseRoutes(page) {
  await page.route('**/api/documents', route => route.fulfill({ status: 200, json: { documents: [] } }))
  await page.route('**/api/knowledge-bases/capabilities', route => route.fulfill({ status: 200, json: { enabled: false, available: false } }))
}

test('hidden by default when response has no trace header and makes no trace requests', async ({ page }) => {
  await mockBaseRoutes(page)
  let traceRequests = 0
  await page.route('**/api/audit/execution/**', route => {
    traceRequests += 1
    return route.fulfill({ status: 404, json: { detail: 'not found' } })
  })
  await page.route('**/api/agent/autonomous', route => route.fulfill({
    status: 200,
    json: BASE_RESPONSE,
  }))

  await page.goto('/autonomous')
  await page.getByLabel('你的学习目标').fill('帮我总结重点')
  await page.getByRole('button', { name: '开始执行' }).click()

  await expect(page.getByText('已完成学习计划总结。')).toBeVisible()
  await expect(page.getByText('开发者执行详情')).toHaveCount(0)
  expect(traceRequests).toBe(0)
})

test('loads developer execution trace on demand only when expanded without touching recovery storage', async ({ page }) => {
  await mockBaseRoutes(page)
  const traceId = 'trc_0123456789abcdef0123456789abcdef'
  let traceRequests = 0

  await page.route('**/api/agent/autonomous', route => route.fulfill({
    status: 200,
    headers: { 'X-StudyLoop-Trace-ID': traceId },
    json: BASE_RESPONSE,
  }))
  await page.route(`**/api/audit/execution/${traceId}`, route => {
    traceRequests += 1
    return route.fulfill({
      status: 200,
      json: {
        trace_id: traceId,
        endpoint: 'autonomous',
        status: 'ok',
        http_status: 200,
        started_at: '2026-12-18T00:00:00Z',
        wall_time_ms: 140.5,
        tool_time_sum_ms: 210.0,
        has_parallel_steps: true,
        model_usage: {
          calls: 2,
          calls_without_usage: 2,
          usage_status: 'unknown',
          prompt_tokens: null,
          completion_tokens: null,
          chat_tokens: null,
          embedding_tokens: null,
        },
        model_attempts: [{ kind: 'chat', status: 'timeout', start_offset_ms: 1, duration_ms: 5 }],
        steps: [
          {
            tool_name: 'search_document',
            status: 'ok',
            retries: 1,
            duration_ms: 105.0,
            start_offset_ms: 10.0,
            end_offset_ms: 115.0,
            parallel: true,
          },
        ],
        steps_truncated: false,
      },
    })
  })

  await page.goto('/autonomous')
  await page.getByLabel('你的学习目标').fill('帮我总结重点')
  await page.getByRole('button', { name: '开始执行' }).click()

  const summary = page.getByText('开发者执行详情')
  await expect(summary).toBeVisible()
  expect(traceRequests).toBe(0)

  await summary.click()
  await expect(page.getByText('140.5 ms', { exact: true })).toBeVisible()
  await expect(page.getByText('未知（未上报）')).toBeVisible()
  await expect(page.getByText('search_document')).toBeVisible()
  await expect(page.getByText('超时')).toBeVisible()
  await expect(page.getByText('重试 1 次')).toBeVisible()
  await expect(page.getByText('并行', { exact: true })).toBeVisible()
  expect(traceRequests).toBe(1)

  const recoveryRaw = await page.evaluate(() => sessionStorage.getItem('study-loop.autonomous.recovery.v3'))
  expect(recoveryRaw).toBeNull()
})
