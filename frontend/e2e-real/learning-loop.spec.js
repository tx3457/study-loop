import fs from 'node:fs/promises'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { expect, test } from '@playwright/test'

const AUTH_TOKEN = (process.env.STUDYLOOP_AUTH_TOKEN || '').trim()
const RESTART_DIR = (process.env.STUDYLOOP_RESTART_DIR || '').trim()
const EXPECTED_GAP = 'RRF 融合权重与倒数排名'
const WRONG_OPTION_PREFIX = 'BM25 ignores term frequency'
const CORRECT_OPTION_PREFIX = 'Reciprocal Rank Fusion combines'

function authHeaders() {
  return AUTH_TOKEN ? { Authorization: `Bearer ${AUTH_TOKEN}` } : {}
}

/**
 * Build a minimal, valid single-page PDF 1.4 buffer in memory with enough
 * English technical content for PyPDFLoader's text extraction path.
 */
function buildSyntheticPdf(lines) {
  const escaped = lines.map(line =>
    line.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)')
  )
  const stream = [
    'BT',
    '/F1 12 Tf',
    '72 720 Td',
    '16 TL',
    ...escaped.map(line => `(${line}) Tj T*`),
    'ET',
  ].join('\n')

  const objects = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n',
    `4 0 obj\n<< /Length ${Buffer.byteLength(stream, 'latin1')} >>\nstream\n${stream}\nendstream\nendobj\n`,
    '5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n',
  ]

  let body = '%PDF-1.4\n'
  const offsets = [0]
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(body, 'latin1'))
    body += obj
  }
  const xrefOffset = Buffer.byteLength(body, 'latin1')
  const xrefRows = ['0000000000 65535 f \n']
  for (let i = 1; i < offsets.length; i += 1) {
    xrefRows.push(`${String(offsets[i]).padStart(10, '0')} 00000 n \n`)
  }
  const trailer = `xref\n0 ${objects.length + 1}\n${xrefRows.join('')}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`
  return Buffer.from(body + trailer, 'latin1')
}

async function triggerBackendRestart(page) {
  const requestFile = path.join(RESTART_DIR, 'request')
  const readyFile = path.join(RESTART_DIR, 'ready')
  await fs.mkdir(RESTART_DIR, { recursive: true })
  await fs.rm(readyFile, { force: true })
  await fs.writeFile(requestFile, `${Date.now()}\n`, 'utf8')

  const deadline = Date.now() + 60_000
  let ready = false
  while (Date.now() < deadline) {
    try {
      await fs.access(readyFile)
      ready = true
      break
    } catch {
      await page.waitForTimeout(250)
    }
  }
  expect(ready, `Timed out waiting for restart ready file: ${readyFile}`).toBe(true)

  const healthDeadline = Date.now() + 15_000
  let healthy = false
  while (Date.now() < healthDeadline) {
    try {
      const res = await page.request.get('/api/health/ready')
      if (res.ok()) {
        healthy = true
        break
      }
    } catch {
      // Backend may still be binding the socket.
    }
    await page.waitForTimeout(250)
  }
  expect(healthy, 'Backend did not become ready after restart').toBe(true)
}

async function fetchStats(page) {
  const res = await page.request.get('/api/__e2e__/stats', { headers: authHeaders() })
  expect(res.ok()).toBe(true)
  return res.json()
}

test('full learning loop persists across restart and clears resolved weakness', async ({ page }) => {
  await page.addInitScript(token => {
    window.localStorage.setItem('studyloop.auth.token', token)
  }, AUTH_TOKEN)

  const docName = `rag-loop-${randomUUID().slice(0, 8)}.pdf`
  const pdfBuffer = buildSyntheticPdf([
    'Hybrid Retrieval and Adaptive Study Systems',
    'Dense vector retrieval maps document chunks into continuous embedding spaces for semantic recall.',
    'BM25 scores exact lexical matches using term frequency saturation and inverse document frequency.',
    'Reciprocal Rank Fusion combines dense and sparse rankings with score 1 / (k + rank) where k is 60.',
    'Spaced repetition schedules review intervals using SM-2 easiness factor updates after each recall.',
    'Structured grading records concrete knowledge gaps so wrong-question repractice can resolve them.',
  ])

  // 1. Upload synthetic PDF via Documents page and verify indexing/list.
  await page.goto('/documents')
  await expect(page.getByRole('heading', { name: '文档管理' })).toBeVisible()
  await page.locator('input[type="file"]').setInputFiles({
    name: docName,
    mimeType: 'application/pdf',
    buffer: pdfBuffer,
  })
  await expect(page.locator('.doc-card .card-name', { hasText: docName })).toBeVisible()

  const docsRes = await page.request.get('/api/documents', { headers: authHeaders() })
  expect(docsRes.ok()).toBe(true)
  const docsBody = await docsRes.json()
  expect(docsBody.documents).toContain(docName)

  // 2. Generate Learning Path and launch Stage 1 Quiz.
  await page.goto('/learning-path')
  const docSelect = page.getByRole('combobox', { name: '学习文档' })
  await docSelect.selectOption(docName)
  await page.getByRole('button', { name: '生成学习路径' }).click()

  const stage1Btn = page.getByRole('button', { name: /练习阶段 1/ })
  await expect(stage1Btn).toBeVisible()
  const pathId = new URL(page.url()).searchParams.get('path_id')
  expect(pathId).toMatch(/^lp_[0-9a-f]{32}$/)
  await stage1Btn.click()

  // 3. Configure and start Stage 1 Quiz (3 choice questions).
  await expect(page).toHaveURL(/\/quiz\?/)
  await page.getByRole('group', { name: '题目数量' }).getByRole('button', { name: '3 题' }).click()
  await page.getByRole('group', { name: '题型' }).getByRole('button', { name: '选择题' }).click()
  await page.getByRole('button', { name: '开始答题' }).click()
  await expect(page.locator('.question-text')).toBeVisible()

  // Q1: intentionally answer WRONG; Q2 & Q3: answer CORRECT.
  for (let i = 0; i < 3; i += 1) {
    await expect(page.locator('.toolbar-progress')).toHaveText(`${i + 1} / 3`)
    const options = page.locator('.option-item')
    await expect(options).toHaveCount(4)
    if (i === 0) {
      await options.filter({ hasText: WRONG_OPTION_PREFIX }).first().click()
    } else {
      await options.first().click()
    }
    await page.getByRole('button', { name: '提交答案' }).click()
    await expect(page.locator('.feedback-box')).toContainText(i === 0 ? '✗ 错误' : '✓ 正确')
    await page.locator('.next-btn').click()
  }

  // Grade and generate learning report.
  await expect(page.locator('.quiz-results')).toBeVisible()
  await page.locator('.grade-btn').click()
  await expect(page.locator('.quiz-grading')).toBeVisible()
  await expect(page.locator('.gs-detail')).toContainText('2/3 正确')
  await expect(page.locator('.gi-gap')).toContainText(EXPECTED_GAP)

  await page.locator('.report-btn').click()
  await expect(page.locator('.quiz-report')).toBeVisible()

  const preRestartStats = await fetchStats(page)
  expect(preRestartStats.by_format.AIFeedback || 0).toBe(1)
  expect(preRestartStats.by_format._ReportCore || 0).toBe(1)
  expect(preRestartStats.embed_calls).toBeGreaterThan(0)

  // 4. Trigger backend restart via file handshake, then verify browser reload recovery.
  await triggerBackendRestart(page)

  await page.reload()
  await expect(page.locator('.quiz-report')).toBeVisible()
  await expect(page.locator('.report-title')).toHaveText('学习评估报告')

  const afterReloadStats = await fetchStats(page)
  expect(afterReloadStats.by_format.AIFeedback || 0).toBe(0)
  expect(afterReloadStats.by_format._ReportCore || 0).toBe(0)

  // Return to learning path (clears quiz recovery) and verify stage 1 completion persisted.
  await page.getByRole('button', { name: '返回学习路径，继续下一阶段' }).click()
  await expect(page).toHaveURL(new RegExp(`path_id=${pathId}`))
  await expect(page.locator('.lp-meta-row')).toContainText('已完成 1/3')
  await expect(page.getByRole('button', { name: /练习阶段 2/ })).toBeVisible()

  // 5. Verify mastery & wrong questions on Dashboard after restart, then repractice and answer right.
  await page.goto('/dashboard')
  await expect(page.getByRole('heading', { name: '学习报告' })).toBeVisible()
  await expect(page.locator('.weak-tag', { hasText: EXPECTED_GAP })).toBeVisible()

  const profileBeforeRes = await page.request.get('/api/user/default_user/profile', {
    headers: authHeaders(),
  })
  expect(profileBeforeRes.ok()).toBe(true)
  const profileBefore = await profileBeforeRes.json()
  const masteryBefore = profileBefore.topic_mastery[docName]
  expect(masteryBefore).toBeLessThan(1)
  expect(profileBefore.weak_points).toContain(EXPECTED_GAP)

  await page.getByRole('combobox', { name: '错题文档' }).selectOption(docName)
  await expect(page.locator('.wrong-item')).toHaveCount(1)
  await expect(page.locator('.wi-gap')).toContainText(EXPECTED_GAP)
  await page.getByRole('button', { name: '开始重练（1）' }).click()

  await expect(page).toHaveURL(/\/quiz/)
  await expect(page.locator('.toolbar-progress')).toHaveText('1 / 1')
  await page.locator('.option-item').filter({ hasText: CORRECT_OPTION_PREFIX }).first().click()
  await page.getByRole('button', { name: '提交答案' }).click()
  await expect(page.locator('.feedback-box')).toContainText('✓ 正确')
  await page.locator('.next-btn').click()
  await expect(page.locator('.quiz-results')).toBeVisible()
  await expect(page.locator('.score-number')).toHaveText('100')

  // Verify wrong question resolved and mastery updated after reload.
  await page.goto('/dashboard')
  await page.getByRole('combobox', { name: '错题文档' }).selectOption(docName)
  await expect(page.getByText('该文档暂无错题')).toBeVisible()

  const [wrongAfterRes, profileAfterRes] = await Promise.all([
    page.request.get(`/api/wrong-questions/${encodeURIComponent(docName)}`, {
      headers: authHeaders(),
    }),
    page.request.get('/api/user/default_user/profile', { headers: authHeaders() }),
  ])
  expect(wrongAfterRes.ok()).toBe(true)
  expect((await wrongAfterRes.json()).total).toBe(0)
  expect(profileAfterRes.ok()).toBe(true)
  const profileAfter = await profileAfterRes.json()
  expect(profileAfter.topic_mastery[docName]).toBeGreaterThan(masteryBefore)
  expect(profileAfter.weak_points).not.toContain(EXPECTED_GAP)

  // 6. Start a next quiz with idempotency dedup and verify resolved weakness is no longer targeted.
  const idempotencyKey = randomUUID()
  const startPayload = {
    document_id: docName,
    description: 'Hybrid retrieval summary',
    count: 3,
    difficulty: 'medium',
    type: 'choice',
    user_id: 'default_user',
  }
  const nextQuizRes = await page.request.post('/api/session/start', {
    headers: { ...authHeaders(), 'Idempotency-Key': idempotencyKey },
    data: startPayload,
  })
  expect(nextQuizRes.ok()).toBe(true)
  const nextQuiz = await nextQuizRes.json()

  const statsAfterNext = await fetchStats(page)
  const sessionCallsAfterNext = statsAfterNext.quiz_calls.filter(c => c.path === '/session/start')
  expect(sessionCallsAfterNext.length).toBeGreaterThan(0)
  const latestQuizCall = sessionCallsAfterNext[sessionCallsAfterNext.length - 1]
  expect(latestQuizCall.targeted_weak_points).not.toContain(EXPECTED_GAP)

  // Replay with the same Idempotency-Key must return the same session without another model call.
  const replayRes = await page.request.post('/api/session/start', {
    headers: { ...authHeaders(), 'Idempotency-Key': idempotencyKey },
    data: startPayload,
  })
  expect(replayRes.ok()).toBe(true)
  expect((await replayRes.json()).session_id).toBe(nextQuiz.session_id)
  const statsAfterReplay = await fetchStats(page)
  const sessionCallsAfterReplay = statsAfterReplay.quiz_calls.filter(c => c.path === '/session/start')
  expect(sessionCallsAfterReplay.length).toBe(sessionCallsAfterNext.length)
})
