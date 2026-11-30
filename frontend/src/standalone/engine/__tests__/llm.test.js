// 默认模型调用 createFetchLlm：请求格式、取出 JSON、重试与三类失败。

import { describe, test } from 'node:test'
import assert from 'node:assert/strict'

import {
  INSUFFICIENT_BALANCE_MESSAGE,
  INVALID_API_KEY_MESSAGE,
  NO_API_KEY_MESSAGE,
  RATE_LIMITED_MESSAGE,
  createFetchLlm,
  extractJsonObject,
  shouldRetryGeneration,
} from '../llm.js'
import { SYSTEM_PROMPT, buildQuestionMessages } from '../prompt.js'
import { API_KEY_FORMAT_MESSAGE } from '../settings.js'

const REQUEST = {
  baseUrl: 'https://api.example.com/v1/',
  apiKey: ' sk-test ',
  model: 'deepseek-v4-flash',
  messages: [{ role: 'user', content: '请返回 json' }],
}

function jsonResponse(status, body) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

function completion(content) {
  return jsonResponse(200, { choices: [{ message: { role: 'assistant', content } }] })
}

/** 按顺序返回预设的结果；函数会被调用，Error 会被抛出。 */
function scriptedFetch(script) {
  const calls = []
  const fetch = async (url, init) => {
    calls.push({ url, init, body: JSON.parse(init.body) })
    const next = script[Math.min(calls.length - 1, script.length - 1)]
    if (next instanceof Error) throw next
    return typeof next === 'function' ? next(url, init) : next
  }
  return { fetch, calls }
}

function llmWith(script, options = {}) {
  const { fetch, calls } = scriptedFetch(script)
  const sleeps = []
  const llm = createFetchLlm({
    fetch,
    sleep: async ms => {
      sleeps.push(ms)
    },
    ...options,
  })
  return { llm, calls, sleeps }
}

describe('请求格式', () => {
  test('POST 到 /chat/completions，带 Bearer、JSON 模式、不流式', async () => {
    const { llm, calls } = llmWith([completion('{"questions":[]}')])

    const result = await llm.completeJson(REQUEST)

    assert.deepEqual(result, { questions: [] })
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, 'https://api.example.com/v1/chat/completions')
    assert.equal(calls[0].init.method, 'POST')
    assert.equal(calls[0].init.headers.Authorization, 'Bearer sk-test')
    assert.equal(calls[0].init.headers['Content-Type'], 'application/json')
    // 不跟随重定向：带 Key 的请求不会被转发到别的地址。
    assert.equal(calls[0].init.redirect, 'error')
    assert.deepEqual(calls[0].body, {
      model: 'deepseek-v4-flash',
      messages: REQUEST.messages,
      response_format: { type: 'json_object' },
      stream: false,
    })
  })

  test('出题提示词沿用服务端的规则，并要求返回 json', () => {
    const messages = buildQuestionMessages(['第一段', '第二段'], 3, 'true_false')
    assert.equal(messages[0].role, 'system')
    assert.equal(messages[0].content, SYSTEM_PROMPT)
    assert.match(SYSTEM_PROMPT, /你是出题专家，严格根据提供的原文段落生成题目。/)
    assert.match(SYSTEM_PROMPT, /source 填写题目对应的原文片段/)
    assert.match(SYSTEM_PROMPT, /json/)
    assert.match(SYSTEM_PROMPT, /"questions"/)
    assert.equal(messages[1].role, 'user')
    assert.match(messages[1].content, /^原文段落：\n第一段\n\n第二段\n\n出题要求：\n- 数量：3 道 true_false 题\n- 难度：medium/)
    assert.match(messages[1].content, /json/)
  })
})

describe('取出 JSON', () => {
  test('外面包了代码围栏', async () => {
    const { llm } = llmWith([completion('```json\n{"questions":[{"question":"题"}]}\n```')])
    assert.deepEqual(await llm.completeJson(REQUEST), { questions: [{ question: '题' }] })
  })

  test('前后有多余文字', () => {
    assert.deepEqual(extractJsonObject('好的，题目如下：{"questions": []} 希望有帮助'), { questions: [] })
  })

  test('解析不出 JSON 算 content 类', async () => {
    const { llm } = llmWith([completion('抱歉，我无法根据这段内容出题。')])
    await assert.rejects(llm.completeJson(REQUEST), { kind: 'content', code: 'invalid_json' })
    assert.throws(() => extractJsonObject('[1, 2]'), { kind: 'content' })
    assert.throws(() => extractJsonObject(''), { kind: 'content' })
  })
})

describe('重试', () => {
  test('5xx 和 429 带退避重试，最终成功', async () => {
    const { llm, calls, sleeps } = llmWith([
      jsonResponse(503, { error: { message: 'busy' } }),
      jsonResponse(429, { error: { message: 'slow down' } }),
      completion('{"ok": true}'),
    ])
    assert.deepEqual(await llm.completeJson(REQUEST), { ok: true })
    assert.equal(calls.length, 3)
    assert.deepEqual(sleeps, [1000, 2000])
  })

  test('网络错误最多重试 2 次，之后抛 retryable', async () => {
    const { llm, calls } = llmWith([new TypeError('Failed to fetch')])
    await assert.rejects(llm.completeJson(REQUEST), error => {
      assert.equal(error.kind, 'retryable')
      assert.equal(error.code, 'network')
      assert.match(error.message, /连不上模型服务/)
      return true
    })
    assert.equal(calls.length, 3)
  })

  test('单次请求超时算 retryable', async () => {
    const hang = (url, init) => new Promise((resolve, reject) => {
      init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
    })
    const { llm, calls } = llmWith([hang], { timeoutMs: 10, maxRetries: 0 })
    await assert.rejects(llm.completeJson(REQUEST), { kind: 'retryable', code: 'timeout' })
    assert.equal(calls.length, 1)
  })

  test('调用方取消算 aborted，不重试', async () => {
    const controller = new AbortController()
    const hang = (url, init) => new Promise((resolve, reject) => {
      init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
      controller.abort()
    })
    const { llm, calls } = llmWith([hang])
    await assert.rejects(llm.completeJson({ ...REQUEST, signal: controller.signal }), { kind: 'aborted' })
    assert.equal(calls.length, 1)
  })
})

describe('三类失败', () => {
  test('没填 Key 时不发请求，给出可显示的说明', async () => {
    const { llm, calls } = llmWith([completion('{}')])
    await assert.rejects(llm.completeJson({ ...REQUEST, apiKey: '  ' }), {
      kind: 'config',
      code: 'missing_key',
      message: NO_API_KEY_MESSAGE,
    })
    assert.equal(calls.length, 0)
  })

  test('401、403 是 Key 的问题，不重试', async () => {
    for (const status of [401, 403]) {
      const { llm, calls } = llmWith([jsonResponse(status, { error: { message: 'Authentication Fails' } })])
      await assert.rejects(llm.completeJson(REQUEST), {
        kind: 'config',
        code: 'invalid_key',
        httpStatus: status,
        message: INVALID_API_KEY_MESSAGE,
      })
      assert.equal(calls.length, 1)
    }
  })

  test('404 或"模型不存在"是模型名的问题', async () => {
    const notFound = llmWith([jsonResponse(404, { error: { message: 'not found' } })])
    await assert.rejects(notFound.llm.completeJson(REQUEST), { kind: 'config', code: 'model_not_found' })
    const missing = llmWith([jsonResponse(400, { error: { message: 'Model Not Exist' } })])
    await assert.rejects(missing.llm.completeJson(REQUEST), error => {
      assert.equal(error.kind, 'config')
      assert.match(error.message, /模型名称/)
      return true
    })
  })

  test('余额不足算配置问题', async () => {
    const { llm } = llmWith([jsonResponse(402, { error: { message: 'Insufficient Balance' } })])
    await assert.rejects(llm.completeJson(REQUEST), { kind: 'config', code: 'insufficient_balance' })
  })

  test('其余 4xx 是 content 类，带上服务商的说明', async () => {
    const { llm, calls } = llmWith([jsonResponse(400, { error: { message: 'Content Exists Risk' } })])
    await assert.rejects(llm.completeJson(REQUEST), error => {
      assert.equal(error.kind, 'content')
      assert.equal(error.httpStatus, 400)
      assert.match(error.message, /HTTP 400.*Content Exists Risk/)
      return true
    })
    assert.equal(calls.length, 1)
  })

  test('服务地址返回的不是接口数据算配置问题', async () => {
    const { llm } = llmWith([new Response('<html>hello</html>', { status: 200 })])
    await assert.rejects(llm.completeJson(REQUEST), { kind: 'config', code: 'invalid_response' })
  })

  test('引擎只跳过 content 类，其余中止这一批', () => {
    assert.equal(shouldRetryGeneration({ kind: 'content' }), false)
    for (const kind of ['retryable', 'config', 'aborted', undefined]) {
      assert.equal(shouldRetryGeneration({ kind }), true)
    }
  })

  test('429 且说明里是额度或余额问题：算配置问题，不重试', async () => {
    for (const detail of [
      'You exceeded your current quota, please check your plan and billing details.',
      'Insufficient Balance',
      '账户余额不足',
    ]) {
      const { llm, calls } = llmWith([jsonResponse(429, { error: { message: detail } })])
      await assert.rejects(llm.completeJson(REQUEST), {
        kind: 'config',
        code: 'insufficient_balance',
        message: INSUFFICIENT_BALANCE_MESSAGE,
      })
      assert.equal(calls.length, 1)
    }
    const plain = llmWith([jsonResponse(429, { error: { message: 'Rate limit reached' } })], { maxRetries: 0 })
    await assert.rejects(plain.llm.completeJson(REQUEST), {
      kind: 'retryable',
      code: 'rate_limited',
      message: RATE_LIMITED_MESSAGE,
    })
  })

  test('模型不支持 JSON 模式或上下文超长：算配置问题，带上服务商的原话', async () => {
    const unsupported = "Invalid parameter: 'response_format' of type 'json_object' is not supported with this model."
    const { llm, calls } = llmWith([jsonResponse(400, { error: { message: unsupported } })])
    await assert.rejects(llm.completeJson(REQUEST), error => {
      assert.equal(error.kind, 'config')
      assert.equal(error.code, 'unsupported_request')
      assert.ok(error.message.includes(unsupported))
      assert.match(error.message, /请换一个模型/)
      return true
    })
    assert.equal(calls.length, 1)

    const tooLong = llmWith([jsonResponse(400, { error: { message: "This model's maximum context length is 8192 tokens" } })])
    await assert.rejects(tooLong.llm.completeJson(REQUEST), { kind: 'config', code: 'context_too_long' })
    const unprocessable = llmWith([jsonResponse(422, { detail: 'json mode is not support for this model' })])
    await assert.rejects(unprocessable.llm.completeJson(REQUEST), { kind: 'config', code: 'unsupported_request' })
  })

  test('5xx 和 408 的说明里带上具体原因', async () => {
    const server = llmWith([jsonResponse(503, {})], { maxRetries: 0 })
    await assert.rejects(server.llm.completeJson(REQUEST), {
      kind: 'retryable',
      code: 'unavailable',
      httpStatus: 503,
      message: '模型服务暂时出错（HTTP 503），请稍后重试',
    })
    const slow = llmWith([jsonResponse(408, {})], { maxRetries: 0 })
    await assert.rejects(slow.llm.completeJson(REQUEST), { kind: 'retryable', code: 'timeout' })
  })

  test('Key 里有空格或看不见的字符：不发请求，直接说明', async () => {
    for (const apiKey of ['sk-abc\u200bdef', 'sk-abc def', 'sk-ａｂｃ']) {
      const { llm, calls } = llmWith([completion('{}')])
      await assert.rejects(llm.completeJson({ ...REQUEST, apiKey }), {
        kind: 'config',
        code: 'invalid_key',
        message: API_KEY_FORMAT_MESSAGE,
      })
      assert.equal(calls.length, 0)
    }
  })
})
