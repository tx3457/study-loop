// 手机直接调用 OpenAI 兼容的 chat completions 接口（例如 DeepSeek），拿回一个 JSON 对象。
//
// 失败统一抛 LlmError，按 kind 分三类（引擎据此决定跳过窗口还是中止这一批）：
//   retryable：网络、超时、408/409/429、5xx——稍后重试可能成功
//   config：没填 Key 或 Key 格式不对、401/403、402 或额度用完、404 或"模型不存在"、
//           模型不支持当前的请求格式或上下文超长——要用户去"设置"里改
//   content：其余 4xx、返回内容解析不出 JSON——这段内容本身出不了题
// 另有 aborted：调用方主动取消（例如材料被删除），不算失败。
// message 都是可以直接显示给用户的中文；httpStatus、detail（服务商的原话）供界面和引擎细分。

import { API_KEY_FORMAT_MESSAGE, API_KEY_INVALID_CHAR } from './settings.js'

export const NO_API_KEY_MESSAGE = '还没有填写模型的 API Key，请到“设置”里填写'
export const INVALID_API_KEY_MESSAGE = 'API Key 无效，请到“设置”里检查'
export const MODEL_NOT_FOUND_MESSAGE = '找不到这个模型，请到“设置”里检查模型名称和接口地址'
export const INSUFFICIENT_BALANCE_MESSAGE = '模型服务的余额或额度不足，请到服务商的控制台查看'
export const NETWORK_MESSAGE = '连不上模型服务，请检查网络后重试（网络正常的话，检查“设置”里的接口地址）'
export const TIMEOUT_MESSAGE = '模型服务响应超时，请稍后重试'
export const RATE_LIMITED_MESSAGE = '模型服务限流了，请过一会儿再重试'
export const NOT_AN_API_MESSAGE = '接口地址返回的不是模型接口的数据，请到“设置”里检查接口地址'
export const INVALID_JSON_MESSAGE = '模型返回的内容不是有效的 JSON'
export const ABORTED_MESSAGE = '请求已取消'

const DEFAULT_TIMEOUT_MS = 90000
const DEFAULT_RETRIES = 2
const DEFAULT_BACKOFF_MS = 1000

const MODEL_MISSING_DETAIL = /model/i
const MODEL_MISSING_PHRASE = /not\s*exist|not\s*found|does\s*not\s*exist|不存在/i
const QUOTA_DETAIL = /quota|insufficient|balance|billing|余额|额度/i
const CONTEXT_DETAIL = /context length|context_length|maximum context|max_tokens|too many tokens/i
const UNSUPPORTED_DETAIL = /response_format|json_object|json mode|invalid parameter|unsupported|not support/i

export class LlmError extends Error {
  constructor(message, { kind, code = null, httpStatus = null, detail = '', cause } = {}) {
    super(message, cause === undefined ? undefined : { cause })
    this.name = 'LlmError'
    this.kind = kind
    this.code = code
    this.httpStatus = httpStatus
    this.detail = detail
  }
}

/** 出题失败时要不要中止这一批：只有 content 类跳过这个窗口，其余都中止、保留进度等重试。 */
export function shouldRetryGeneration(error) {
  return error?.kind !== 'content'
}

function abortedError() {
  return new LlmError(ABORTED_MESSAGE, { kind: 'aborted', code: 'aborted' })
}

function quoted(detail) {
  return detail && !detail.startsWith('<') ? detail : ''
}

/** 按 HTTP 状态和服务商的错误说明分类。 */
export function classifyHttpFailure(status, detail = '') {
  const said = quoted(detail)
  if (status === 401 || status === 403) {
    return { kind: 'config', code: 'invalid_key', message: INVALID_API_KEY_MESSAGE }
  }
  if (status === 402 || (status === 429 && QUOTA_DETAIL.test(detail))) {
    return { kind: 'config', code: 'insufficient_balance', message: INSUFFICIENT_BALANCE_MESSAGE }
  }
  const badRequest = status === 400 || status === 422
  if (status === 404 || (badRequest && MODEL_MISSING_DETAIL.test(detail) && MODEL_MISSING_PHRASE.test(detail))) {
    return { kind: 'config', code: 'model_not_found', message: MODEL_NOT_FOUND_MESSAGE }
  }
  if (badRequest && CONTEXT_DETAIL.test(detail)) {
    return {
      kind: 'config',
      code: 'context_too_long',
      message: `请求超出了这个模型能处理的长度（服务商说明：${said || `HTTP ${status}`}），请换一个模型`,
    }
  }
  if (badRequest && UNSUPPORTED_DETAIL.test(detail)) {
    return {
      kind: 'config',
      code: 'unsupported_request',
      message: `这个模型不支持当前的请求格式（服务商说明：${said || `HTTP ${status}`}），请换一个模型`,
    }
  }
  if (status === 429) {
    return { kind: 'retryable', code: 'rate_limited', message: RATE_LIMITED_MESSAGE }
  }
  if (status === 408) {
    return { kind: 'retryable', code: 'timeout', message: TIMEOUT_MESSAGE }
  }
  if (status === 409 || status >= 500) {
    return {
      kind: 'retryable',
      code: 'unavailable',
      message: `模型服务暂时出错（HTTP ${status}），请稍后重试`,
    }
  }
  return {
    kind: 'content',
    code: 'rejected',
    message: `模型服务报错（HTTP ${status}）${said ? `：${said}` : ''}`,
  }
}

/** 从模型返回的文字里取出 JSON 对象：允许外面包了代码围栏，或前后有多余的话。 */
export function extractJsonObject(content) {
  if (typeof content !== 'string' || !content.trim()) {
    throw new LlmError('模型没有返回内容', { kind: 'content', code: 'empty' })
  }
  const text = content.trim()
  const candidates = [text]
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(text)
  if (fenced) candidates.push(fenced[1].trim())
  const first = text.indexOf('{')
  const last = text.lastIndexOf('}')
  if (first !== -1 && last > first) candidates.push(text.slice(first, last + 1))
  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate)
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) return parsed
    } catch {
      // 换下一种取法。
    }
  }
  throw new LlmError(INVALID_JSON_MESSAGE, { kind: 'content', code: 'invalid_json' })
}

async function readErrorDetail(response) {
  let text = ''
  try {
    text = await response.text()
  } catch {
    return ''
  }
  try {
    const parsed = JSON.parse(text)
    const message = parsed?.error?.message ?? parsed?.message ?? parsed?.detail
    if (typeof message === 'string') return message.trim().slice(0, 200)
  } catch {
    // 不是 JSON，用原文。
  }
  return text.trim().slice(0, 200)
}

function delay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortedError())
      return
    }
    const onAbort = () => {
      clearTimeout(timer)
      reject(abortedError())
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/**
 * 默认的模型调用实现。
 * completeJson({ baseUrl, apiKey, model, messages, signal, timeoutMs?, retries? }) → 解析后的 JSON 对象。
 * fetch、sleep 可以替换，测试里用来模拟服务端和跳过退避等待。
 */
export function createFetchLlm({
  fetch: fetchImpl,
  sleep = delay,
  timeoutMs = DEFAULT_TIMEOUT_MS,
  maxRetries = DEFAULT_RETRIES,
  backoffMs = DEFAULT_BACKOFF_MS,
} = {}) {
  const send = fetchImpl ?? ((...args) => globalThis.fetch(...args))

  async function attempt({ url, apiKey, body, signal, timeout }) {
    const controller = new AbortController()
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, timeout)
    const forward = () => controller.abort()
    signal?.addEventListener('abort', forward, { once: true })

    const transportFailure = error => {
      if (signal?.aborted) return abortedError()
      if (timedOut) return new LlmError(TIMEOUT_MESSAGE, { kind: 'retryable', code: 'timeout', cause: error })
      return new LlmError(NETWORK_MESSAGE, { kind: 'retryable', code: 'network', cause: error })
    }

    try {
      let response
      try {
        response = await send(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
          },
          body,
          // 不跟随重定向：被劫持或填错的地址不会把带 Key 的请求转发到别处。
          redirect: 'error',
          signal: controller.signal,
        })
      } catch (error) {
        throw transportFailure(error)
      }

      if (!response.ok) {
        const detail = await readErrorDetail(response)
        if (signal?.aborted) throw abortedError()
        const failure = classifyHttpFailure(response.status, detail)
        throw new LlmError(failure.message, {
          kind: failure.kind,
          code: failure.code,
          httpStatus: response.status,
          detail,
        })
      }

      let data
      try {
        data = await response.json()
      } catch (error) {
        if (signal?.aborted || timedOut) throw transportFailure(error)
        throw new LlmError(NOT_AN_API_MESSAGE, { kind: 'config', code: 'invalid_response', cause: error })
      }
      if (!Array.isArray(data?.choices)) {
        throw new LlmError(NOT_AN_API_MESSAGE, { kind: 'config', code: 'invalid_response' })
      }
      return extractJsonObject(data.choices[0]?.message?.content)
    } finally {
      clearTimeout(timer)
      signal?.removeEventListener('abort', forward)
    }
  }

  async function completeJson({
    baseUrl,
    apiKey,
    model,
    messages,
    signal,
    timeoutMs: timeout = timeoutMs,
    retries = maxRetries,
  }) {
    const key = typeof apiKey === 'string' ? apiKey.trim() : ''
    // 没有 Key 就不发请求：发出去也只会得到 401。
    if (!key) throw new LlmError(NO_API_KEY_MESSAGE, { kind: 'config', code: 'missing_key' })
    // 带空格或不可见字符的 Key 发出去只会在 fetch 里报"网络错误"，提前说清楚。
    if (API_KEY_INVALID_CHAR.test(key)) {
      throw new LlmError(API_KEY_FORMAT_MESSAGE, { kind: 'config', code: 'invalid_key' })
    }
    const url = `${String(baseUrl ?? '').trim().replace(/\/+$/, '')}/chat/completions`
    const body = JSON.stringify({
      model,
      messages,
      response_format: { type: 'json_object' },
      stream: false,
    })

    for (let tries = 0; ; tries += 1) {
      if (signal?.aborted) throw abortedError()
      try {
        return await attempt({ url, apiKey: key, body, signal, timeout })
      } catch (error) {
        if (!(error instanceof LlmError) || error.kind !== 'retryable' || tries >= retries) throw error
      }
      await sleep(backoffMs * 2 ** tries, signal)
    }
  }

  return { completeJson }
}
