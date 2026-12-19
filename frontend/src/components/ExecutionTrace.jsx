import { useEffect, useRef, useState } from 'react'
import { getExecutionTrace } from '../api/client'

const TRACE_STATUS_LABELS = {
  ok: '成功',
  error: '失败',
  incomplete: '未完成',
}

const STEP_STATUS_LABELS = {
  ok: '成功',
  error: '失败',
  timeout: '超时',
  blocked: '已拦截',
  ambiguous: '结果不确定',
  cancelled: '已取消',
}

function formatChatTokens(usage) {
  if (usage?.chat_calls === 0) return '未调用'
  if (!usage || usage.usage_status === 'none') return '未调用'
  if (usage.usage_status === 'unknown') return '未知（未上报）'
  const total = usage.chat_tokens ?? '未知'
  const detail = `输入 ${usage.prompt_tokens ?? '未知'} / 输出 ${usage.completion_tokens ?? '未知'}`
  return usage.usage_status === 'partial'
    ? `${total}（部分缺失，${detail}）`
    : `${total}（${detail}）`
}

export default function ExecutionTrace({ traceId }) {
  const [open, setOpen] = useState(false)
  const [trace, setTrace] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const controllerRef = useRef(null)

  useEffect(() => () => controllerRef.current?.abort(), [])

  if (!traceId) return null

  function handleToggle(event) {
    const nextOpen = event.currentTarget.open
    setOpen(nextOpen)
    if (!nextOpen || trace || loading) return
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    setLoading(true)
    setError(null)
    getExecutionTrace(traceId, { signal: controller.signal })
      .then(data => setTrace(data))
      .catch(err => {
        if (err?.name !== 'AbortError') setError('执行详情已过期或不可用。')
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
  }

  const usage = trace?.model_usage
  const steps = Array.isArray(trace?.steps) ? trace.steps : []

  return (
    <details
      className="result-details trace-details"
      open={open}
      onToggle={handleToggle}
    >
      <summary>
        <span>开发者执行详情</span>
        <span className="result-details-meta">
          {trace
            ? `${trace.wall_time_ms} ms · ${usage?.calls ?? 0} 次模型响应`
            : '按需加载'}
        </span>
      </summary>
      <div className="result-details-body">
        {loading && <p className="trace-note">正在加载执行详情...</p>}
        {error && <p className="trace-note trace-error" role="alert">{error}</p>}
        {trace && (
          <>
            <section className="result-section">
              <h3>执行概览</h3>
              <div className="meta-grid">
                <div>
                  <span className="meta-key">状态</span>
                  <span>
                    {TRACE_STATUS_LABELS[trace.status] || trace.status}
                    {trace.http_status ? ` (HTTP ${trace.http_status})` : ''}
                  </span>
                </div>
                <div>
                  <span className="meta-key">请求总耗时</span>
                  <span>{trace.wall_time_ms} ms</span>
                </div>
                <div>
                  <span className="meta-key">步骤累计耗时</span>
                  <span>
                    {trace.tool_time_sum_ms} ms
                    {trace.has_parallel_steps && <span className="step-tag trace-parallel">含并行步骤</span>}
                  </span>
                </div>
                <div>
                  <span className="meta-key">模型响应</span>
                  <span>{usage?.calls ?? 0} 次</span>
                </div>
                <div>
                  <span className="meta-key">Chat Token</span>
                  <span>{formatChatTokens(usage)}</span>
                </div>
                {usage?.embedding_tokens != null && (
                  <div>
                    <span className="meta-key">Embedding Token</span>
                    <span>{usage.embedding_tokens}</span>
                  </div>
                )}
              </div>
            </section>

            {trace.model_attempts?.length > 0 && (
              <section className="result-section">
                <h3>模型请求</h3>
                <ul className="step-list">
                  {trace.model_attempts.map((attempt, index) => (
                    <li className="step-item" key={index}>
                      <div className="step-head">
                        <span className="step-round">+{attempt.start_offset_ms}ms</span>
                        <span className="step-tool">{attempt.kind}</span>
                        <span>{STEP_STATUS_LABELS[attempt.status]}</span>
                        <span>{attempt.duration_ms} ms</span>
                      </div>
                    </li>
                  ))}
                </ul>
                {trace.attempts_truncated && <p className="trace-note">仅显示前 {trace.model_attempts.length} 次请求。</p>}
              </section>
            )}

            <section className="result-section">
              <h3>工具调用收据</h3>
              {steps.length === 0 ? (
                <p className="trace-note">本次请求未执行工具（可能为直接回答或幂等重放）。</p>
              ) : (
                <ul className="step-list">
                  {steps.map((step, idx) => (
                    <li
                      key={`${step.tool_name}-${idx}`}
                      className={`step-item ${step.status === 'ok' ? '' : 'step-blocked'}`}
                    >
                      <div className="step-head">
                        <span className="step-round">+{step.start_offset_ms}ms</span>
                        <span className="step-tool">{step.tool_name}</span>
                        <span className={`step-tag ${step.status === 'ok' ? 'tag-finalize' : 'tag-blocked'}`}>
                          {STEP_STATUS_LABELS[step.status] || step.status}
                        </span>
                        <span className="result-details-meta">{step.duration_ms} ms</span>
                        {step.retries > 0 && <span className="step-tag tag-ask">重试 {step.retries} 次</span>}
                        {step.parallel && <span className="step-tag trace-parallel">并行</span>}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
              {trace.steps_truncated && (
                <p className="trace-note">步骤数量超过记录上限，仅保留前 {steps.length} 条。</p>
              )}
            </section>
          </>
        )}
      </div>
    </details>
  )
}
