import { useCallback, useEffect, useRef, useState } from 'react'
import StudyAction from './StudyAction'
import {
  getNextStepPlan,
  getStrategyReplay,
  skipNextStepPlanItem,
} from '../api/client'

const KIND_LABELS = {
  due_review: '到期复习',
  unresolved_error: '未解决错题',
  learning_goal: '学习目标',
}

const OUTCOME_LABELS = {
  passed: '已通过',
  failed: '未通过',
  unknown: '未知',
}

function formatMetric(metric) {
  if (!metric || metric.status === 'unknown' || metric.rate == null) {
    return '未知（0/0）'
  }
  return `${Math.round(metric.rate * 100)}%（${metric.numerator}/${metric.denominator}）`
}

/**
 * 独立只读观察面板：下一步学习计划（最多 3 项，可跳过）+ 策略回放摘要。
 * 遵循文档暂停与弱点忽略控制，不改变当前自动出题。
 */
export default function NextStepPlanPanel({ documentId = null, refreshKey = '' }) {
  const [plan, setPlan] = useState(null)
  const [replay, setReplay] = useState(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState(null)
  const [actionError, setActionError] = useState(null)
  const [skippingId, setSkippingId] = useState(null)
  const reqSeqRef = useRef(0)
  const abortRef = useRef(null)

  const loadPanel = useCallback(async () => {
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    const seq = ++reqSeqRef.current
    const targetDoc = documentId || null

    setLoading(true)
    setLoadError(null)
    setActionError(null)

    const [planResult, replayResult] = await Promise.allSettled([
      getNextStepPlan('default_user', { documentId: targetDoc, signal: controller.signal }),
      getStrategyReplay('default_user', {
        documentId: targetDoc,
        limit: 20,
        signal: controller.signal,
      }),
    ])

    if (controller.signal.aborted || seq !== reqSeqRef.current) return

    if (planResult.status === 'fulfilled') {
      setPlan(planResult.value)
    } else {
      setPlan(null)
      setLoadError(planResult.reason?.message || '下一步学习计划加载失败')
    }

    if (replayResult.status === 'fulfilled') {
      setReplay(replayResult.value)
    } else {
      setReplay(null)
    }

    setLoading(false)
  }, [documentId])

  useEffect(() => {
    loadPanel()
    return () => {
      abortRef.current?.abort()
      reqSeqRef.current += 1
    }
  }, [loadPanel, refreshKey])

  const handleSkip = async (item) => {
    if (!item?.item_id || skippingId) return
    setActionError(null)
    const seq = reqSeqRef.current
    setSkippingId(item.item_id)
    try {
      await skipNextStepPlanItem({
        item_id: item.item_id,
        document_id: item.document_id || documentId || null,
      })
      if (reqSeqRef.current === seq) await loadPanel()
    } catch (err) {
      if (reqSeqRef.current === seq) setActionError(err?.message || '跳过失败，请重试')
    } finally {
      setSkippingId(null)
    }
  }

  const visibleItems = Array.isArray(plan?.items) ? plan.items.slice(0, 3) : []
  const recentReplayItems = Array.isArray(replay?.items) ? replay.items.slice(-5).reverse() : []

  return (
    <section className="dash-card next-step-plan-card" aria-label="下一步学习计划">
      <div className="memory-header-row">
        <div>
          <h3>下一步学习计划</h3>
          <p className="card-desc">
            根据复习时间、错题和学习目标推荐。跳过建议不会改变出题。
          </p>
        </div>
      </div>

      {loading && (
        <div className="memory-alert memory-alert-ok" role="status">
          正在加载下一步学习计划…
        </div>
      )}

      {loadError && !loading && (
        <div className="memory-alert memory-alert-error" role="alert">
          <span>{loadError}</span>
          <button type="button" className="btn-secondary" onClick={loadPanel}>
            重试加载
          </button>
        </div>
      )}

      {actionError && (
        <div className="memory-alert memory-alert-error" role="alert">
          {actionError}
        </div>
      )}

      {!loading && !loadError && plan?.personalization_paused && (
        <p className="card-empty">
          当前文档已暂停个性化推荐，暂不展示个性化下一步计划（原始学习历史已保留）。
        </p>
      )}

      {!loading && !loadError && plan && !plan.personalization_paused && (
        visibleItems.length > 0 ? (
          <ul className="memory-weak-list">
            {visibleItems.map(item => (
              <li key={item.item_id} className="memory-weak-row">
                <div>
                  <strong>{item.target}</strong>
                  <span className="pref-source-badge">
                    {KIND_LABELS[item.kind] || item.kind}
                  </span>
                  <div className="pref-summary-reason">
                    {item.document_id && !documentId ? `文档：${item.document_id} · ` : ''}
                    {item.evidence_summary}
                  </div>
                  <StudyAction item={item} criteria={plan.goal_plan?.criteria} />
                </div>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={skippingId !== null}
                  onClick={() => handleSkip(item)}
                >
                  {skippingId === item.item_id ? '跳过中…' : '跳过'}
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="card-empty">当前暂无待安排的下一步建议。</p>
        )
      )}

      {!loading && replay && !replay.personalization_paused && (
        <details className="memory-weak-controls">
          <summary>策略回放观察（只读）</summary>
          <p className="card-desc">{replay.causal_claim_disclaimer}</p>
          <div className="pref-summary-grid">
            <div className="pref-summary-item">
              <div className="pref-summary-top">
                <strong>推荐命中率</strong>
              </div>
              <div className="pref-summary-val">
                {formatMetric(replay.metrics?.recommendation_hit_rate)}
              </div>
            </div>
            <div className="pref-summary-item">
              <div className="pref-summary-top">
                <strong>后续复测覆盖率</strong>
              </div>
              <div className="pref-summary-val">
                {formatMetric(replay.metrics?.followup_retest_coverage)}
              </div>
            </div>
          </div>
          {recentReplayItems.length > 0 ? (
            <ul className="memory-weak-list">
              {recentReplayItems.map(item => (
                <li key={item.decision_id} className="memory-weak-row">
                  <div>
                    <strong>{item.concept || '未知概念'}</strong>
                    <span className="pref-source-badge">{item.strategy}</span>
                    <div className="pref-summary-reason">
                      后续复测：{OUTCOME_LABELS[item.outcome_status] || '未知'}
                      {item.trigger_reason ? ` · ${item.trigger_reason}` : ''}
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="card-empty">暂无可回放的真实策略决策记录。</p>
          )}
        </details>
      )}
    </section>
  )
}
