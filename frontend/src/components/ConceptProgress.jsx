import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { updateMemoryControls } from '../api/client'
import { submitMemoryMutation } from '../state/memoryMutations'
import './ConceptProgress.css'

const STATUS_LABELS = {
  active: '正在跟踪',
  ignored: '已忽略',
  paused: '文档已停用',
}

const LEARNING_STATUS_LABELS = {
  unverified: '未验证',
  needs_reinforcement: '需巩固',
  initial_understanding: '初步理解',
  cross_day_passed: '跨日通过',
  cross_day_variant_passed: '跨日变式通过',
}

function learningStatus(item) {
  if (LEARNING_STATUS_LABELS[item.learning_status]) return item.learning_status
  if (item.evidence_status === 'cross_day_variant_verified') return 'cross_day_variant_passed'
  if (item.evidence_status === 'no_verified_observations') return 'unverified'
  if (item.latest_observation_passed === false) return 'needs_reinforcement'
  if (item.cross_day_pass_count > 0) return 'cross_day_passed'
  if (item.evidence_session_count > 0) return 'initial_understanding'
  return 'unverified'
}

function evidenceCopy(status, item) {
  if (status === 'cross_day_variant_passed') {
    return `已有 ${item.cross_day_variant_pass_count} 次跨日变式通过；这是当前最强的可核验证据。`
  }
  if (status === 'cross_day_passed') {
    return '已有跨日通过记录，但还没有跨日变式通过，不能据此判断已能迁移。'
  }
  if (status === 'initial_understanding') {
    return '已有通过记录，但仍是首日证据；同题或同日新题答对不等于跨日迁移。'
  }
  if (status === 'needs_reinforcement') {
    return item.latest_observation_passed === false
      ? '最近一次检查未通过，状态已回退为需巩固。'
      : '已有检查但尚无通过记录，需要继续巩固。'
  }
  return '暂无可核验的作答明细，不能判断是否理解。'
}

function formatDay(value) {
  if (!value) return '日期未知'
  const date = new Date(`${String(value).slice(0, 10)}T00:00:00`)
  return Number.isNaN(date.valueOf())
    ? String(value).slice(0, 10)
    : new Intl.DateTimeFormat('zh-CN', { month: 'short', day: 'numeric' }).format(date)
}

export default function ConceptProgress({ progress, loading, refreshDueReviews }) {
  const navigate = useNavigate()
  const [busyTarget, setBusyTarget] = useState(null)
  const [actionError, setActionError] = useState(null)
  const week = progress?.last_seven_days
  const items = Array.isArray(progress?.items) ? progress.items : []
  const controlRevision = Number.isInteger(progress?.control_revision)
    ? progress.control_revision
    : null

  if (loading || items.length === 0) return null

  const mutateControl = async (item, action) => {
    if (busyTarget || controlRevision == null) return
    const slot = `${item.document_id || 'global'}:${item.target_id}:${action}`
    setBusyTarget(slot)
    setActionError(null)
    const isPauseAction = action === 'pause' || action === 'resume'
    const ref = item.action_ref || { document_id: item.document_id ?? null, point: item.point }
    try {
      await submitMemoryMutation(['concept-progress', action, item.target_id], updateMemoryControls, {
        expected_revision: controlRevision,
        pause_document_id: action === 'pause' ? item.document_id : null,
        resume_document_id: action === 'resume' ? item.document_id : null,
        ignore_weak_points: action === 'ignore' ? [ref] : [],
        restore_weak_points: action === 'restore' ? [ref] : [],
      })
      await refreshDueReviews()
    } catch (error) {
      setActionError(error?.message || `无法${isPauseAction ? '更新文档状态' : '更新知识点状态'}`)
      if (error?.status === 409) await refreshDueReviews()
    } finally {
      setBusyTarget(null)
    }
  }

  const openDiagnosis = (item) => {
    const status = learningStatus(item)
    navigate('/tutor', {
      state: {
        documentId: item.document_id || '',
        prompt: [
          `请帮我诊断「${item.point}」目前还缺少什么验证，再用一道新情境题检查。`,
          `当前保守状态：${LEARNING_STATUS_LABELS[status]}。`,
          `学习档案共有 ${item.evidence_session_count} 次可核验的会话，跨日变式通过 ${item.cross_day_variant_pass_count} 次。`,
          '请根据这些记录提问，不要把同日原题答对当作已经掌握。',
        ].join('\n'),
        mode: 'diagnose',
      },
    })
  }

  return (
    <section className="dash-card concept-progress" aria-labelledby="concept-progress-title">
      <div className="concept-progress__header">
        <div>
          <h2 id="concept-progress-title" className="card-title">知识点学习档案</h2>
          <p className="card-desc">
            同日答对原题和跨日答对变式题分别统计。跨日指晚于该知识点首次有记录的日期。
          </p>
        </div>
        <span className="concept-progress__count">{progress.total ?? items.length} 个知识点</span>
      </div>

      {week && week.attempts > 0 && (
        <p className="card-desc">
          近 7 天共有 {week.attempts} 次知识点检查，通过 {week.passed} 次，其中变式题共 {week.variants} 次。
          同一会话内同一知识点只统计一次。
        </p>
      )}

      {actionError && <p className="concept-progress__error" role="alert">{actionError}</p>}

      <div className="concept-progress__grid">
        {items.map(item => {
          const paused = item.status === 'paused'
          const ignored = item.status === 'ignored'
          const disabled = busyTarget != null || controlRevision == null
          const verification = learningStatus(item)
          return (
            <article className={`concept-progress__item is-${item.status}`} key={item.target_id}>
              <div className="concept-progress__title-row">
                <div>
                  <h3>{item.point}</h3>
                  <p>{item.document_id ? `材料：${item.document_id}` : '历史全局记录'}</p>
                </div>
                <span className={`concept-progress__status is-${item.status}`}>
                  {STATUS_LABELS[item.status] || item.status}
                </span>
              </div>

              <dl className="concept-progress__metrics">
                <div><dt>验证状态</dt><dd>{LEARNING_STATUS_LABELS[verification]}</dd></div>
                <div><dt>下次到期</dt><dd>{formatDay(item.due)}</dd></div>
                <div><dt>跨日通过</dt><dd>{item.cross_day_pass_count} 次</dd></div>
                <div><dt>变式通过</dt><dd>{item.variant_pass_count} 次</dd></div>
              </dl>

              <p className={`concept-progress__evidence-state is-${verification}`}>
                {evidenceCopy(verification, item)}
              </p>

              {item.recent_evidence?.length > 0 && (
                <details className="concept-progress__recent">
                  <summary>最近证据（{item.evidence_session_count} 次会话）</summary>
                  <ul>
                    {item.recent_evidence.map(evidence => (
                      <li key={evidence.session_id}>
                        <span>{formatDay(evidence.review_date)}</span>
                        <span>{evidence.timing === 'cross_day' ? '跨日' : '同日'}</span>
                        <span>{evidence.evidence_kind === 'variant' ? '变式新题' : '原题/同型题'}</span>
                        <strong className={evidence.passed ? 'is-pass' : 'is-fail'}>
                          {evidence.passed ? '通过' : '未通过'}
                        </strong>
                      </li>
                    ))}
                  </ul>
                </details>
              )}

              <div className="concept-progress__actions">
                <button type="button" onClick={() => openDiagnosis(item)} disabled={!item.document_id}>
                  找 AI 导师诊断
                </button>
                <button
                  type="button"
                  onClick={() => mutateControl(item, ignored ? 'restore' : 'ignore')}
                  disabled={disabled || paused}
                >
                  {ignored ? '恢复跟踪' : '忽略知识点'}
                </button>
                {item.document_id && (
                  <button
                    type="button"
                    onClick={() => mutateControl(item, paused ? 'resume' : 'pause')}
                    disabled={disabled}
                  >
                    {paused ? '启用这份材料' : '停用这份材料'}
                  </button>
                )}
              </div>
            </article>
          )
        })}
      </div>
    </section>
  )
}
