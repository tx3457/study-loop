import { useState, useEffect, useCallback, useRef } from 'react'
import {
  getMemoryOverview,
  getMemoryPreferences,
  parseMemoryPreferenceDraft,
  updateMemoryControls,
  updateMemoryPreferences,
} from '../api/client'
import { submitMemoryMutation } from '../state/memoryMutations'
import NextStepPlanPanel from './NextStepPlanPanel'

const EMPTY_PREF_FORM = {
  language: '',
  example_language: '',
  explanation_style: '',
  difficulty: '',
  question_type: '',
  learning_goal: '',
}

const PREFERENCE_FORM_KEYS = [
  'language',
  'example_language',
  'explanation_style',
  'difficulty',
  'question_type',
  'learning_goal',
]

const MEMORY_SOURCE_LABELS = {
  controls: '记忆控制',
  memory_controls: '记忆控制',
  preferences: '学习偏好',
  declared_preferences: '学习偏好',
  legacy_preferences: '历史偏好',
  weak_points: '薄弱知识点',
  errors: '错题统计',
  sessions: '会话计数',
  review_schedule: '复习计划',
}

function buildWeakPointActionRef(item, targetDoc) {
  if (item?.action_ref && typeof item.action_ref === 'object') {
    const ref = {
      document_id: item.action_ref.document_id ?? null,
    }
    if (typeof item.action_ref.point === 'string' && item.action_ref.point) {
      ref.point = item.action_ref.point
    }
    if (typeof item.action_ref.point_id === 'string' && item.action_ref.point_id) {
      ref.point_id = item.action_ref.point_id
    }
    return ref
  }
  const isIgnored = item?.status === 'ignored'
  if (isIgnored) {
    if (item?.ignore_scope === 'global') {
      return { document_id: null, point: item.point }
    }
    if (Object.prototype.hasOwnProperty.call(item || {}, 'ignore_document_id')) {
      return { document_id: item.ignore_document_id ?? null, point: item.point }
    }
  }
  const docId = Object.prototype.hasOwnProperty.call(item || {}, 'document_id')
    ? (item.document_id ?? null)
    : (targetDoc || null)
  return { document_id: docId, point: item.point }
}

function weakPointRowKey(item) {
  return item?.point_id
    || item?.action_ref?.point_id
    || `${item?.document_id ?? 'global'}:${item?.action_ref?.point || item?.point || ''}`
}

function weakPointSourceLabel(item) {
  const doc = Object.prototype.hasOwnProperty.call(item || {}, 'source_document_id')
    ? item.source_document_id
    : item?.document_id
  return doc ? `文档：${doc}` : '全局/历史'
}

function weakPointIgnoreBadge(item) {
  if (item?.status !== 'ignored') return null
  if (item.ignore_scope === 'global' || (item.ignore_scope == null && item.ignore_document_id === null)) {
    return '全局忽略'
  }
  if (item.ignore_scope === 'document') {
    return '文档内忽略'
  }
  return null
}

const PREF_LABELS = {
  language: '回答语言',
  example_language: '示例语言',
  explanation_style: '讲解方式',
  difficulty: '难度偏好',
  question_type: '题型偏好',
  learning_goal: '学习目标',
}

export default function LearningMemoryPanel({ documents, refreshDueReviews, loading }) {
  const [planRefreshTick, setPlanRefreshTick] = useState(0)
  const [prefDoc, setPrefDoc] = useState('')
  const [loadedPrefDoc, setLoadedPrefDoc] = useState(null)
  const [memoryPanelEverLoaded, setMemoryPanelEverLoaded] = useState(false)
  const [memoryScopeLoading, setMemoryScopeLoading] = useState(false)
  const [memoryLoadError, setMemoryLoadError] = useState(null)
  const [memoryPrefs, setMemoryPrefs] = useState(null)
  const [memoryOverview, setMemoryOverview] = useState(null)
  const [draftSentence, setDraftSentence] = useState('')
  const [draftResult, setDraftResult] = useState(null)
  const [prefForm, setPrefForm] = useState(() => ({ ...EMPTY_PREF_FORM }))
  const [memoryActionError, setMemoryActionError] = useState(null)
  const [memoryActionNotice, setMemoryActionNotice] = useState(null)
  const [memoryBusy, setMemoryBusy] = useState(false)
  const memoryRequestSeq = useRef(0)
  const memoryAbortRef = useRef(null)
  const draftRequestSeq = useRef(0)
  const draftAbortRef = useRef(null)
  const prefDocRef = useRef(prefDoc)
  prefDocRef.current = prefDoc

  /* ── 学习偏好与记忆控制（辅助面板，独立加载不阻断主报告） ────────── */
  const loadMemoryPanel = useCallback(async (docId = '') => {
    memoryAbortRef.current?.abort()
    const controller = new AbortController()
    memoryAbortRef.current = controller
    const seq = ++memoryRequestSeq.current
    const expectedDoc = docId || ''

    setMemoryScopeLoading(true)
    setMemoryLoadError(null)
    setLoadedPrefDoc(null)
    setMemoryPrefs(null)
    setMemoryOverview(null)
    setPrefForm({ ...EMPTY_PREF_FORM })

    try {
      const [prefsData, overviewData] = await Promise.all([
        getMemoryPreferences('default_user', {
          documentId: expectedDoc || null,
          signal: controller.signal,
        }),
        getMemoryOverview('default_user', {
          documentId: expectedDoc || null,
          signal: controller.signal,
        }),
      ])
      if (
        controller.signal.aborted
        || seq !== memoryRequestSeq.current
        || prefDocRef.current !== expectedDoc
      ) {
        return
      }
      const prefsDoc = prefsData?.document_id || ''
      const overviewDoc = overviewData?.document_id || ''
      if (prefsDoc !== expectedDoc || overviewDoc !== expectedDoc) {
        setMemoryLoadError('返回的学习偏好作用域与当前文档不一致，已禁止保存，请重试。')
        return
      }
      setMemoryPanelEverLoaded(true)
      setMemoryPrefs(prefsData)
      setMemoryOverview(overviewData)
      setLoadedPrefDoc(expectedDoc)
      const prefUnavailable = Boolean(
        prefsData?.preferences_unavailable
        || overviewData?.preferences_unavailable
        || overviewData?.source_status?.preferences === 'unavailable',
      )
      if (prefUnavailable) {
        setPrefForm({ ...EMPTY_PREF_FORM })
      } else {
        const activeScope = expectedDoc
          ? prefsData?.explicit_document || {}
          : prefsData?.explicit_global || {}
        setPrefForm({
          language: activeScope.language?.value || '',
          example_language: activeScope.example_language?.value || '',
          explanation_style: activeScope.explanation_style?.value || '',
          difficulty: activeScope.difficulty?.value || '',
          question_type: activeScope.question_type?.value || '',
          learning_goal: activeScope.learning_goal?.value || '',
        })
      }
    } catch (err) {
      if (
        controller.signal.aborted
        || seq !== memoryRequestSeq.current
        || prefDocRef.current !== expectedDoc
      ) {
        return
      }
      // 保留空表单并禁止保存，防止将旧作用域表单误写入新文档
      setLoadedPrefDoc(null)
      setMemoryPrefs(null)
      setMemoryOverview(null)
      setPrefForm({ ...EMPTY_PREF_FORM })
      setMemoryLoadError(
        err?.message
          ? `当前作用域的学习偏好加载失败（${err.message}），已禁止保存。`
          : '当前作用域的学习偏好加载失败，已禁止保存。',
      )
    } finally {
      if (seq === memoryRequestSeq.current) {
        setMemoryScopeLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    loadMemoryPanel(prefDoc)
    return () => {
      memoryAbortRef.current?.abort()
      draftAbortRef.current?.abort()
      memoryRequestSeq.current += 1
      draftRequestSeq.current += 1
    }
  }, [loadMemoryPanel, prefDoc])

  const memoryScopeReady = Boolean(
    !memoryScopeLoading
    && !memoryLoadError
    && memoryPrefs
    && memoryOverview
    && loadedPrefDoc === prefDoc
    && (memoryPrefs.document_id || '') === prefDoc
    && (memoryOverview.document_id || '') === prefDoc,
  )
  const preferencesUnavailable = Boolean(
    memoryPrefs?.preferences_unavailable
    || memoryOverview?.preferences_unavailable
    || memoryOverview?.source_status?.preferences === 'unavailable',
  )
  const controlsUnavailable = Boolean(
    memoryPrefs?.controls_unavailable
    || memoryOverview?.controls_unavailable
    || memoryOverview?.source_status?.controls === 'unavailable',
  )
  const weakPointsUnavailable = Boolean(
    controlsUnavailable
    || memoryOverview?.source_status?.weak_points === 'unavailable',
  )
  const memoryUnavailableSources = Array.from(
    new Set([
      ...(Array.isArray(memoryOverview?.unavailable_sources)
        ? memoryOverview.unavailable_sources
        : []),
      ...(Array.isArray(memoryPrefs?.unavailable_sources)
        ? memoryPrefs.unavailable_sources
        : []),
      ...(preferencesUnavailable ? ['preferences'] : []),
      ...(controlsUnavailable ? ['controls'] : []),
    ]),
  )
  const memoryUnavailableLabels = Array.from(
    new Set(memoryUnavailableSources.map(source => MEMORY_SOURCE_LABELS[source] || source)),
  )
  const memoryDegraded = Boolean(
    memoryScopeReady
    && (
      memoryPrefs?.degraded
      || memoryOverview?.degraded
      || memoryUnavailableLabels.length > 0
    ),
  )
  const prefControlsDisabled = memoryBusy || !memoryScopeReady || preferencesUnavailable
  const clearPrefsDisabled = (
    memoryBusy || !memoryScopeReady || preferencesUnavailable || controlsUnavailable
  )
  const pauseControlDisabled = memoryBusy || !memoryScopeReady || controlsUnavailable
  const weakPointControlDisabled = (
    memoryBusy || !memoryScopeReady || controlsUnavailable || weakPointsUnavailable
  )

  const handlePrefDocChange = (nextDoc) => {
    memoryAbortRef.current?.abort()
    draftAbortRef.current?.abort()
    memoryRequestSeq.current += 1
    draftRequestSeq.current += 1
    prefDocRef.current = nextDoc
    setPrefDoc(nextDoc)
    setLoadedPrefDoc(null)
    setMemoryPrefs(null)
    setMemoryOverview(null)
    setPrefForm({ ...EMPTY_PREF_FORM })
    setDraftResult(null)
    setMemoryActionError(null)
    setMemoryActionNotice(null)
    setMemoryLoadError(null)
    setMemoryScopeLoading(true)
    setMemoryBusy(false)
  }

  const handleGenerateDraft = async () => {
    const targetDoc = prefDoc
    if (!draftSentence.trim() || prefControlsDisabled) return
    draftAbortRef.current?.abort()
    const controller = new AbortController()
    draftAbortRef.current = controller
    const seq = ++draftRequestSeq.current
    const panelSeq = memoryRequestSeq.current
    setMemoryActionError(null)
    setMemoryActionNotice(null)
    setMemoryBusy(true)
    try {
      const result = await parseMemoryPreferenceDraft(
        draftSentence.trim(),
        'default_user',
        { signal: controller.signal },
      )
      if (
        controller.signal.aborted
        || seq !== draftRequestSeq.current
        || panelSeq !== memoryRequestSeq.current
        || prefDocRef.current !== targetDoc
      ) {
        return
      }
      setDraftResult(result)
      if (!result.needs_manual_selection && result.draft) {
        setPrefForm(prev => ({
          ...prev,
          ...result.draft,
        }))
      }
    } catch (err) {
      if (
        controller.signal.aborted
        || seq !== draftRequestSeq.current
        || prefDocRef.current !== targetDoc
      ) {
        return
      }
      setMemoryActionError(err.message)
    } finally {
      if (seq === draftRequestSeq.current) {
        setMemoryBusy(false)
      }
    }
  }

  const handleConfirmSavePreferences = async () => {
    const targetDoc = prefDoc
    if (
      prefControlsDisabled
      || !memoryPrefs
      || loadedPrefDoc !== targetDoc
      || (memoryPrefs.document_id || '') !== targetDoc
    ) {
      return
    }
    setMemoryActionError(null)
    setMemoryActionNotice(null)
    const setPreferences = {}
    const unsetKeys = []
    const activeScope = targetDoc
      ? memoryPrefs.explicit_document || {}
      : memoryPrefs.explicit_global || {}
    for (const key of PREFERENCE_FORM_KEYS) {
      const nextVal = (prefForm[key] || '').trim()
      const prevVal = typeof activeScope[key]?.value === 'string'
        ? activeScope[key].value.trim()
        : ''
      if (nextVal === prevVal) continue
      if (nextVal) {
        setPreferences[key] = nextVal
      } else if (activeScope[key]) {
        unsetKeys.push(key)
      }
    }
    if (Object.keys(setPreferences).length === 0 && unsetKeys.length === 0) {
      setMemoryActionError(
        Object.keys(activeScope).length > 0
          ? '当前偏好未发生变化，请先修改或清除至少一项偏好后再保存。'
          : '请先选择或填写至少一项偏好，再确认保存。',
      )
      return
    }
    const scope = targetDoc ? 'document' : 'global'
    const docId = targetDoc || null
    setMemoryBusy(true)
    try {
      await submitMemoryMutation(['save_preferences', targetDoc], updateMemoryPreferences, {
        scope,
        document_id: docId,
        expected_revision: memoryPrefs.revision ?? 0,
        set_preferences: setPreferences,
        unset_keys: unsetKeys,
        expires_at: null,
      })
      if (prefDocRef.current !== targetDoc) return
      setDraftResult(null)
      setDraftSentence('')
      setMemoryActionNotice('学习偏好已保存并生效。')
      setPlanRefreshTick(tick => tick + 1)
      await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
    } catch (err) {
      if (prefDocRef.current !== targetDoc) return
      setMemoryActionError(err.message || '保存学习偏好失败，请稍后重试。')
      if (err.status === 409) {
        await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
      }
    } finally {
      if (prefDocRef.current === targetDoc) {
        setMemoryBusy(false)
      }
    }
  }

  const handleClearExplicitPreferences = async () => {
    const targetDoc = prefDoc
    if (
      clearPrefsDisabled
      || !memoryPrefs
      || !memoryOverview
      || loadedPrefDoc !== targetDoc
      || (memoryOverview.document_id || '') !== targetDoc
    ) {
      return
    }
    setMemoryActionError(null)
    setMemoryActionNotice(null)
    const clearScope = targetDoc ? 'document' : 'global'
    const clearDoc = targetDoc || null
    setMemoryBusy(true)
    try {
      await submitMemoryMutation(['clear_preferences', targetDoc], updateMemoryControls, {
        expected_revision: memoryOverview.control_revision ?? 0,
        expected_preference_revision: (
          memoryPrefs.revision ?? memoryOverview.preference_revision ?? 0
        ),
        clear_explicit_preferences_scope: clearScope,
        clear_document_id: clearDoc,
      })
      if (prefDocRef.current !== targetDoc) return
      setDraftResult(null)
      setMemoryActionNotice('已清除当前作用域的主动偏好（原始学习历史已保留）。')
      setPlanRefreshTick(tick => tick + 1)
      await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
    } catch (err) {
      if (prefDocRef.current !== targetDoc) return
      setMemoryActionError(err.message || '清除主动偏好失败，请稍后重试。')
      if (err.status === 409) {
        await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
      }
    } finally {
      if (prefDocRef.current === targetDoc) {
        setMemoryBusy(false)
      }
    }
  }

  const handleToggleDocumentPause = async () => {
    const targetDoc = prefDoc
    if (
      !targetDoc
      || pauseControlDisabled
      || !memoryOverview
      || loadedPrefDoc !== targetDoc
      || (memoryOverview.document_id || '') !== targetDoc
    ) {
      return
    }
    setMemoryActionError(null)
    setMemoryActionNotice(null)
    const paused = Boolean(memoryOverview.personalization_paused)
    setMemoryBusy(true)
    try {
      await submitMemoryMutation(['toggle_pause', targetDoc], updateMemoryControls, {
        expected_revision: memoryOverview.control_revision ?? 0,
        pause_document_id: paused ? null : targetDoc,
        resume_document_id: paused ? targetDoc : null,
      })
      if (prefDocRef.current !== targetDoc) return
      setMemoryActionNotice(
        paused
          ? `已恢复《${targetDoc}》的个性化推荐。`
          : `已暂停《${targetDoc}》的个性化推荐（原始学习历史已保留）。`,
      )
      setPlanRefreshTick(tick => tick + 1)
      await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
    } catch (err) {
      if (prefDocRef.current !== targetDoc) return
      setMemoryActionError(err.message || '更新文档个性化状态失败，请稍后重试。')
      if (err.status === 409) {
        await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
      }
    } finally {
      if (prefDocRef.current === targetDoc) {
        setMemoryBusy(false)
      }
    }
  }

  const handleToggleWeakPointIgnore = async (item) => {
    const targetDoc = prefDoc
    if (
      weakPointControlDisabled
      || !memoryOverview
      || loadedPrefDoc !== targetDoc
      || (memoryOverview.document_id || '') !== targetDoc
    ) {
      return
    }
    setMemoryActionError(null)
    setMemoryActionNotice(null)
    const isIgnored = item.status === 'ignored'
    const ref = buildWeakPointActionRef(item, targetDoc)
    const itemSlotId = ref.point_id || `${ref.document_id ?? '__global__'}:${ref.point || item.point}`
    const displayPoint = item.display_point || item.point
    setMemoryBusy(true)
    try {
      await submitMemoryMutation(['toggle_weak_point', targetDoc, itemSlotId], updateMemoryControls, {
        expected_revision: memoryOverview.control_revision ?? 0,
        ignore_weak_points: isIgnored ? [] : [ref],
        restore_weak_points: isIgnored ? [ref] : [],
      })
      if (prefDocRef.current !== targetDoc) return
      setMemoryActionNotice(
        isIgnored
          ? `已恢复弱点「${displayPoint}」的推荐。`
          : `已忽略弱点「${displayPoint}」（原始学习历史已保留，不计为答对）。`,
      )
      setPlanRefreshTick(tick => tick + 1)
      await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
    } catch (err) {
      if (prefDocRef.current !== targetDoc) return
      setMemoryActionError(err.message || '更新弱点推荐状态失败，请稍后重试。')
      if (err.status === 409) {
        await Promise.all([loadMemoryPanel(targetDoc), refreshDueReviews()])
      }
    } finally {
      if (prefDocRef.current === targetDoc) {
        setMemoryBusy(false)
      }
    }
  }

  if (loading) return null
  return (
    <>
      {/* ── 学习偏好与记忆管理（Stage F） ──────────────────────── */}
      {(memoryPrefs || memoryOverview || memoryPanelEverLoaded || memoryLoadError) && (
        <section className="dash-card memory-control-card" aria-label="学习偏好与记忆管理">
          <div className="memory-header-row">
            <div>
              <h3>学习偏好与记忆管理</h3>
              <p className="card-desc">
                区分「你设置的」「根据练习推断」「历史来源未知」；暂停或忽略仅影响个性化推荐，不会删除你的原始学习历史。
              </p>
            </div>
            <label className="memory-scope-select">
              <span>作用域</span>
              <select
                aria-label="学习偏好作用域"
                value={prefDoc}
                onChange={e => handlePrefDocChange(e.target.value)}
              >
                <option value="">全局默认偏好</option>
                {documents.map(doc => (
                  <option key={doc} value={doc}>
                    文档：{doc}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {memoryScopeLoading && (
            <div className="memory-alert memory-alert-ok" role="status">
              正在加载当前作用域的学习偏好…
            </div>
          )}
          {memoryLoadError && (
            <div className="memory-alert memory-alert-error" role="alert">
              <span>{memoryLoadError}</span>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  loadMemoryPanel(prefDoc)
                  refreshDueReviews()
                }}
              >
                重试加载
              </button>
            </div>
          )}
          {!memoryLoadError && memoryDegraded && (
            <div className="memory-alert memory-alert-error" role="alert">
              <span>
                {memoryUnavailableLabels.length > 0
                  ? `以下数据暂不可用（${memoryUnavailableLabels.join('、')}），当前显示并非真实空状态，依赖这些数据的操作已暂时禁用。`
                  : '部分学习记忆数据暂不可用，当前显示并非真实空状态，相关操作已暂时禁用。'}
              </span>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  loadMemoryPanel(prefDoc)
                  refreshDueReviews()
                }}
              >
                重试加载
              </button>
            </div>
          )}
          {memoryActionError && (
            <div className="memory-alert memory-alert-error" role="alert">
              {memoryActionError}
            </div>
          )}
          {memoryActionNotice && (
            <div className="memory-alert memory-alert-ok" role="status">
              {memoryActionNotice}
            </div>
          )}

          {/* 当前生效偏好与来源标注 */}
          {preferencesUnavailable ? (
            <p className="card-empty">
              学习偏好存储暂不可用，当前并非未设置状态，已暂时禁用保存与清除操作。
            </p>
          ) : (
            <div className="pref-summary-grid">
              {Object.entries(memoryPrefs?.effective || {}).map(([key, info]) => (
                <div key={key} className="pref-summary-item">
                  <div className="pref-summary-top">
                    <strong>{PREF_LABELS[key] || key}</strong>
                    <span className={`pref-source-badge source-${info.source}`}>
                      {info.source_label || info.source}
                    </span>
                  </div>
                  <div className="pref-summary-val">{info.value || '未设置'}</div>
                  <div className="pref-summary-reason">{info.effective_reason}</div>
                </div>
              ))}
            </div>
          )}

          {/* 一句话生成未保存草稿 */}
          <div className="pref-draft-box">
            <label htmlFor="pref-draft-input">从一句话生成未保存草稿（需确认后才生效）</label>
            <div className="pref-draft-row">
              <input
                id="pref-draft-input"
                type="text"
                value={draftSentence}
                disabled={prefControlsDisabled}
                onChange={e => setDraftSentence(e.target.value)}
                placeholder="例如：以后用 C++ 举例，答题先提示"
                maxLength={500}
              />
              <button
                type="button"
                className="btn-secondary"
                disabled={prefControlsDisabled || !draftSentence.trim()}
                onClick={handleGenerateDraft}
              >
                生成草稿
              </button>
            </div>
            {draftResult && (
              <div className="pref-draft-preview" role="status">
                {draftResult.needs_manual_selection ? (
                  <span>{draftResult.reason || '请使用下方选项手动选择。'}</span>
                ) : (
                  <span>
                    未保存草稿已填入下方表单（{draftResult.matched_rules.join('，')}），请核对后点击「确认保存偏好」。
                  </span>
                )}
              </div>
            )}
          </div>

          {/* 手动偏好表单 */}
          <div className="pref-form-grid">
            <label>
              <span>回答语言</span>
              <select
                aria-label="回答语言"
                value={prefForm.language}
                disabled={prefControlsDisabled}
                onChange={e => setPrefForm(prev => ({ ...prev, language: e.target.value }))}
              >
                <option value="">跟随默认/全局</option>
                <option value="zh">中文 (zh)</option>
                <option value="en">英文 (en)</option>
                <option value="bilingual">中英双语 (bilingual)</option>
              </select>
            </label>
            <label>
              <span>示例语言</span>
              <select
                aria-label="示例语言"
                value={prefForm.example_language}
                disabled={prefControlsDisabled}
                onChange={e => setPrefForm(prev => ({ ...prev, example_language: e.target.value }))}
              >
                <option value="">不限</option>
                <option value="python">Python</option>
                <option value="cpp">C++</option>
                <option value="java">Java</option>
                <option value="javascript">JavaScript</option>
                <option value="typescript">TypeScript</option>
                <option value="go">Go</option>
                <option value="rust">Rust</option>
                <option value="c">C</option>
                <option value="sql">SQL</option>
              </select>
            </label>
            <label>
              <span>讲解方式</span>
              <select
                aria-label="讲解方式"
                value={prefForm.explanation_style}
                disabled={prefControlsDisabled}
                onChange={e => setPrefForm(prev => ({ ...prev, explanation_style: e.target.value }))}
              >
                <option value="">不限</option>
                <option value="hint_first">答题先提示 (hint_first)</option>
                <option value="concise">简洁扼要 (concise)</option>
                <option value="step_by_step">分步讲解 (step_by_step)</option>
                <option value="example_first">先举例子 (example_first)</option>
              </select>
            </label>
            <label>
              <span>默认难度</span>
              <select
                aria-label="默认难度"
                value={prefForm.difficulty}
                disabled={prefControlsDisabled}
                onChange={e => setPrefForm(prev => ({ ...prev, difficulty: e.target.value }))}
              >
                <option value="">不覆盖</option>
                <option value="easy">基础 (easy)</option>
                <option value="medium">中等 (medium)</option>
                <option value="hard">进阶 (hard)</option>
              </select>
            </label>
            <label>
              <span>默认题型</span>
              <select
                aria-label="默认题型"
                value={prefForm.question_type}
                disabled={prefControlsDisabled}
                onChange={e => setPrefForm(prev => ({ ...prev, question_type: e.target.value }))}
              >
                <option value="">不覆盖</option>
                <option value="choice">选择题 (choice)</option>
                <option value="true_false">判断题 (true_false)</option>
                <option value="short_answer">简答题 (short_answer)</option>
              </select>
            </label>
            <label>
              <span>短期学习目标（最多 160 字）</span>
              <input
                aria-label="短期学习目标"
                type="text"
                maxLength={160}
                value={prefForm.learning_goal}
                disabled={prefControlsDisabled}
                onChange={e => setPrefForm(prev => ({ ...prev, learning_goal: e.target.value }))}
                placeholder="仅用于学习界面展示，不拼入系统指令"
              />
            </label>
          </div>

          <div className="pref-actions-row">
            <button
              type="button"
              className="btn-primary"
              disabled={prefControlsDisabled}
              onClick={handleConfirmSavePreferences}
            >
              确认保存偏好
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={clearPrefsDisabled}
              onClick={handleClearExplicitPreferences}
            >
              清除主动偏好
            </button>
            {prefDoc && memoryOverview && memoryScopeReady && (
              <button
                type="button"
                className="btn-secondary"
                disabled={pauseControlDisabled}
                onClick={handleToggleDocumentPause}
              >
                {memoryOverview.personalization_paused ? '恢复本文档个性化' : '暂停本文档个性化'}
              </button>
            )}
          </div>

          {/* 有界弱点控制列表 */}
          {memoryScopeReady && weakPointsUnavailable && (
            <div className="memory-weak-controls">
              <h4>记忆弱点与推荐控制（保留原始历史，不导出原答正文）</h4>
              <p className="card-empty">
                薄弱知识点或记忆控制状态暂不可用，无法确认当前为空，已暂时禁用弱点控制操作。
              </p>
            </div>
          )}
          {memoryScopeReady && !weakPointsUnavailable && memoryOverview && Array.isArray(memoryOverview.weak_points) && memoryOverview.weak_points.length > 0 && (
            <div className="memory-weak-controls">
              <h4>记忆弱点与推荐控制（保留原始历史，不导出原答正文）</h4>
              <ul className="memory-weak-list">
                {memoryOverview.weak_points.map(item => {
                  const displayPoint = item.display_point || item.point
                  const ignoreBadge = weakPointIgnoreBadge(item)
                  return (
                    <li key={weakPointRowKey(item)} className="memory-weak-row">
                      <div>
                        <strong>{item.point_truncated ? `${displayPoint}…` : displayPoint}</strong>
                        <span className={`pref-source-badge status-${item.status}`}>
                          {item.status === 'ignored' ? '已忽略' : item.status === 'resolved' ? '已解决' : '生效中'}
                        </span>
                        <span className="pref-source-badge">
                          {weakPointSourceLabel(item)}
                        </span>
                        {ignoreBadge && (
                          <span className="pref-source-badge">
                            {ignoreBadge}
                          </span>
                        )}
                        <div className="pref-summary-reason">
                          {item.error_count == null ? '错题统计暂不可用' : `出现 ${item.error_count} 次`}
                          {memoryOverview?.source_status?.review_schedule === 'unavailable'
                            ? ' · 复习计划暂不可用'
                            : item.next_due
                              ? ` · 下次到期 ${item.next_due}`
                              : ''}
                          {` · ${item.recommendation_reason}`}
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={weakPointControlDisabled}
                        onClick={() => handleToggleWeakPointIgnore(item)}
                      >
                        {item.status === 'ignored' ? '恢复推荐' : '忽略弱点'}
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>
          )}
        </section>
      )}

      {/* ── 下一步学习计划与策略回放观察（Stage I，只读独立面板） ── */}
      <NextStepPlanPanel
        key={prefDoc}
        documentId={prefDoc || null}
        refreshKey={`${memoryOverview?.control_revision ?? ''}:${memoryPrefs?.revision ?? ''}:${planRefreshTick}`}
      />
    </>
  )
}
