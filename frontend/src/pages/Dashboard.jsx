import { useState, useEffect, useCallback, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  createIdempotencyKey,
  getDueReviews,
  getMemoryOverview,
  getMemoryPreferences,
  getModelUsage,
  getUserProfile,
  getUserSessions,
  getDocuments,
  getWrongQuestions,
  parseMemoryPreferenceDraft,
  updateMemoryControls,
  updateMemoryPreferences,
} from '../api/client'
import {
  createWrongQuestionQuizRecovery,
  readQuizRecovery,
  sameQuizIntent,
  writeQuizRecovery,
} from '../state/quizRecovery'
import { submitMemoryMutation } from '../state/memoryMutations'
import NextStepPlanPanel from '../components/NextStepPlanPanel'
import './Dashboard.css'

/* ═══════════════════════════════════════════════════════════════════
   Dashboard — 学习评估仪表盘

   - SVG 雷达图：各学习材料掌握度
   - SVG 折线图：学习趋势（正确率随时间变化）
   - 薄弱知识点列表
   - 错题本（选择文档查看）
   ═══════════════════════════════════════════════════════════════════ */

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

export default function Dashboard() {
  const navigate = useNavigate()
  const [profile, setProfile] = useState(null)
  const [dueReviews, setDueReviews] = useState([])
  const [modelUsage, setModelUsage] = useState(null)
  const [sessions, setSessions] = useState([])
  const [documents, setDocuments] = useState([])
  const [wrongDoc, setWrongDoc] = useState('')
  const [wrongQuestions, setWrongQuestions] = useState(null)
  const [loading, setLoading] = useState(true)
  const [noProfile, setNoProfile] = useState(false)
  const [wrongLoading, setWrongLoading] = useState(false)
  const [wrongError, setWrongError] = useState(null)
  const [practiceError, setPracticeError] = useState(null)
  const [practiceConflict, setPracticeConflict] = useState(null)
  const [lastPracticeTarget, setLastPracticeTarget] = useState(null)
  const [planRefreshTick, setPlanRefreshTick] = useState(0)
  const [error, setError] = useState(null)
  const [partialError, setPartialError] = useState(null)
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
  const [sourceStatus, setSourceStatus] = useState({
    documents: 'loading',
    sessions: 'loading',
    profile: 'loading',
    reviews: 'loading',
  })
  const dashboardRequestId = useRef(0)
  const dueReviewsRequestId = useRef(0)
  const wrongRequestId = useRef(0)
  const memoryRequestSeq = useRef(0)
  const memoryAbortRef = useRef(null)
  const draftRequestSeq = useRef(0)
  const draftAbortRef = useRef(null)
  const prefDocRef = useRef(prefDoc)
  prefDocRef.current = prefDoc

  /* ── 加载数据 ──────────────────────────────────────────────────── */
  const loadDashboard = useCallback(async () => {
    const requestId = ++dashboardRequestId.current
    dueReviewsRequestId.current += 1
    setLoading(true)
    setError(null)
    setPartialError(null)
    setSourceStatus({
      documents: 'loading',
      sessions: 'loading',
      profile: 'loading',
      reviews: 'loading',
    })
    setDocuments([])
    setSessions([])
    setProfile(null)
    setNoProfile(false)
    wrongRequestId.current += 1
    setWrongDoc('')
    setWrongQuestions(null)
    setWrongLoading(false)
    setWrongError(null)
    setPracticeError(null)
    setPracticeConflict(null)
    setLastPracticeTarget(null)
    const sources = [
      {
        key: 'documents',
        label: '文档列表',
        load: getDocuments,
        apply: data => {
          if (!data || !Array.isArray(data.documents)) {
            throw new Error('响应格式无效')
          }
          const ids = data.documents.map(doc =>
            typeof doc === 'string' ? doc : doc?.document_id,
          )
          if (ids.some(id => typeof id !== 'string' || !id.trim())) {
            throw new Error('文档标识无效')
          }
          setDocuments([...new Set(ids)])
        },
      },
      {
        key: 'sessions',
        label: '学习记录',
        load: getUserSessions,
        apply: data => {
          if (!Array.isArray(data)) throw new Error('响应格式无效')
          setSessions(data)
        },
      },
      {
        key: 'profile',
        label: '学习画像',
        load: getUserProfile,
        apply: data => {
          if (data !== null && (typeof data !== 'object' || Array.isArray(data))) {
            throw new Error('响应格式无效')
          }
          setProfile(data)
          setNoProfile(!data)
        },
      },
      {
        key: 'reviews',
        label: '复习安排',
        // 辅助数据：只有它（还可能是空队列）构不成一份报告，所以它的成败
        // 不参与"全部数据源失败"的判定，失败时只作为部分失败提示。
        auxiliary: true,
        load: getDueReviews,
        apply: data => {
          if (!data || !Array.isArray(data.items)) throw new Error('响应格式无效')
          setDueReviews(data.items)
        },
      },
    ]
    try {
      const results = await Promise.allSettled(sources.map(source => source.load()))
      if (requestId !== dashboardRequestId.current) return

      const failures = []
      let coreFailures = 0
      const nextStatus = {
        documents: 'failed', sessions: 'failed', profile: 'failed', reviews: 'failed',
      }
      const recordFailure = (index, text) => {
        failures.push(text)
        if (!sources[index].auxiliary) coreFailures += 1
      }
      results.forEach((result, index) => {
        if (result.status === 'fulfilled') {
          try {
            sources[index].apply(result.value)
            nextStatus[sources[index].key] = 'available'
            return
          } catch (validationError) {
            recordFailure(index, `${sources[index].label}（${validationError.message}）`)
            return
          }
        }
        const message = result.reason?.message
        recordFailure(index, message
          ? `${sources[index].label}（${message}）`
          : sources[index].label)
      })
      setSourceStatus(nextStatus)

      if (coreFailures === sources.filter(source => !source.auxiliary).length) {
        setError(`全部数据源加载失败：${failures.join('、')}`)
      } else if (failures.length > 0) {
        setPartialError(`部分数据加载失败：${failures.join('、')}`)
      }
    } finally {
      if (requestId === dashboardRequestId.current) setLoading(false)
    }
  }, [])

  // 用量不是学习数据：独立加载、失败就不显示，不参与学习报告的成败判定。
  useEffect(() => {
    let active = true
    getModelUsage()
      .then(data => {
        if (active && data && Array.isArray(data.operations)) setModelUsage(data)
      })
      .catch(() => {})
    return () => { active = false }
  }, [])

  useEffect(() => {
    loadDashboard()
    return () => {
      dashboardRequestId.current += 1
    }
  }, [loadDashboard])

  const refreshDueReviews = useCallback(async () => {
    const requestId = ++dueReviewsRequestId.current
    try {
      const data = await getDueReviews()
      if (requestId !== dueReviewsRequestId.current) return
      if (!data || !Array.isArray(data.items)) {
        throw new Error('响应格式无效')
      }
      setDueReviews(data.items)
      setSourceStatus(prev => ({ ...prev, reviews: 'available' }))
    } catch {
      if (requestId !== dueReviewsRequestId.current) return
      setSourceStatus(prev => ({ ...prev, reviews: 'failed' }))
    }
  }, [])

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

  /* ── 加载错题本 ────────────────────────────────────────────────── */
  const loadWrongQuestions = useCallback(async (documentId) => {
    const requestId = ++wrongRequestId.current
    setWrongLoading(true)
    setWrongError(null)
    setPracticeError(null)
    try {
      const data = await getWrongQuestions(documentId)
      if (requestId !== wrongRequestId.current) return
      setWrongQuestions(data)
    } catch (err) {
      if (requestId !== wrongRequestId.current) return
      setWrongQuestions(null)
      setWrongError(err.message)
    } finally {
      if (requestId === wrongRequestId.current) setWrongLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!wrongDoc) {
      wrongRequestId.current += 1
      setWrongQuestions(null)
      setWrongError(null)
      setPracticeError(null)
      setWrongLoading(false)
      return
    }
    loadWrongQuestions(wrongDoc)
  }, [loadWrongQuestions, wrongDoc])

  const launchWrongQuestionPractice = (
    documentId,
    dueTargetId = null,
    existingIdempotencyKey = null,
  ) => {
    if (!documentId) return
    setPracticeError(null)
    const idempotencyKey = existingIdempotencyKey || createIdempotencyKey()
    setLastPracticeTarget({
      documentId,
      dueTargetId: dueTargetId || null,
      idempotencyKey,
    })
    try {
      const candidate = createWrongQuestionQuizRecovery(
        documentId,
        idempotencyKey,
        'default_user',
        dueTargetId,
      )
      if (!candidate) {
        throw new Error('无法创建错题重练恢复记录，请刷新页面后重试')
      }
      const currentRecovery = readQuizRecovery()
      // 与 Quiz.handleStart / Adaptive.handleStart 一致：同一个还没建立会话的
      // 意图必须沿用原来的幂等键。换新键服务端会按新键再建一个持久会话，旧的
      // 被孤儿化但仍占容量，答完后学习历史还会多出一条记录。
      const reusable = Boolean(
        currentRecovery
        && !currentRecovery.session
        && sameQuizIntent(currentRecovery.intent, candidate.intent)
      )
      const nextRecovery = reusable ? currentRecovery : candidate
      if (currentRecovery && !reusable) {
        setPracticeConflict({ currentRecovery, nextRecovery })
        return
      }
      if (!writeQuizRecovery(nextRecovery)) {
        throw new Error('浏览器无法保存重练进度，请检查存储权限后重试')
      }
      navigate('/quiz')
    } catch (err) {
      setPracticeError(err.message)
    }
  }

  const handleRepractice = () => {
    launchWrongQuestionPractice(wrongDoc)
  }

  const handleDueReviewPractice = (item) => {
    if (!item?.document_id || !item?.target_id) return
    launchWrongQuestionPractice(item.document_id, item.target_id)
  }

  const handleRetryPractice = () => {
    if (lastPracticeTarget?.documentId) {
      launchWrongQuestionPractice(
        lastPracticeTarget.documentId,
        lastPracticeTarget.dueTargetId,
        lastPracticeTarget.idempotencyKey,
      )
      return
    }
    handleRepractice()
  }

  const handleWrongDocumentChange = (event) => {
    const nextDocument = event.target.value
    wrongRequestId.current += 1
    setPracticeError(null)
    setPracticeConflict(null)
    setLastPracticeTarget(null)
    setWrongQuestions(null)
    setWrongError(null)
    setWrongLoading(Boolean(nextDocument))
    setWrongDoc(nextDocument)
  }

  const continueCurrentPractice = () => {
    setPracticeConflict(null)
    setPracticeError(null)
    navigate('/quiz')
  }

  const replaceCurrentPractice = () => {
    const nextRecovery = practiceConflict?.nextRecovery
    if (!nextRecovery) return
    setPracticeError(null)
    if (!writeQuizRecovery(nextRecovery)) {
      setPracticeError('浏览器无法保存重练进度；当前练习仍已保留，请检查存储权限后重试')
      return
    }
    setPracticeConflict(null)
    navigate('/quiz')
  }

  const recoveryLabel = (recovery) => {
    if (!recovery) return ''
    const request = recovery.intent.request
    return `${request.document_id} / ${
      recovery.intent.kind === 'standard'
        ? request.description
        : request.due_target_id ? '到期复习' : '错题重练'
    }`
  }

  /* ── 衍生数据 ──────────────────────────────────────────────────── */
  const documentsAvailable = sourceStatus.documents === 'available'
  const sessionsAvailable = sourceStatus.sessions === 'available'
  const profileAvailable = sourceStatus.profile === 'available'
  const reviewsAvailable = sourceStatus.reviews === 'available'
  const mastery = profileAvailable ? profile?.topic_mastery || {} : {}
  const masteryEntries = Object.entries(mastery)
  const weakPoints = profileAvailable ? profile?.weak_points || [] : []
  // 归档代表多次历史学习：平均分按 session_count 加权，趋势中保留一个聚合点，
  // 避免归档后 Dashboard 只展示最近几次记录。
  const trendSessions = sessions
    .map(session => session.type === 'archive'
      ? { ...session, correct_rate: session.avg_correct_rate, isArchive: true }
      : session)
    .filter(session => Number.isFinite(Number(session.correct_rate)))
  const scoreSummary = trendSessions.reduce((summary, session) => {
    const weight = session.isArchive ? Math.max(Number(session.session_count) || 0, 0) : 1
    return {
      weightedScore: summary.weightedScore + Number(session.correct_rate) * weight,
      count: summary.count + weight,
    }
  }, { weightedScore: 0, count: 0 })
  const profileAverage = profileAvailable ? profile?.average_correct_rate : null
  const avgScore = typeof profileAverage === 'number' && Number.isFinite(profileAverage)
    ? Math.round(profileAverage * 100)
    : sessionsAvailable && scoreSummary.count
      ? Math.round((scoreSummary.weightedScore / scoreSummary.count) * 100)
      : null

  if (loading) {
    return (
      <div className="dash-page">
        <header className="page-header">
          <h1 className="page-title">学习报告</h1>
        </header>
        <div className="dash-loading">
          <div className="loading-spinner" />
          <p>加载数据中...</p>
        </div>
      </div>
    )
  }

  return (
    <div className="dash-page">
      <header className="page-header">
        <h1 className="page-title">学习报告</h1>
        <p className="page-desc">基于学习记忆的分析：材料掌握度、薄弱知识点、学习趋势与错题回顾。</p>
      </header>

      {partialError && !error && (
        <div className="load-error-state dash-partial-error" role="alert">
          <p className="state-title">部分数据暂不可用</p>
          <p className="state-desc">{partialError}</p>
          <button type="button" className="state-action" onClick={loadDashboard}>
            重新加载
          </button>
        </div>
      )}

      {error ? (
        <div className="load-error-state" role="alert">
          <p className="state-title">无法加载学习报告</p>
          <p className="state-desc">{error}</p>
          <button type="button" className="state-action" onClick={loadDashboard}>
            重新加载
          </button>
        </div>
      ) : !partialError && noProfile && trendSessions.length === 0 ? (
        <div className="dash-empty">
          <div className="empty-icon">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round">
              <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
            </svg>
          </div>
          <p className="empty-title">还没有学习数据</p>
          <p className="empty-desc">完成一次答题练习并 AI 批改后，这里会显示你的学习报告</p>
        </div>
      ) : (
        <>
          {/* ── 概览卡片 ──────────────────────────────────────────── */}
          <div className="stats-row">
            <div className="stat-card">
              <span className="stat-value">
                {profileAvailable ? profile?.total_sessions || 0 : '—'}
              </span>
              <span className="stat-label">学习次数</span>
            </div>
            <div className="stat-card">
              <span className="stat-value">
                {avgScore == null ? '—' : <>{avgScore}<small>%</small></>}
              </span>
              <span className="stat-label">平均正确率</span>
            </div>
            <div className="stat-card">
              <span className="stat-value">{profileAvailable ? masteryEntries.length : '—'}</span>
              <span className="stat-label">学习文档</span>
            </div>
            <div className="stat-card">
              <span className="stat-value">{profileAvailable ? weakPoints.length : '—'}</span>
              <span className="stat-label">薄弱知识点</span>
            </div>
            <div className="stat-card">
              <span className="stat-value">{reviewsAvailable ? dueReviews.length : '—'}</span>
              <span className="stat-label">待复习</span>
            </div>
          </div>

          {/* ── 今日复习 ──────────────────────────────────────────
              调度一直在跑（批改后由 SM-2 更新），此前只喂给模型，
              学习者自己看不到。这里把它读出来。 */}
          {reviewsAvailable && dueReviews.length > 0 && (
            <div className="dash-card review-card">
              <h2 className="card-title">今日复习</h2>
              <p className="card-desc">按遗忘曲线安排，最该复习的排在前面</p>
              <ul className="review-list">
                {dueReviews.slice(0, 8).map(item => (
                  <li
                    className="review-item"
                    key={item.target_id || `${item.document_id || ''}|${item.point}`}
                  >
                    <span className="review-point">{item.point}</span>
                    <span className="review-meta">
                      {item.document_id ? `文档：${item.document_id} · ` : ''}
                      {item.overdue_days > 0 ? `逾期 ${item.overdue_days} 天` : '今天到期'}
                      {item.streak > 0 && ` · 连续答对 ${item.streak} 次`}
                    </span>
                    {item.document_id && item.target_id && (
                      <button
                        type="button"
                        className="state-action review-practice"
                        onClick={() => handleDueReviewPractice(item)}
                      >
                        开始复测
                      </button>
                    )}
                  </li>
                ))}
              </ul>
              {practiceConflict && lastPracticeTarget?.dueTargetId && (
                <section
                  className="practice-intent-conflict"
                  role="region"
                  aria-live="polite"
                  aria-labelledby="due-practice-intent-conflict-title"
                  aria-describedby="due-practice-intent-conflict-desc"
                >
                  <h3 id="due-practice-intent-conflict-title">检测到尚未结束的练习</h3>
                  <p id="due-practice-intent-conflict-desc">
                    开始到期复测会替换浏览器中保存的当前进度。请选择继续当前练习，或明确放弃后开始新的到期复测。
                  </p>
                  <dl>
                    <div>
                      <dt>当前进度</dt>
                      <dd>{recoveryLabel(practiceConflict.currentRecovery)}</dd>
                    </div>
                    <div>
                      <dt>新的复测</dt>
                      <dd>{recoveryLabel(practiceConflict.nextRecovery)}</dd>
                    </div>
                  </dl>
                  <div className="practice-intent-actions">
                    <button type="button" className="state-action" onClick={continueCurrentPractice}>
                      继续当前练习
                    </button>
                    <button type="button" className="state-action danger" onClick={replaceCurrentPractice}>
                      放弃并开始到期复测
                    </button>
                  </div>
                </section>
              )}
              {practiceError && lastPracticeTarget?.dueTargetId && (
                <div className="load-error-state" role="alert">
                  <p className="state-title">无法开始到期复测</p>
                  <p className="state-desc">{practiceError}</p>
                  <button type="button" className="state-action" onClick={handleRetryPractice}>
                    重试
                  </button>
                </div>
              )}
              {dueReviews.length > 8 && (
                <p className="card-desc">还有 {dueReviews.length - 8} 个知识点到期</p>
              )}
            </div>
          )}

          {/* ── 雷达图 + 薄弱知识点 ──────────────────────────────── */}
          <div className="dash-row">
            <div className="dash-card radar-card">
              <h2 className="card-title">材料掌握度</h2>
              {!profileAvailable ? (
                <p className="card-empty">学习画像暂不可用</p>
              ) : masteryEntries.length > 0 ? (
                <RadarChart data={masteryEntries} />
              ) : (
                <p className="card-empty">暂无掌握度数据</p>
              )}
            </div>

            <div className="dash-card weak-card">
              <h2 className="card-title">薄弱知识点</h2>
              {!profileAvailable ? (
                <p className="card-empty">学习画像暂不可用</p>
              ) : weakPoints.length > 0 ? (
                <div className="weak-list">
                  {weakPoints.slice(0, 12).map((wp, i) => (
                    <span key={i} className="weak-tag" style={{ animationDelay: `${i * 0.04}s` }}>
                      {wp}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="card-empty">暂无薄弱知识点</p>
              )}
            </div>
          </div>

          {/* ── 学习趋势折线图 ────────────────────────────────────── */}
          <div className="dash-card trend-card">
            <h2 className="card-title">学习趋势</h2>
            {!sessionsAvailable ? (
              <p className="card-empty">学习记录暂不可用</p>
            ) : trendSessions.length > 1 ? (
              <TrendChart sessions={trendSessions} />
            ) : (
              <p className="card-empty">至少需要 2 次答题记录才能显示趋势</p>
            )}
          </div>

          {/* ── 错题本 ────────────────────────────────────────────── */}
          <div className="dash-card wrong-card">
            <div className="wrong-header">
              <h2 className="card-title">错题本</h2>
              <div className="wrong-actions">
                {wrongQuestions?.total > 0
                  && !wrongLoading
                  && !wrongError
                  && !practiceConflict && (
                  <button
                    type="button"
                    className="state-action wrong-practice"
                    onClick={handleRepractice}
                  >
                    {`开始重练（${wrongQuestions.total}）`}
                  </button>
                )}
                <select
                  className="wrong-select"
                  aria-label="错题文档"
                  value={wrongDoc}
                  onChange={handleWrongDocumentChange}
                  disabled={!documentsAvailable}
                >
                  <option value="">-- 选择文档 --</option>
                  {documents.map(d => <option key={d} value={d}>{d}</option>)}
                </select>
              </div>
            </div>

            {wrongLoading && <div className="loading-spinner small" />}

            {!documentsAvailable && (
              <p className="card-empty">文档列表暂不可用，暂时无法查看错题</p>
            )}

            {practiceConflict && !lastPracticeTarget?.dueTargetId && !wrongLoading && !wrongError && (
              <section
                className="practice-intent-conflict"
                role="region"
                aria-live="polite"
                aria-labelledby="practice-intent-conflict-title"
                aria-describedby="practice-intent-conflict-desc"
              >
                <h3 id="practice-intent-conflict-title">检测到尚未结束的练习</h3>
                <p id="practice-intent-conflict-desc">
                  开始错题重练会替换浏览器中保存的当前进度。请选择继续当前练习，或明确放弃后开始新的错题重练。
                </p>
                <dl>
                  <div>
                    <dt>当前进度</dt>
                    <dd>{recoveryLabel(practiceConflict.currentRecovery)}</dd>
                  </div>
                  <div>
                    <dt>新的重练</dt>
                    <dd>{recoveryLabel(practiceConflict.nextRecovery)}</dd>
                  </div>
                </dl>
                <div className="practice-intent-actions">
                  <button type="button" className="state-action" onClick={continueCurrentPractice}>
                    继续当前练习
                  </button>
                  <button type="button" className="state-action danger" onClick={replaceCurrentPractice}>
                    放弃并开始错题重练
                  </button>
                </div>
              </section>
            )}

            {wrongError && !wrongLoading && (
              <div className="load-error-state" role="alert">
                <p className="state-title">无法加载错题</p>
                <p className="state-desc">{wrongError}</p>
                <button
                  type="button"
                  className="state-action"
                  onClick={() => loadWrongQuestions(wrongDoc)}
                >
                  重新加载
                </button>
              </div>
            )}

            {practiceError && !lastPracticeTarget?.dueTargetId && !wrongLoading && !wrongError && (
              <div className="load-error-state" role="alert">
                <p className="state-title">无法开始错题重练</p>
                <p className="state-desc">{practiceError}</p>
                <button type="button" className="state-action" onClick={handleRetryPractice}>
                  重试
                </button>
              </div>
            )}

            {wrongQuestions && !wrongLoading && !wrongError && !practiceError && (
              wrongQuestions.total === 0 ? (
                <p className="card-empty">该文档暂无错题</p>
              ) : (
                <div className="wrong-list">
                  {wrongQuestions.entries.map((entry, idx) => (
                    <div key={entry.entry_id} className="wrong-item" style={{ animationDelay: `${idx * 0.05}s` }}>
                      <div className="wi-header">
                        <span className="wi-index">#{idx + 1}</span>
                        {entry.knowledge_gap && <span className="wi-gap">{entry.knowledge_gap}</span>}
                      </div>
                      <p className="wi-question">{entry.question}</p>
                      <div className="wi-answers">
                        <div className="wi-answer wrong">
                          <span className="wi-label">你的答案</span>
                          <span>{entry.user_answer}</span>
                        </div>
                        <div className="wi-answer correct">
                          <span className="wi-label">正确答案</span>
                          <span>{entry.correct_answer}</span>
                        </div>
                      </div>
                      <p className="wi-explain">{entry.explanation}</p>
                    </div>
                  ))}
                </div>
              )
            )}

            {documentsAvailable && !wrongDoc && !wrongLoading && (
              <p className="card-empty">选择文档查看错题</p>
            )}
          </div>
        </>
      )}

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

      {/* ── 模型用量 ──────────────────────────────────────────────
          放在学习报告之外、默认折叠：它回答"哪个功能费 token"，
          是次要的运维信息，不该压过学习结果。 */}
      {modelUsage && modelUsage.totals?.calls > 0 && (
        <details className="dash-card usage-card">
          <summary>模型用量 · 自后端本次启动以来</summary>
          <div className="usage-table-wrap">
            <table className="usage-table">
              <thead>
                <tr>
                  <th scope="col">功能</th>
                  <th scope="col">调用次数</th>
                  <th scope="col">对话 tokens</th>
                  <th scope="col">向量 tokens</th>
                </tr>
              </thead>
              <tbody>
                {modelUsage.operations.map(row => (
                  <tr key={row.key}>
                    <th scope="row">{row.label}</th>
                    <td>{formatCount(row.calls)}</td>
                    <td>{formatCount(row.chat_tokens)}</td>
                    <td>{formatCount(row.embedding_tokens)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="card-desc">
            只统计服务商返回的 token 数，不估算金额；知识库服务的调用不在其中。
            {modelUsage.totals.calls_without_usage > 0
              && ` 另有 ${modelUsage.totals.calls_without_usage} 次调用服务商未返回用量，未计入。`}
          </p>
        </details>
      )}
    </div>
  )
}

function formatCount(value) {
  return Number.isFinite(value) ? value.toLocaleString('zh-CN') : '—'
}

const PREF_LABELS = {
  language: '回答语言',
  example_language: '示例语言',
  explanation_style: '讲解方式',
  difficulty: '难度偏好',
  question_type: '题型偏好',
  learning_goal: '学习目标',
}


/* ═══════════════════════════════════════════════════════════════════
   RadarChart — SVG 雷达图组件
   ═══════════════════════════════════════════════════════════════════ */

function RadarChart({ data }) {
  const size = 260
  const cx = size / 2
  const cy = size / 2
  const levels = 4                      // 同心圆层数
  const maxR = 100                      // 最大半径
  const n = data.length

  // 保证至少 3 个轴（不足时填充）
  const padded = n >= 3 ? data : [...data, ...Array(3 - n).fill(['', 0])]
  const count = padded.length
  const angleStep = (2 * Math.PI) / count

  // 数据点 → 坐标
  const getPoint = (value, i) => {
    const angle = angleStep * i - Math.PI / 2
    const r = value * maxR
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)]
  }

  // 同心网格
  const gridLevels = Array.from({ length: levels }, (_, l) => {
    const r = maxR * ((l + 1) / levels)
    const points = Array.from({ length: count }, (_, i) => {
      const angle = angleStep * i - Math.PI / 2
      return `${cx + r * Math.cos(angle)},${cy + r * Math.sin(angle)}`
    }).join(' ')
    return points
  })

  // 数据多边形
  const dataPoints = padded.map(([, val], i) => getPoint(Math.min(val, 1), i))
  const dataPolygon = dataPoints.map(p => p.join(',')).join(' ')

  return (
    <div className="radar-wrapper">
      <svg viewBox={`0 0 ${size} ${size}`} className="radar-svg">
        {/* 同心网格 */}
        {gridLevels.map((pts, i) => (
          <polygon key={i} points={pts} className="radar-grid" />
        ))}

        {/* 轴线 */}
        {padded.map(([, ], i) => {
          const [x, y] = getPoint(1, i)
          return <line key={i} x1={cx} y1={cy} x2={x} y2={y} className="radar-axis" />
        })}

        {/* 数据填充 */}
        <polygon points={dataPolygon} className="radar-fill" />
        <polygon points={dataPolygon} className="radar-stroke" />

        {/* 数据点 */}
        {dataPoints.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r="4" className="radar-dot" />
        ))}

        {/* 标签 */}
        {padded.map(([label, val], i) => {
          const angle = angleStep * i - Math.PI / 2
          const lr = maxR + 22
          const lx = cx + lr * Math.cos(angle)
          const ly = cy + lr * Math.sin(angle)
          if (!label) return null
          return (
            <text key={i} x={lx} y={ly} className="radar-label" textAnchor="middle" dominantBaseline="central">
              {label.length > 8 ? label.slice(0, 7) + '…' : label}
              <tspan x={lx} dy="14" className="radar-value">{Math.round(val * 100)}%</tspan>
            </text>
          )
        })}
      </svg>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   TrendChart — SVG 折线图组件
   ═══════════════════════════════════════════════════════════════════ */

function TrendChart({ sessions }) {
  // 按日期正序（最旧在左）
  const sorted = [...sessions].sort((a, b) => (a.date || '').localeCompare(b.date || ''))
  const w = 600, h = 200
  const padL = 48, padR = 20, padT = 20, padB = 36
  const chartW = w - padL - padR
  const chartH = h - padT - padB
  const n = sorted.length

  const getX = (i) => padL + (chartW / (n - 1)) * i
  const getY = (rate) => padT + chartH * (1 - rate)

  const points = sorted.map((s, i) => [getX(i), getY(s.correct_rate || 0)])
  const polyline = points.map(p => p.join(',')).join(' ')

  // 渐变区域
  const areaPath = `M${points[0][0]},${padT + chartH} ${points.map(p => `L${p[0]},${p[1]}`).join(' ')} L${points[n - 1][0]},${padT + chartH} Z`

  return (
    <div className="trend-wrapper">
      <svg viewBox={`0 0 ${w} ${h}`} className="trend-svg">
        <defs>
          <linearGradient id="trendGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--accent-blue)" stopOpacity="0.2" />
            <stop offset="100%" stopColor="var(--accent-blue)" stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* Y 轴刻度线 */}
        {[0, 0.25, 0.5, 0.75, 1].map(v => (
          <g key={v}>
            <line x1={padL} y1={getY(v)} x2={w - padR} y2={getY(v)} className="trend-gridline" />
            <text x={padL - 8} y={getY(v)} className="trend-y-label" textAnchor="end" dominantBaseline="central">
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}

        {/* 渐变区域 */}
        <path d={areaPath} fill="url(#trendGrad)" />

        {/* 折线 */}
        <polyline points={polyline} className="trend-line" />

        {/* 数据点 + X轴标签 */}
        {points.map(([x, y], i) => (
          <g key={i}>
            <title>
              {sorted[i].isArchive
                ? `${sorted[i].session_count} 次历史学习聚合：${Math.round(sorted[i].correct_rate * 100)}%`
                : `${sorted[i].date || '本次学习'}：${Math.round(sorted[i].correct_rate * 100)}%`}
            </title>
            <circle cx={x} cy={y} r="4" className="trend-dot" />
            <text x={x} y={h - 8} className="trend-x-label" textAnchor="middle">
              {(sorted[i].date || '').slice(5)}
            </text>
          </g>
        ))}
      </svg>
    </div>
  )
}
