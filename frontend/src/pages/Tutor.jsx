import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import LessonText from '../components/LessonText'
import TutorTasks from '../components/TutorTasks'
import {
  createIdempotencyKey,
  getDocuments,
  getTutorThreads,
  getTutorTurns,
  streamTutor,
} from '../api/client'
import { saveNote } from '../state/notes'
import { appendQuestion } from '../state/tutorCoaching'
import {
  clearTutorRecovery,
  readTutorRecovery,
  writeTutorRecovery,
} from '../state/tutorRecovery'
import './Tutor.css'

const MODE_OPTIONS = [
  ['guide', '引导学习'],
  ['direct', '直接讲解'],
  ['feynman', '费曼学习'],
  ['exam', '严格测验'],
  ['interview', '模拟面试'],
  ['read', '陪伴阅读'],
  ['diagnose', '错因诊断'],
]

const STARTERS = [
  '先问我几个问题，判断我对这份材料掌握到了什么程度。',
  '我今天只有 20 分钟，请结合学习记录安排一次高效复习。',
  '用一个具体例子讲清最容易混淆的核心概念，再让我自己解释一遍。',
]

const PREFERENCES_KEY = 'study-loop.tutor.preferences.v1'
const SESSION_KEY = 'study-loop.tutor.session.v1'
const READ_LABELS = {
  get_learning_evidence: '学习进度',
  get_review_focus: '错题复盘',
  compare_attempts: '作答对比',
}

function LearningReads({ items }) {
  if (!items?.length) return null
  return (
    <div className="tutor-reads" aria-label="本轮学习记录查询">
      {items.map(({ name, status }) => (
        <span key={name}>
          {Object.hasOwn(READ_LABELS, name) ? READ_LABELS[name] : '学习记录'}
          {' · '}{status === 'ok' ? '已查阅' : status === 'empty' ? '记录不足' : '暂不可用'}
        </span>
      ))}
    </div>
  )
}

function readPreferences() {
  try {
    const parsed = JSON.parse(globalThis.localStorage?.getItem(PREFERENCES_KEY) || '{}')
    const session = JSON.parse(globalThis.sessionStorage?.getItem(SESSION_KEY) || '{}')
    return {
      mode: MODE_OPTIONS.some(([value]) => value === parsed.mode) ? parsed.mode : 'guide',
      useMemory: parsed.useMemory !== false,
      activeId: typeof session.activeId === 'string' ? session.activeId : null,
      taskThreadId: typeof session.taskThreadId === 'string' ? session.taskThreadId : null,
      draft: typeof session.draft === 'string' ? session.draft.slice(0, 16000) : '',
      documentId: typeof session.documentId === 'string' ? session.documentId : '',
    }
  } catch {
    return { mode: 'guide', useMemory: true, activeId: null, draft: '', documentId: '' }
  }
}

function documentIds(payload) {
  return (payload?.documents || []).map(document => (
    typeof document === 'string' ? document : document?.document_id
  )).filter(Boolean)
}

function threadDate(value) {
  if (!value) return ''
  const numeric = typeof value === 'number'
    ? value
    : (typeof value === 'string' && /^\d+(?:\.\d+)?$/u.test(value) ? Number(value) : null)
  const date = new Date(numeric == null ? value : numeric * 1000)
  return Number.isNaN(date.valueOf()) ? '' : new Intl.DateTimeFormat('zh-CN', {
    month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
  }).format(date)
}

function Sources({ items }) {
  if (!items?.length) return null
  return (
    <details className="tutor-sources">
      <summary>参考原文（{items.length}）</summary>
      <ol>
        {items.map((item, index) => (
          <li key={`${item.chunk_id || 'source'}-${index}`}>
            {item.page != null && <span>第 {item.page} 页</span>}
            <p>{item.excerpt}</p>
          </li>
        ))}
      </ol>
    </details>
  )
}

export default function Tutor() {
  const location = useLocation()
  const navigate = useNavigate()
  const [initial] = useState(readPreferences)
  const [initialRecovery] = useState(readTutorRecovery)
  const locationState = useRef(location.state && typeof location.state === 'object'
    ? location.state
    : {}).current
  const [taskIntent, setTaskIntent] = useState(() => ({
    prompt: typeof locationState.prompt === 'string' ? locationState.prompt.slice(0, 500) : '',
    action: locationState.action || null,
    count: locationState.count === 1 ? 1 : 3,
    goalId: typeof locationState.goalId === 'string' ? locationState.goalId : null,
    scopeVersion: Number.isInteger(locationState.scopeVersion) ? locationState.scopeVersion : null,
  }))
  const hasLocationIntent = ['prompt', 'documentId', 'mode', 'conversationId', 'goalId', 'scopeVersion', 'action'].some(key => key in locationState)
  const [unboundTaskThreadId, setUnboundTaskThreadId] = useState(() =>
    locationState.conversationId || (!hasLocationIntent && initial.taskThreadId) || createIdempotencyKey())
  const preserveReturnedThreadRef = useRef(Boolean(locationState.conversationId))
  const [threads, setThreads] = useState([])
  const [learningTools, setLearningTools] = useState([])
  const [activeId, setActiveId] = useState(hasLocationIntent
    ? locationState.conversationId || null
    : (initialRecovery?.conversationId || initial.activeId))
  const [messages, setMessages] = useState([])
  const [documents, setDocuments] = useState([])
  const [conversationDocument, setConversationDocument] = useState(null)
  const [documentId, setDocumentId] = useState(
    typeof locationState.documentId === 'string'
      ? locationState.documentId
      : (hasLocationIntent ? '' : initial.documentId),
  )
  const [mode, setMode] = useState(
    MODE_OPTIONS.some(([value]) => value === locationState.mode) ? locationState.mode : initial.mode,
  )
  const [useMemory, setUseMemory] = useState(initial.useMemory)
  const [draft, setDraft] = useState(
    typeof locationState.prompt === 'string'
      ? locationState.prompt.slice(0, 16000)
      : initial.draft,
  )
  const draftsRef = useRef(new Map([[activeId || '', draft]]))
  const [historyOpen, setHistoryOpen] = useState(false)
  const [threadSearch, setThreadSearch] = useState('')
  const [loadingThreads, setLoadingThreads] = useState(true)
  const [loadingConversation, setLoadingConversation] = useState(false)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState(null)
  const [retry, setRetry] = useState(null)
  const [pendingRecovery, setPendingRecovery] = useState(initialRecovery)
  const [recoveryNotice, setRecoveryNotice] = useState(null)
  const [savedMessage, setSavedMessage] = useState(null)
  const mountedRef = useRef(false)
  const threadRequestRef = useRef(0)
  const conversationRequestRef = useRef(0)
  const streamRequestRef = useRef(0)
  const streamControllerRef = useRef(null)
  const conversationControllerRef = useRef(null)
  const recoveryControllerRef = useRef(null)
  const recoveryRequestRef = useRef(0)
  const initialRecoveryKeyRef = useRef(initialRecovery?.idempotencyKey || null)
  const recoveryCheckCompleteRef = useRef(false)
  const pendingRecoveryRef = useRef(initialRecovery)
  const activeIdRef = useRef(activeId)
  const recoveredConversationRef = useRef(new Set())
  const conversationPane = useRef(null)
  const composer = useRef(null)

  const activeThread = threads.find(thread => thread.conversation_id === activeId)
  const boundDocument = activeThread?.document_id ?? conversationDocument
  const isDocumentBound = Boolean(activeId && (activeThread || messages.length > 0 || sending))
  const selectedDocument = isDocumentBound ? boundDocument : (documentId || null)

  const loadThreads = useCallback(async ({ preserveSelection = true } = {}) => {
    const requestId = ++threadRequestRef.current
    setLoadingThreads(true)
    try {
      const result = await getTutorThreads({ includeTasks: true })
      if (!mountedRef.current || requestId !== threadRequestRef.current) return
      const next = Array.isArray(result?.items) ? result.items : []
      setThreads(next)
      setLearningTools((result.learningTools || []).filter(tool =>
        tool && Object.hasOwn(READ_LABELS, tool.name) && typeof tool.prompt === 'string'))
      if (
        preserveSelection
        && activeId
        && !preserveReturnedThreadRef.current
        && pendingRecoveryRef.current?.conversationId !== activeId
        && !recoveredConversationRef.current.has(activeId)
        && !next.some(item => item.conversation_id === activeId)
      ) {
        setActiveId(null)
        setMessages([])
      }
    } catch (loadError) {
      if (mountedRef.current && requestId === threadRequestRef.current) {
        setError(loadError.message || '无法加载历史会话')
      }
    } finally {
      if (mountedRef.current && requestId === threadRequestRef.current) setLoadingThreads(false)
    }
  }, [activeId])

  useEffect(() => {
    mountedRef.current = true
    if (hasLocationIntent) {
      navigate(`${location.pathname}${location.search}`, { replace: true, state: null })
    }
    const controller = new AbortController()
    getDocuments({ signal: controller.signal })
      .then(result => {
        if (mountedRef.current) setDocuments(documentIds(result))
      })
      .catch(loadError => {
        if (loadError?.name !== 'AbortError') setError(loadError.message || '无法加载材料')
      })
    const initialLoad = setTimeout(() => { void loadThreads() }, 0)
    return () => {
      mountedRef.current = false
      clearTimeout(initialLoad)
      controller.abort()
      streamControllerRef.current?.abort()
      conversationControllerRef.current?.abort()
      recoveryControllerRef.current?.abort()
      threadRequestRef.current += 1
      conversationRequestRef.current += 1
      recoveryRequestRef.current += 1
      streamRequestRef.current += 1
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    activeIdRef.current = activeId
  }, [activeId])

  useEffect(() => {
    pendingRecoveryRef.current = pendingRecovery
  }, [pendingRecovery])

  useEffect(() => {
    if (
      !pendingRecovery
      || recoveryCheckCompleteRef.current
      || initialRecoveryKeyRef.current !== pendingRecovery.idempotencyKey
    ) return
    const recovery = pendingRecovery
    const controller = new AbortController()
    recoveryControllerRef.current?.abort()
    recoveryControllerRef.current = controller
    const requestId = ++recoveryRequestRef.current
    getTutorTurns(recovery.conversationId, { signal: controller.signal })
      .then(result => {
        if (!mountedRef.current || requestId !== recoveryRequestRef.current) return
        recoveryCheckCompleteRef.current = true
        const turns = Array.isArray(result?.turns) ? result.turns : []
        const saved = turns.find(turn => turn.request_key === recovery.idempotencyKey)
        if (
          !Number.isInteger(recovery.turnCountBefore)
          || result?.total <= recovery.turnCountBefore
          || saved?.user_message !== recovery.message
          || !saved?.assistant_message
        ) return
        clearTutorRecovery(recovery.idempotencyKey)
        recoveredConversationRef.current.add(recovery.conversationId)
        pendingRecoveryRef.current = null
        setPendingRecovery(null)
        setRetry(current => current?.idempotencyKey === recovery.idempotencyKey ? null : current)
        setRecoveryNotice('上次请求已保存，无需重试。')
        if (
          activeIdRef.current
          && activeIdRef.current !== recovery.conversationId
        ) return
        setActiveId(recovery.conversationId)
        setConversationDocument(result?.document_id ?? recovery.documentId)
        setDocumentId(result?.document_id ?? recovery.documentId ?? '')
        setMessages(turns.flatMap(turn => [
          { role: 'user', text: turn.user_message },
          { role: 'assistant', text: turn.assistant_message, sources: turn.sources || [] },
        ]))
      })
      .catch(loadError => {
        if (loadError?.name === 'AbortError') return
        recoveryCheckCompleteRef.current = true
        // A missing/unreachable history entry remains pending for explicit recovery.
      })
      .finally(() => {
        if (requestId === recoveryRequestRef.current) recoveryControllerRef.current = null
      })
    return () => controller.abort()
  }, [pendingRecovery?.idempotencyKey]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    try {
      globalThis.localStorage?.setItem(PREFERENCES_KEY, JSON.stringify({
        mode, useMemory,
      }))
      globalThis.sessionStorage?.setItem(SESSION_KEY, JSON.stringify({
        activeId, draft, documentId: selectedDocument || '', taskThreadId: unboundTaskThreadId,
      }))
    } catch {
      // The tutor remains usable when private browsing blocks local preferences.
    }
  }, [activeId, draft, mode, selectedDocument, useMemory, unboundTaskThreadId])

  useEffect(() => {
    if (
      loadingThreads
      || !activeId
      || messages.length > 0
      || loadingConversation
      || recoveredConversationRef.current.has(activeId)
    ) return
    const thread = threads.find(item => item.conversation_id === activeId)
    if (!thread) return
    recoveredConversationRef.current.add(activeId)
    const controller = new AbortController()
    conversationControllerRef.current?.abort()
    conversationControllerRef.current = controller
    const requestId = ++conversationRequestRef.current
    setLoadingConversation(true)
    getTutorTurns(thread.conversation_id, { signal: controller.signal })
      .then(result => {
        if (!mountedRef.current || requestId !== conversationRequestRef.current) return
        setConversationDocument(result?.document_id ?? thread.document_id ?? null)
        setMessages((result?.turns || []).flatMap(turn => [
          { role: 'user', text: turn.user_message },
          { role: 'assistant', text: turn.assistant_message, sources: turn.sources || [] },
        ]))
      })
      .catch(loadError => {
        if (
          loadError?.name !== 'AbortError'
          && mountedRef.current
          && requestId === conversationRequestRef.current
        ) {
          setError(loadError.message || '无法恢复上次对话')
        }
      })
      .finally(() => {
        if (mountedRef.current && requestId === conversationRequestRef.current) {
          setLoadingConversation(false)
        }
      })
  }, [activeId, loadingConversation, loadingThreads, messages.length, threads])

  useEffect(() => {
    const pane = conversationPane.current
    if (pane && messages.length) pane.scrollTop = pane.scrollHeight
  }, [messages])

  const moveDraftTo = nextConversationId => {
    draftsRef.current.set(activeId || '', draft)
    setDraft(draftsRef.current.get(nextConversationId || '') || '')
  }

  const askAboutStep = step => {
    const next = appendQuestion(draft, step.question)
    if (next === null) {
      setError('草稿已接近字数上限，请先整理草稿再追加问题。')
      return
    }
    if (!draft.trim()) setMode(step.mode)
    setDraft(next)
    composer.current?.focus()
  }

  const taskHistoryChanged = task => {
    if (task?.knowledge_base_id && task.thread_id !== (activeId || unboundTaskThreadId)) {
      // A knowledge-base lookup has its own scope. Do not mix its results
      // with the selected document's conversation or copy its draft.
      void openThread({ conversation_id: task.thread_id, document_id: null })
    } else if (task?.kind === 'autonomous' && task.thread_id === unboundTaskThreadId && !activeId) {
      setActiveId(task.thread_id)
      setConversationDocument(task.document_id)
    }
    void loadThreads({ preserveSelection: false })
  }

  const openThread = async thread => {
    setHistoryOpen(false)
    setTaskIntent({ prompt: '', action: null, goalId: null, scopeVersion: null })
    if (thread.conversation_id === activeId && messages.length) return
    moveDraftTo(thread.conversation_id)
    streamControllerRef.current?.abort()
    conversationControllerRef.current?.abort()
    streamRequestRef.current += 1
    setSending(false)
    recoveredConversationRef.current.add(thread.conversation_id)
    const controller = new AbortController()
    conversationControllerRef.current = controller
    const requestId = ++conversationRequestRef.current
    setActiveId(thread.conversation_id)
    setConversationDocument(thread.document_id ?? null)
    setDocumentId(thread.document_id || '')
    setMessages([])
    setError(null)
    setRetry(null)
    setSavedMessage(null)
    setRecoveryNotice(null)
    setLoadingConversation(true)
    try {
      const result = await getTutorTurns(thread.conversation_id, { signal: controller.signal })
      if (requestId !== conversationRequestRef.current) return
      setConversationDocument(result?.document_id ?? thread.document_id ?? null)
      setMessages((result?.turns || []).flatMap(turn => [
        { role: 'user', text: turn.user_message },
        { role: 'assistant', text: turn.assistant_message, sources: turn.sources || [] },
      ]))
    } catch (loadError) {
      if (loadError?.name !== 'AbortError' && requestId === conversationRequestRef.current) {
        setError(loadError.message || '无法读取这段对话')
      }
    } finally {
      if (requestId === conversationRequestRef.current) setLoadingConversation(false)
    }
  }

  const startNew = () => {
    setHistoryOpen(false)
    setLoadingConversation(false)
    streamControllerRef.current?.abort()
    conversationControllerRef.current?.abort()
    conversationRequestRef.current += 1
    streamRequestRef.current += 1
    moveDraftTo(null)
    setActiveId(null)
    preserveReturnedThreadRef.current = false
    setTaskIntent({ prompt: '', action: null, goalId: null, scopeVersion: null })
    setUnboundTaskThreadId(createIdempotencyKey())
    setConversationDocument(null)
    setMessages([])
    setDocumentId('')
    setError(null)
    setRetry(null)
    setSavedMessage(null)
    setRecoveryNotice(null)
    setSending(false)
  }

  const send = async (retryRequest, { replaceFailedTurn = false } = {}) => {
    const text = (retryRequest?.message ?? draft).trim()
    if (!text || sending || loadingConversation || (activeId && loadingThreads)) return
    if (!retryRequest && pendingRecovery) {
      setError('请先恢复或明确放弃上一条未确认请求；当前草稿会保留。')
      return
    }
    const requestDocument = retryRequest ? retryRequest.documentId : selectedDocument
    if (requestDocument && !documents.includes(requestDocument)) {
      setError('当前学习材料不可用，请新建对话或重新选择材料。')
      return
    }
    const conversationId = retryRequest?.conversationId || activeId || unboundTaskThreadId
    const idempotencyKey = retryRequest?.idempotencyKey || createIdempotencyKey()
    const requestMode = retryRequest?.mode || mode
    const requestMemory = retryRequest?.useMemory ?? useMemory
    const sameRequest = {
      message: text,
      conversationId,
      idempotencyKey,
      documentId: requestDocument,
      mode: requestMode,
      useMemory: requestMemory,
      turnCountBefore: retryRequest?.turnCountBefore
        ?? messages.filter(message => message.role === 'user').length,
    }
    const stored = writeTutorRecovery(sameRequest)
    pendingRecoveryRef.current = sameRequest
    setPendingRecovery(sameRequest)
    const requestId = ++streamRequestRef.current
    const controller = new AbortController()
    streamControllerRef.current = controller
    setActiveId(conversationId)
    setConversationDocument(requestDocument)
    setSending(true)
    setError(null)
    setRetry(null)
    setRecoveryNotice(stored ? null : '当前浏览器无法暂存请求。刷新前仍可重试，刷新后请在历史中核对。')
    setSavedMessage(null)
    if (!retryRequest) setDraft('')
    const sameConversation = activeId === conversationId
    if (!sameConversation) moveDraftTo(conversationId)
    setMessages(previous => [
      ...(replaceFailedTurn
        ? previous.slice(0, -2)
        : (sameConversation ? previous : [])),
      { role: 'user', text },
      { role: 'assistant', text: '', sources: [], streaming: true },
    ])
    try {
      const answer = await streamTutor({
        conversation_id: conversationId,
        document_id: requestDocument,
        message: text,
        mode: requestMode,
        use_memory: requestMemory,
      }, {
        signal: controller.signal,
        idempotencyKey,
        onDelta: chunk => {
          if (requestId !== streamRequestRef.current) return
          setMessages(previous => previous.map((message, index) => (
            index === previous.length - 1
              ? { ...message, text: message.text + chunk }
              : message
          )))
        },
        onSources: sources => {
          if (requestId !== streamRequestRef.current) return
          setMessages(previous => previous.map((message, index) => (
            index === previous.length - 1 ? { ...message, sources } : message
          )))
        },
        onLearningTools: items => {
          if (requestId !== streamRequestRef.current) return
          setMessages(previous => previous.map((message, index) => (
            index === previous.length - 1 ? { ...message, learningTools: items } : message
          )))
        },
      })
      if (requestId !== streamRequestRef.current) return
      setMessages(previous => previous.map((message, index) => (
        index === previous.length - 1
          ? { ...message, text: answer || message.text, streaming: false }
          : message
      )))
      clearTutorRecovery(idempotencyKey)
      pendingRecoveryRef.current = null
      setPendingRecovery(current => (
        current?.idempotencyKey === idempotencyKey ? null : current
      ))
      await loadThreads({ preserveSelection: false })
    } catch (sendError) {
      if (requestId !== streamRequestRef.current) return
      const stopped = sendError?.name === 'AbortError'
      setMessages(previous => previous.map((message, index) => (
        index === previous.length - 1 ? { ...message, streaming: false, failed: true } : message
      )))
      if (stopped) {
        setError('已停止生成。这条消息没有确认保存，可以使用原请求恢复。')
        setRetry(sameRequest)
      } else {
        setError(sendError.message || '导师暂时无法回复，请使用原请求重试')
        setRetry(sameRequest)
      }
    } finally {
      if (requestId === streamRequestRef.current) {
        setSending(false)
        streamControllerRef.current = null
      }
    }
  }

  const abandonRecovery = () => {
    if (!pendingRecovery || sending) return
    clearTutorRecovery(pendingRecovery.idempotencyKey)
    setRetry(current => (
      current?.idempotencyKey === pendingRecovery.idempotencyKey ? null : current
    ))
    pendingRecoveryRef.current = null
    setPendingRecovery(null)
    setError(null)
    setRecoveryNotice('已放弃待恢复请求，当前草稿仍保留。')
  }

  const visibleThreads = useMemo(() => {
    const query = threadSearch.trim().toLocaleLowerCase('zh-CN')
    return query
      ? threads.filter(thread => [thread.title, thread.document_id, thread.knowledge_base_id && '知识库']
        .some(value => value?.toLocaleLowerCase('zh-CN').includes(query)))
      : threads
  }, [threadSearch, threads])

  const saveAssistantMessage = (message, index) => {
    try {
      saveNote({ text: message.text, documentId: selectedDocument, conversationId: activeId })
      setSavedMessage(index)
    } catch (saveError) {
      setError(saveError.message || '笔记保存失败')
    }
  }

  return (
    <div className="tutor-page">
      <aside className={`tutor-history${historyOpen ? ' is-open' : ''}`} aria-label="导师历史会话">
        <div className="tutor-history-head">
          <div>
            <p className="tutor-kicker">PRIVATE TUTOR</p>
            <h1>AI 导师</h1>
          </div>
          <button type="button" className="tutor-history-toggle"
            aria-expanded={historyOpen} onClick={() => setHistoryOpen(!historyOpen)}>
            {historyOpen ? '收起' : '历史'}
          </button>
          <button type="button" className="tutor-new" onClick={startNew}>新对话</button>
        </div>
        <label className="tutor-search">
          <span className="tutor-sr-only">搜索历史会话</span>
          <input value={threadSearch} onChange={event => setThreadSearch(event.target.value)} placeholder="搜索历史" />
        </label>
        <nav className="tutor-thread-list" aria-label="历史对话列表">
          {loadingThreads && <p className="tutor-muted" role="status">正在读取历史…</p>}
          {!loadingThreads && visibleThreads.length === 0 && (
            <p className="tutor-muted">{threadSearch ? '没有匹配的对话' : '开始第一次学习对话吧'}</p>
          )}
          {visibleThreads.map(thread => (
            <button
              type="button"
              key={thread.conversation_id}
              className={`tutor-thread${thread.conversation_id === activeId ? ' active' : ''}`}
              aria-current={thread.conversation_id === activeId ? 'page' : undefined}
              onClick={() => void openThread(thread)}
            >
              <strong>{thread.title || '未命名对话'}</strong>
              <span>{thread.document_id || (thread.knowledge_base_id ? '知识库' : '通用学习')} · {threadDate(thread.updated_at)}</span>
            </button>
          ))}
        </nav>
        <Link className="tutor-notes-link" to="/notes">打开学习笔记</Link>
      </aside>

      <div className="tutor-workspace">
        <header className="tutor-toolbar">
          <div>
            <p className="tutor-kicker">私人 AI 家教</p>
            <h2 title={activeThread?.title}>{activeThread?.title || '今天想学什么？'}</h2>
          </div>
          <div className="tutor-settings">
            <label>
              <span>教学方式</span>
              <select value={mode} onChange={event => setMode(event.target.value)} disabled={sending}>
                {MODE_OPTIONS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
            </label>
            <label>
              <span>学习材料</span>
              <select
                value={isDocumentBound ? (boundDocument || '') : documentId}
                onChange={event => {
                  setDocumentId(event.target.value)
                  if (selectedDocument || activeId) {
                    setActiveId(null)
                    setUnboundTaskThreadId(createIdempotencyKey())
                    setTaskIntent({ prompt: '', action: null, goalId: null, scopeVersion: null })
                  }
                }}
                disabled={isDocumentBound || sending}
                title={isDocumentBound ? '已有对话的学习材料不可更换' : undefined}
              >
                <option value="">不绑定材料</option>
                {selectedDocument && !documents.includes(selectedDocument) && (
                  <option value={selectedDocument}>{selectedDocument}（不可用）</option>
                )}
                {documents.map(document => <option key={document} value={document}>{document}</option>)}
              </select>
            </label>
            <label className="tutor-memory-toggle">
              <input type="checkbox" aria-label="参考学习记忆" disabled={sending} checked={useMemory} onChange={event => setUseMemory(event.target.checked)} />
              <span>{useMemory ? '参考学习记忆' : '记忆已关，仍保存对话'}</span>
            </label>
          </div>
        </header>

        <TutorTasks
          key={`${activeId || unboundTaskThreadId}:${taskIntent.goalId || ''}`}
          threadId={activeId || unboundTaskThreadId}
          documentId={selectedDocument}
          useMemory={useMemory}
          initialGoal={taskIntent.prompt}
          initialAction={taskIntent.action}
          initialCount={taskIntent.count}
          goalId={taskIntent.goalId}
          scopeVersion={taskIntent.scopeVersion}
          knowledgeBaseId={activeThread?.knowledge_base_id}
          allowCoaching={mode !== 'exam' && mode !== 'interview'}
          lastTopic={messages.findLast(message => message.role === 'user')?.text || ''}
          hasDraft={Boolean(draft.trim())}
          chatLocked={sending || loadingConversation || Boolean(pendingRecovery)}
          onAsk={askAboutStep}
          onHistoryChange={taskHistoryChanged}
        >
          {learningTools.map(tool => (
            <button key={tool.name} type="button" title={tool.prompt}
              disabled={sending || loadingConversation || Boolean(pendingRecovery)}
              onClick={() => askAboutStep({ question: tool.prompt, mode })}>
              {READ_LABELS[tool.name]}
            </button>
          ))}
        </TutorTasks>

        <section ref={conversationPane} className="tutor-conversation" aria-label="导师对话" aria-busy={sending || loadingConversation}>
          {loadingConversation && <p className="tutor-center" role="status">正在恢复对话…</p>}
          {!loadingConversation && messages.length === 0 && (
            <div className="tutor-welcome">
              <span className="tutor-orb" aria-hidden="true">S</span>
              <h2>{activeThread ? '接下来想聊哪一步？' : '从你的目标和当前理解开始'}</h2>
              <p>{activeThread?.knowledge_base_id
                ? '继续检索请点「查资料」。下方对话不会自动引用知识库。'
                : useMemory ? '我会结合材料和学习记录讲解、追问并检查理解。' : '这次只参考当前对话和你选择的材料。'}</p>
              <div className="tutor-starters">
                {(activeThread ? ['我想复盘刚才的思路，请先听我说，再帮我找出遗漏。', '请换一个例子，先问我一个问题，等我回答。'] : STARTERS).map(starter => (
                  <button type="button" key={starter} onClick={() => askAboutStep({ question: starter, mode })}>{starter}</button>
                ))}
              </div>
            </div>
          )}
          <div className="tutor-messages" aria-live="polite">
            {messages.map((message, index) => (
              <article key={`${message.role}-${index}`} className={`tutor-message ${message.role}`}>
                <p className="tutor-speaker">{message.role === 'user' ? '你' : 'AI 导师'}</p>
                {message.role === 'assistant' && <LearningReads items={message.learningTools} />}
                {message.role === 'assistant'
                  ? <LessonText text={message.text || (message.streaming ? '正在思考…' : '')} />
                  : <p className="tutor-user-text">{message.text}</p>}
                {message.role === 'assistant' && <Sources items={message.sources} />}
                {message.role === 'assistant' && message.text && !message.streaming && !message.failed && (
                  <button
                    type="button"
                    className="tutor-save-note"
                    onClick={() => saveAssistantMessage(message, index)}
                    disabled={savedMessage === index}
                  >
                    {savedMessage === index ? '已存入笔记' : '存入笔记'}
                  </button>
                )}
              </article>
            ))}

          </div>
        </section>

        <section className="tutor-composer" aria-label="发送消息">
          {recoveryNotice && <p className="tutor-recovery-notice" role="status">{recoveryNotice}</p>}
          {!sending && pendingRecovery && pendingRecovery.idempotencyKey !== retry?.idempotencyKey && (
            <div className="tutor-recovery" role="status">
              <div>
                <strong>有一条未确认保存的请求</strong>
                <p>{pendingRecovery.message}</p>
                <small>
                  恢复将沿用原设置：{MODE_OPTIONS.find(([value]) => value === pendingRecovery.mode)?.[1]}
                  {' · '}{pendingRecovery.documentId || '不绑定材料'}
                  {' · '}{pendingRecovery.useMemory ? '参考学习记忆' : '不参考学习记忆'}
                </small>
              </div>
              <div>
                <button type="button" onClick={() => void send(pendingRecovery)}>沿用原设置恢复</button>
                <button type="button" className="tutor-recovery-abandon" onClick={abandonRecovery}>放弃待恢复请求</button>
              </div>
            </div>
          )}
          {error && (
            <div className="tutor-error" role="alert">
              <span>{error}</span>
              {retry && retry.conversationId === activeId && (
                <>
                  <button type="button" onClick={() => void send(retry, { replaceFailedTurn: true })}>使用原请求重试</button>
                  <button type="button" onClick={abandonRecovery}>放弃待恢复请求</button>
                </>
              )}
            </div>
          )}
          <textarea
            ref={composer}
            value={draft}
            onChange={event => {
              const nextDraft = event.target.value.slice(0, 16000)
              draftsRef.current.set(activeId || '', nextDraft)
              setDraft(nextDraft)
            }}
            onKeyDown={event => {
              if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                event.preventDefault()
                void send()
              }
            }}
            placeholder="说说你正在学什么、哪里没懂，或让我考考你…"
            aria-label="给 AI 导师发消息"
            disabled={sending || loadingConversation}
            rows={3}
          />
          <div className="tutor-composer-foot">
            <span>Ctrl / ⌘ + Enter 发送 · 本轮最多 16000 字</span>
            <div>
              {selectedDocument && (
                <Link to={`/quiz?document_id=${encodeURIComponent(selectedDocument)}`}>去专项测验</Link>
              )}
              {sending ? (
                <button type="button" className="tutor-stop" onClick={() => streamControllerRef.current?.abort()}>
                  停止生成
                </button>
              ) : (
                <button type="button" className="tutor-send" onClick={() => void send()} disabled={!draft.trim() || loadingConversation || Boolean(activeId && loadingThreads) || Boolean(pendingRecovery)}>
                  发送
                </button>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}
