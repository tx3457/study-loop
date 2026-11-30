import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { localDateString, startPracticeSession } from '../api/client'
import {
  enqueuePracticeReview,
  flushPracticeOutbox,
  flushPracticeOutboxWithin,
  pendingPracticeReviewCount,
  pendingPracticeReviews,
  subscribePracticeOutbox,
  usePracticeOutbox,
} from '../state/practiceOutbox'
import {
  clampPracticeCount,
  normalizePracticeSession,
  readPracticeCount,
  readPracticeTodayCache,
  takePrefetchedPracticeSession,
} from '../state/practiceStore'
import './Practice.css'

/* ═══════════════════════════════════════════════════════════════════
   碎片练习 — 一屏一题，点一下选项立即揭晓

   卡片自带答案和解析，对错在本地判定，不等网络；作答交给待发送队列上报。
   本组答错的卡在最后再出现一次（上报为 retry，不改变复习安排）。
   ═══════════════════════════════════════════════════════════════════ */

const OPTION_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F']
const KEY_TO_INDEX = { 1: 0, 2: 1, 3: 2, 4: 3, a: 0, b: 1, c: 2, d: 3 }
// 取题前先补发待同步的作答，但服务器挂起时最多等这么久。
const FLUSH_WAIT_MS = 4000

function roundKeyOf(documentId, count) {
  return `${documentId ?? ''}|${count}`
}

function readTodayBaseline() {
  const cached = readPracticeTodayCache()
  return cached && cached.date === localDateString() ? cached : null
}

function normalizeServerToday(value) {
  if (!value || typeof value !== 'object') return null
  const number = key => (Number.isFinite(value[key]) && value[key] > 0 ? Math.floor(value[key]) : 0)
  return {
    answered: number('answered'),
    correct: number('correct'),
    daily_goal: number('daily_goal'),
    streak_days: number('streak_days'),
  }
}

// 还没送达的作答服务端不知道，它可能把刚答过的卡又发回来；开局前先去掉这些卡。
// 整组都被去掉时不是"做完了"，而是在等刚才的作答同步（waiting）。
function createRound(session) {
  const unsynced = new Set(pendingPracticeReviews().map(entry => entry.card_id))
  const cards = session.cards.filter(card => !unsynced.has(card.card_id))
  return {
    session,
    queue: cards.map(card => ({ card, retry: false })),
    phase: cards.length > 0 ? 'playing' : session.cards.length > 0 ? 'waiting' : 'empty',
  }
}

function prefersReducedMotion() {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}

function CloseIcon() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
      <path d="m6 6 12 12M18 6 6 18" />
    </svg>
  )
}

/** standalone：不依赖服务器的独立版本（数据在本机），提示里不提服务器和网络。 */
export default function Practice({ standalone = false }) {
  const [searchParams] = useSearchParams()
  const documentId = searchParams.get('document') || null
  const requestedCount = clampPracticeCount(searchParams.get('count'))
  const [fallbackCount] = useState(readPracticeCount)
  const count = requestedCount ?? fallbackCount
  const currentKey = roundKeyOf(documentId, count)

  // 今日页预取的题卡在首次渲染时直接取用，点"开始学习"后不再等网络。
  // React 只保留初始化函数第一次的结果，所以"取一次就作废"在开发模式下也成立。
  const [initialRound] = useState(() => {
    const prefetched = takePrefetchedPracticeSession({ count, documentId })
    return prefetched ? createRound(prefetched) : null
  })
  const [phaseState, setPhase] = useState(initialRound?.phase ?? 'loading') // loading | error | empty | waiting | playing | done
  // 当前这一组对应的 URL 参数；参数变了而新的一组还没取到时按"准备中"显示，旧题不能再答。
  const [roundKey, setRoundKey] = useState(initialRound ? currentKey : null)
  const phase = roundKey === currentKey ? phaseState : 'loading'
  const [loadError, setLoadError] = useState(null)
  const [session, setSession] = useState(initialRound?.session ?? null)
  const [queue, setQueue] = useState(initialRound?.queue ?? []) // [{ card, retry }]
  const [pos, setPos] = useState(0)
  const [answers, setAnswers] = useState([]) // 与 queue 对齐：{ selected, correct }
  const [baseline] = useState(readTodayBaseline)
  const [serverToday, setServerToday] = useState(null)
  const outbox = usePracticeOutbox()

  const requestIdRef = useRef(0)
  const mountedRef = useRef(false)
  const startedKeyRef = useRef(null)
  const headingRef = useRef(null)
  const feedbackRef = useRef(null)
  const nextButtonRef = useRef(null)

  /* ── 取一组题卡 ────────────────────────────────────────────────── */
  // 只在请求返回后改状态；需要先显示"准备中"的调用方自己切换（见 reloadSession）。
  const fetchSession = useCallback(() => {
    const requestId = ++requestIdRef.current
    const key = roundKeyOf(documentId, count)
    const isCurrent = () => mountedRef.current && requestId === requestIdRef.current
    // 先补发还没送达的作答，免得服务端把刚答过的到期卡又发回来。
    const flushed = pendingPracticeReviewCount() > 0
      ? flushPracticeOutboxWithin(FLUSH_WAIT_MS)
      : Promise.resolve()
    return flushed
      .then(() => startPracticeSession({ count, documentId }))
      .then(result => {
        if (!isCurrent()) return
        const data = normalizePracticeSession(result)
        setRoundKey(key)
        if (!data) {
          setLoadError('题卡数据格式无效，请稍后重试。')
          setPhase('error')
          return
        }
        const round = createRound(data)
        setSession(round.session)
        setQueue(round.queue)
        setAnswers([])
        setPos(0)
        setPhase(round.phase)
      })
      .catch(error => {
        if (!isCurrent()) return
        setRoundKey(key)
        setLoadError(
          // 只有指定了材料时，404 才意味着这份材料没了。
          error?.status === 404 && documentId
            ? '这份材料已经不存在了。'
            : error?.status
              ? error.message
              : standalone
                ? error?.message || '读取题目时出错，请重试。'
                : '当前连不上服务器，请检查网络后重试。',
        )
        setPhase('error')
      })
  }, [count, documentId, standalone])

  const reloadSession = () => {
    setPhase('loading')
    setLoadError(null)
    fetchSession()
  }

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  useEffect(() => {
    // 同一组参数只取一次（开发模式下效果会重放）；首次进入已有预取的题卡就不再请求。
    const key = `${documentId ?? ''}|${count}`
    if (startedKeyRef.current === key) return
    const firstLoad = startedKeyRef.current === null
    startedKeyRef.current = key
    if (firstLoad && initialRound) return
    fetchSession()
  }, [count, documentId, fetchSession, initialRound])

  // 作答送达后服务端会带回今日统计，结束页用它显示今日进度。
  useEffect(() => subscribePracticeOutbox(event => {
    if (
      event.type === 'synced'
      && event.entry.local_date === localDateString()
      && event.response?.today
    ) {
      setServerToday(normalizeServerToday(event.response.today))
    }
  }), [])

  /* ── 作答与翻页 ────────────────────────────────────────────────── */
  const item = phase === 'playing' ? queue[pos] : null
  const answer = item ? answers[pos] : null

  const choose = useCallback((index) => {
    if (!item || answer || index < 0 || index >= item.card.options.length) return
    const correct = index === item.card.answer_index
    setAnswers(current => {
      const next = [...current]
      next[pos] = { selected: index, correct }
      return next
    })
    if (!correct && !item.retry) {
      setQueue(current => [...current, { card: item.card, retry: true }])
    }
    enqueuePracticeReview({
      sessionId: session.session_id,
      cardId: item.card.card_id,
      selectedIndex: index,
      retry: item.retry,
    })
    flushPracticeOutbox()
  }, [answer, item, pos, session])

  const goNext = useCallback(() => {
    if (!answer) return
    if (pos + 1 < queue.length) setPos(pos + 1)
    else setPhase('done')
  }, [answer, pos, queue.length])

  // 换题或结束时回到顶部，并把焦点放到新的标题上，读屏会从题干开始读。
  useEffect(() => {
    if (phase !== 'playing' && phase !== 'done') return
    window.scrollTo(0, 0)
    headingRef.current?.focus({ preventScroll: true })
  }, [phase, pos])

  // 揭晓后让解析进入视野，焦点交给"下一题"，键盘直接回车即可继续。
  useEffect(() => {
    if (!answer) return
    feedbackRef.current?.scrollIntoView({
      block: 'nearest',
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
    })
    nextButtonRef.current?.focus({ preventScroll: true })
  }, [answer])

  useEffect(() => {
    if (!item) return undefined
    const handleKeyDown = (event) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return
      const target = event.target instanceof Element ? event.target : null
      if (target?.closest('input, textarea, select')) return
      if (event.key === 'Enter') {
        // 链接、折叠的"原文依据"和关闭按钮保留回车的原本行为。
        if (!answer || target?.closest('a, summary')) return
        event.preventDefault()
        goNext()
        return
      }
      const index = KEY_TO_INDEX[event.key.toLowerCase()]
      if (index === undefined || answer) return
      event.preventDefault()
      choose(index)
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [answer, choose, goNext, item])

  /* ── 渲染 ──────────────────────────────────────────────────────── */
  const deckBuilding = session?.deck?.build.status === 'building'
  const closeLink = (
    <Link
      className="practice-close"
      to="/today"
      aria-label="关闭练习，回到今日（已答的题会保存）"
      title="关闭练习，已答的题会保存"
    >
      <CloseIcon />
    </Link>
  )
  // 正常网络下作答几百毫秒就送达，不提示；失败过或几秒还没送达才显示。
  // 叠在顶栏/题目信息行的右侧，出现和消失都不挪动题目。读屏只在状态切换时播报一次。
  // 独立版本的作答直接记进本机的进度：没有"同步"和"联网补发"这回事，只会稍后重试保存。
  const syncHint = outbox.delayed && (
    <span className="practice-sync" aria-hidden="true">
      {outbox.pending} 条作答待{standalone ? '保存' : '同步'}
    </span>
  )
  const syncAnnouncement = (
    <p className="practice-sr-only" aria-live="polite">
      {outbox.delayed
        ? standalone ? '有作答还没保存，稍后会自动重试。' : '有作答还没同步，联网后会自动补发。'
        : ''}
    </p>
  )

  if (phase === 'loading' || phase === 'error' || phase === 'empty' || phase === 'waiting') {
    return (
      <div className="practice-page">
        <div className="practice-topbar">{closeLink}{syncHint}</div>
        {syncAnnouncement}
        {phase === 'loading' && (
          <div className="practice-state" role="status">
            <span className="practice-spinner" aria-hidden="true" />
            <p>正在准备题目…</p>
          </div>
        )}
        {phase === 'error' && (
          <section className="practice-state" role="alert">
            <h1 className="practice-state-title">没能取到题目</h1>
            <p className="practice-state-desc">{loadError}</p>
            <div className="practice-actions">
              <button type="button" className="practice-primary" onClick={reloadSession}>重试</button>
              <Link className="practice-secondary" to="/today">回到今日</Link>
            </div>
          </section>
        )}
        {phase === 'empty' && (
          <section className="practice-state">
            <h1 className="practice-state-title">现在没有要练的题</h1>
            <p className="practice-state-desc">
              {deckBuilding
                ? '新题正在准备中，稍后回来就能开始。'
                : '今天的题都做完了，明天再来。'}
            </p>
            <div className="practice-actions">
              <Link className="practice-primary" to="/today">回到今日</Link>
            </div>
          </section>
        )}
        {phase === 'waiting' && (
          <section className="practice-state">
            <h1 className="practice-state-title">
              {standalone ? '刚答的题还在保存' : '刚答的题还在等待同步'}
            </h1>
            <p className="practice-state-desc">
              {standalone
                ? '这一组的题刚才都答过了，作答保存好后才能安排下一组。'
                : '这一组的题刚才都答过了，作答同步到服务器后才能安排下一组。'}
            </p>
            <div className="practice-actions">
              <button type="button" className="practice-primary" onClick={reloadSession}>重试</button>
              <Link className="practice-secondary" to="/today">回到今日</Link>
            </div>
          </section>
        )}
      </div>
    )
  }

  if (phase === 'done') {
    const firstAttempts = answers.filter((value, index) => value && !queue[index].retry)
    const retries = answers.filter((value, index) => value && queue[index].retry)
    const today = localDateString()
    const unsyncedToday = pendingPracticeReviews()
      .filter(entry => !entry.retry && entry.local_date === today).length
    const answeredToday = (serverToday?.answered ?? baseline?.answered_today ?? 0) + unsyncedToday
    const dailyGoal = serverToday?.daily_goal ?? baseline?.daily_goal ?? 0
    const streakDays = serverToday?.streak_days ?? baseline?.streak_days ?? null
    const hasMore = session.remaining_due + session.remaining_new > 0
    const goalPercent = dailyGoal > 0 ? Math.min(100, Math.round((answeredToday / dailyGoal) * 100)) : 0

    return (
      <div className="practice-page practice-done">
        {syncAnnouncement}
        <h1 ref={headingRef} tabIndex={-1} className="practice-done-title">这一组做完了</h1>
        <p className="practice-done-score">
          做了 <strong>{firstAttempts.length}</strong> 题，答对 <strong>{firstAttempts.filter(value => value.correct).length}</strong> 题
        </p>
        {retries.length > 0 && (
          <p className="practice-done-retry">
            再做一遍 {retries.length} 题，答对 {retries.filter(value => value.correct).length} 题
          </p>
        )}

        <section className="practice-done-today" aria-labelledby="practice-done-today-title">
          <h2 id="practice-done-today-title" className="practice-done-eyebrow">今日进度</h2>
          <p className="practice-done-progress">
            已答 {answeredToday}{dailyGoal > 0 ? ` / ${dailyGoal}` : ''} 题
            {streakDays !== null && <span> · 连续学习 {streakDays} 天</span>}
          </p>
          {dailyGoal > 0 && (
            <div
              className="practice-meter"
              role="progressbar"
              aria-label="今日目标进度"
              aria-valuemin={0}
              aria-valuemax={dailyGoal}
              aria-valuenow={Math.min(answeredToday, dailyGoal)}
            >
              <span style={{ width: `${goalPercent}%` }} />
            </div>
          )}
          {outbox.delayed && (
            <p className="practice-done-note">
              {outbox.blocked === 'origin'
                ? `${outbox.pending} 条作答待同步：服务器不接受从这个网址发来的作答，作答已保留在本机，请部署者检查 STUDYLOOP_TRUSTED_ORIGINS。`
                : standalone
                  ? `${outbox.pending} 条作答待保存，稍后会自动重试，统计以保存后为准。`
                  : `${outbox.pending} 条作答待同步，联网后会自动补发，统计以同步后为准。`}
            </p>
          )}
        </section>

        {!hasMore && (
          <p className="practice-done-message">
            {deckBuilding
              ? '今天的题做完了，新题正在准备中，稍后回来就能继续。'
              : '今天的题都做完了，明天再来。'}
          </p>
        )}

        <div className="practice-actions">
          {hasMore && (
            <button type="button" className="practice-primary" onClick={reloadSession}>再来一组</button>
          )}
          <Link className={hasMore ? 'practice-secondary' : 'practice-primary'} to="/today">回到今日</Link>
        </div>
      </div>
    )
  }

  const { card, retry } = item
  const correctLetter = OPTION_LETTERS[card.answer_index]
  const verdict = !answer
    ? ''
    : answer.correct
      ? '答对了'
      : `答错了，正确答案是 ${correctLetter}。${retry ? '' : '这题会在本组最后再出现一次。'}`

  return (
    <div className="practice-page practice-playing">
      <div className="practice-topbar">
        {closeLink}
        <ol className="practice-segments" aria-hidden="true">
          {queue.map((entry, index) => {
            const result = answers[index]
            const state = result ? (result.correct ? 'correct' : 'wrong') : index === pos ? 'current' : ''
            return <li key={index} className={`practice-segment ${state}`} />
          })}
        </ol>
        <p className="practice-count">
          <span aria-hidden="true">{pos + 1} / {queue.length}</span>
          <span className="practice-sr-only">第 {pos + 1} 题，共 {queue.length} 题</span>
        </p>
      </div>

      <p className="practice-meta">
        <span className={`practice-kind ${retry ? 'kind-retry' : `kind-${card.kind}`}`}>
          {retry ? '再做一遍' : card.kind === 'review' ? '复习' : '新题'}
        </span>
        {card.document_id && (
          <span className="practice-doc" title={card.document_id}>{card.document_id}</span>
        )}
        {syncHint}
      </p>
      {syncAnnouncement}

      <h1 ref={headingRef} tabIndex={-1} id="practice-question" className="practice-question">
        {card.question}
      </h1>

      <div className="practice-options" role="group" aria-labelledby="practice-question">
        {card.options.map((option, index) => {
          const isAnswer = index === card.answer_index
          const isSelected = answer?.selected === index
          const state = !answer ? '' : isAnswer ? 'correct' : isSelected ? 'wrong' : 'dimmed'
          return (
            <button
              key={index}
              type="button"
              className={`practice-option ${state}`}
              aria-disabled={answer ? true : undefined}
              onClick={() => choose(index)}
            >
              <span className="practice-option-key" aria-hidden="true">{OPTION_LETTERS[index]}</span>
              <span className="practice-option-text">{option}</span>
              {answer && isAnswer && <span className="practice-option-tag">正确答案</span>}
              {answer && isSelected && !isAnswer && <span className="practice-option-tag">你的选择</span>}
            </button>
          )
        })}
      </div>

      <p className="practice-sr-only" aria-live="polite">{verdict}</p>

      {answer ? (
        <section
          key={pos}
          ref={feedbackRef}
          className={`practice-feedback ${answer.correct ? 'correct' : 'wrong'}`}
          aria-label="解析"
        >
          <p className="practice-verdict">{verdict}</p>
          {card.explanation && <p className="practice-explanation">{card.explanation}</p>}
          {card.source && (
            <details className="practice-source">
              <summary>原文依据</summary>
              <div className="practice-source-body">
                {card.page_number && <p className="practice-source-page">第 {card.page_number} 页</p>}
                <blockquote>{card.source}</blockquote>
              </div>
            </details>
          )}
        </section>
      ) : (
        <p className="practice-hint">
          键盘可用 1–{Math.min(4, card.options.length)} 或 A–{OPTION_LETTERS[Math.min(4, card.options.length) - 1]} 作答，回车进入下一题。
        </p>
      )}

      {answer && (
        <div className="practice-next-bar">
          <button ref={nextButtonRef} type="button" className="practice-next" onClick={goNext}>
            {pos + 1 < queue.length ? '下一题' : '查看结果'}
          </button>
        </div>
      )}
    </div>
  )
}
