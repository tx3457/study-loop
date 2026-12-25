import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  buildPracticeDeck,
  getPracticeToday,
  localDateString,
  startPracticeSession,
} from '../api/client'
import {
  discardStalledPracticeReviews,
  flushPracticeOutboxWithin,
  pendingPracticeReviewCount,
  retryStalledPracticeReviews,
  usePracticeOutbox,
} from '../state/practiceOutbox'
import {
  PRACTICE_COUNT_CHOICES,
  discardPrefetchedPracticeSession,
  normalizePracticeDeck,
  normalizePracticeSession,
  normalizePracticeToday,
  readClockNoticeDismissedOn,
  readPracticeCount,
  readPracticeTodayCache,
  savePrefetchedPracticeSession,
  writeClockNoticeDismissedOn,
  writePracticeCount,
  writePracticeTodayCache,
} from '../state/practiceStore'
import LearningHandoff from '../components/LearningHandoff'
import './Today.css'

/* ═══════════════════════════════════════════════════════════════════
   今日 — 碎片练习的落地页

   打开就能看到今天还要做什么：进度、开始一组的主操作、
   题卡还没准备好时的下一步，以及每份材料的题卡状态。
   ═══════════════════════════════════════════════════════════════════ */

const POLL_INTERVAL_MS = 3000
const SECONDS_PER_CARD = 40
// 切回前台、恢复联网时，距上次成功加载超过这么久才重新读取。
const REFRESH_AFTER_MS = 60_000
// 打开页面时先补发待同步的作答，但服务器挂起时最多等这么久。
const FLUSH_WAIT_MS = 4000

const BUILD_STATUS_LABELS = {
  not_started: '未生成',
  building: '生成中',
  ready: '可练习',
  complete: '已全部出题',
  failed: '生成失败',
}

function estimateMinutes(cards) {
  return Math.max(1, Math.round((cards * SECONDS_PER_CARD) / 60))
}

function practiceHref({ count, documentId = null }) {
  const params = new URLSearchParams()
  if (documentId) params.set('document', documentId)
  params.set('count', String(count))
  return `/practice?${params}`
}

function joinParts(parts) {
  return parts.filter(Boolean).join(' · ')
}

function monthDay(date) {
  const [, month, day] = date.split('-').map(Number)
  return month && day ? `${month} 月 ${day} 日` : date
}

function buildActionReason({
  today,
  available,
  suggestedDeck,
  totalCards,
  buildingDecks,
  failedDecks,
  unbuiltDecks,
}) {
  if (available > 0) {
    const suggestedName = suggestedDeck ? `「${suggestedDeck.document_id}」` : ''
    if (today.due_count > 0 && today.new_count > 0) {
      return `优先安排 ${today.due_count} 张到期复习，再穿插新题。`
    }
    if (today.due_count > 0) {
      return `这组题已到复习时间，先回顾上次学过的内容。`
    }
    if (today.answered_today > 0) {
      return `今天的到期复习已清零，现在可以练习${suggestedName ? `${suggestedName}的` : ''}新题。`
    }
    return `今天没有到期复习，可以从新题开始。`
  }
  if (totalCards === 0 && buildingDecks.length > 0) {
    return '题卡生成后就能开始，无需手动刷新。'
  }
  if (totalCards === 0 && failedDecks.length > 0) {
    return '重试时会从上次中断的地方继续。'
  }
  if (totalCards === 0 && unbuiltDecks.length > 0) {
    return '生成题卡后，系统会根据答题情况安排复习。'
  }
  return null
}

function ProgressMeter({ value, max, label }) {
  const percent = max > 0 ? Math.min(100, Math.round((value / max) * 100)) : 0
  return (
    <div
      className="today-meter"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={Math.min(value, max)}
    >
      <span className="today-meter-fill" style={{ width: `${percent}%` }} />
    </div>
  )
}

/**
 * standalone：不依赖服务器的独立版本（数据在本机），提示里不提服务器和网络。
 * subscribe：独立版本传入本地引擎的订阅函数，题卡生成有进展时立即刷新。
 */
export default function Today({ standalone = false, subscribe = null, DailyPlan = null }) {
  const [today, setToday] = useState(readPracticeTodayCache)
  const [plan, setPlan] = useState(null)
  const [loadState, setLoadState] = useState('loading') // loading | ready | offline | error
  const [loadError, setLoadError] = useState(null) // { offline, message }
  const [count, setCount] = useState(readPracticeCount)
  const [buildingId, setBuildingId] = useState(null)
  const [buildError, setBuildError] = useState(null)
  const [prefetched, setPrefetched] = useState(null) // { key, size }
  const [clockNoticeDismissedOn, setClockNoticeDismissedOn] = useState(readClockNoticeDismissedOn)
  const outbox = usePracticeOutbox()
  const requestIdRef = useRef(0)
  const inFlightRef = useRef(false)
  const hasDataRef = useRef(today !== null)
  const dataDateRef = useRef(today?.date ?? null)
  const lastLoadedAtRef = useRef(0)
  const lastLoadFailedRef = useRef(false)
  const mountedRef = useRef(false)
  const prefetchKeyRef = useRef(null)

  /* ── 读取今日数据 ──────────────────────────────────────────────── */
  const load = useCallback(async () => {
    const requestId = ++requestIdRef.current
    inFlightRef.current = true
    try {
      // 先补发还没送达的作答，今日进度才是最新的。
      if (pendingPracticeReviewCount() > 0) await flushPracticeOutboxWithin(FLUSH_WAIT_MS)
      const response = await getPracticeToday()
      const data = normalizePracticeToday(response)
      if (requestId !== requestIdRef.current) return
      if (!data) throw new Error('今日数据格式无效')
      hasDataRef.current = true
      dataDateRef.current = data.date
      lastLoadedAtRef.current = Date.now()
      lastLoadFailedRef.current = false
      writePracticeTodayCache(data)
      setToday(data)
      setPlan(response.learning_plan || null)
      setLoadState('ready')
      setLoadError(null)
    } catch (error) {
      if (requestId !== requestIdRef.current) return
      lastLoadFailedRef.current = true
      setLoadError(error?.status || standalone
        ? { offline: false, message: error?.message || '读取今天的安排时出错，请重试。' }
        : { offline: true, message: '当前连不上服务器，请检查网络后重试。' })
      setLoadState(hasDataRef.current ? 'offline' : 'error')
    } finally {
      if (requestId === requestIdRef.current) inFlightRef.current = false
    }
  }, [standalone])

  useEffect(() => {
    mountedRef.current = true
    let active = true
    if (standalone) load()
    else queueMicrotask(() => {
      if (active && !inFlightRef.current) load()
    })
    return () => {
      active = false
      mountedRef.current = false
      requestIdRef.current += 1
      inFlightRef.current = false
    }
  }, [load, standalone])

  /* ── 切回前台、从缓存恢复页面、恢复联网时，数据旧了就重新读取 ─────── */
  useEffect(() => {
    const refreshIfStale = () => {
      if (document.visibilityState !== 'visible' || inFlightRef.current) return
      if (
        lastLoadFailedRef.current
        || Date.now() - lastLoadedAtRef.current > REFRESH_AFTER_MS
        || dataDateRef.current !== localDateString()
      ) load()
    }
    document.addEventListener('visibilitychange', refreshIfStale)
    window.addEventListener('pageshow', refreshIfStale)
    window.addEventListener('online', refreshIfStale)
    return () => {
      document.removeEventListener('visibilitychange', refreshIfStale)
      window.removeEventListener('pageshow', refreshIfStale)
      window.removeEventListener('online', refreshIfStale)
    }
  }, [load])

  /* ── 独立版本：本地引擎出了新题卡就刷新，不等下一次轮询 ──────────── */
  useEffect(() => {
    if (!subscribe) return undefined
    return subscribe(() => {
      if (document.visibilityState === 'visible') load()
    })
  }, [load, subscribe])

  /* ── 有材料在生成题卡时，页面可见期间每 3 秒刷新一次 ────────────── */
  const anyBuilding = Boolean(today?.decks.some(deck => deck.build.status === 'building'))

  useEffect(() => {
    if (!anyBuilding) return undefined
    const tick = () => {
      if (document.visibilityState === 'visible' && !inFlightRef.current) load()
    }
    const timer = window.setInterval(tick, POLL_INTERVAL_MS)
    document.addEventListener('visibilitychange', tick)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', tick)
    }
  }, [anyBuilding, load])

  /* ── 预取一组题卡：点"开始学习"后练习页直接出题 ─────────────────── */
  const available = today ? today.due_count + today.new_count : 0
  // 新题只从建议的那份材料里取，所以按它估算这一组有几题；预取到了就以预取为准。
  const suggestedDeck = today?.decks.find(deck => deck.document_id === today.suggested_document_id)
  const estimatedSize = Math.min(count, (today?.due_count ?? 0) + (suggestedDeck?.new ?? 0))
  const prefetchKey = loadState === 'ready' && available > 0 && outbox.pending === 0
    ? `${today.date}|${count}|${estimatedSize}`
    : null
  const groupSize = prefetched?.key === prefetchKey && prefetched.size > 0
    ? prefetched.size
    : Math.max(1, estimatedSize)

  useEffect(() => {
    if (!prefetchKey || prefetchKeyRef.current === prefetchKey) return
    prefetchKeyRef.current = prefetchKey
    discardPrefetchedPracticeSession()
    startPracticeSession({ count })
      .then(result => {
        const session = normalizePracticeSession(result)
        if (session && mountedRef.current && prefetchKeyRef.current === prefetchKey) {
          savePrefetchedPracticeSession({ count, documentId: null, session })
          setPrefetched({ key: prefetchKey, size: session.cards.length })
        }
      })
      .catch(() => {
        // 预取只为省去等待；失败时练习页会自己再取一次。
      })
  }, [count, prefetchKey])

  /* ── 操作 ──────────────────────────────────────────────────────── */
  // 关掉后当天不再提示；第二天手机日期仍然可疑时再提示一次。
  const dismissClockNotice = () => {
    const day = localDateString()
    setClockNoticeDismissedOn(day)
    writeClockNoticeDismissedOn(day)
  }

  const chooseCount = (value) => {
    setCount(value)
    writePracticeCount(value)
  }

  const handleBuild = async (documentId) => {
    if (buildingId) return
    setBuildingId(documentId)
    setBuildError(null)
    try {
      const deck = normalizePracticeDeck((await buildPracticeDeck(documentId))?.deck)
      if (!mountedRef.current) return
      // 生成请求之前发出的刷新会带回旧状态，作废它，以这次的结果为准。
      requestIdRef.current += 1
      inFlightRef.current = false
      if (deck) {
        setToday(current => current && {
          ...current,
          decks: current.decks.map(item => (
            item.document_id === deck.document_id ? deck : item
          )),
        })
      } else {
        load()
      }
    } catch (error) {
      if (!mountedRef.current) return
      setBuildError({
        documentId,
        message: error?.status === 404
          ? '这份材料已经不存在了，列表已重新读取。'
          : error?.status
            ? error.message
            : standalone
              ? error?.message || '生成题卡时出错，请重试。'
              : '生成请求没有发出去，请检查网络后重试。',
      })
      if (error?.status === 404) load()
    } finally {
      if (mountedRef.current) setBuildingId(null)
    }
  }

  /* ── 渲染 ──────────────────────────────────────────────────────── */
  const decks = today?.decks ?? []
  const totalCards = decks.reduce((sum, deck) => sum + deck.total, 0)
  const buildingDecks = decks.filter(deck => deck.build.status === 'building')
  const failedDecks = decks.filter(deck => deck.build.status === 'failed')
  const unbuiltDecks = decks.filter(deck => deck.build.status === 'not_started')

  const renderAction = () => {
    const actionReason = !standalone
      ? buildActionReason({
        today,
        available,
        suggestedDeck,
        totalCards,
        buildingDecks,
        failedDecks,
        unbuiltDecks,
      })
      : null

    if (available > 0) {
      const reviewsDone = today.due_count === 0 && today.answered_today > 0
      return (
        <section className="today-card today-action" aria-labelledby="today-action-title">
          <h2 id="today-action-title" className="today-action-title">
            {reviewsDone ? '今天没有待复习的题了' : '开始今天的学习'}
          </h2>
          <p className="today-action-summary">
            {joinParts([
              today.due_count > 0 && `${today.due_count} 张到期复习`,
              today.new_count > 0 && `${today.new_count} 张新题`,
            ])}
          </p>
          {reviewsDone && <p className="today-action-desc">还有新题可以继续学。</p>}
          {actionReason && <p className="today-action-reason">{actionReason}</p>}
          <div className="today-count" role="group" aria-label="每组题量">
            {PRACTICE_COUNT_CHOICES.map(choice => (
              <button
                key={choice}
                type="button"
                className={`today-count-option ${count === choice ? 'active' : ''}`}
                aria-pressed={count === choice}
                onClick={() => chooseCount(choice)}
              >
                {choice} 题
              </button>
            ))}
          </div>
          <Link className="today-primary" to={practiceHref({ count })}>
            {reviewsDone ? '继续学新题' : '开始学习'}
          </Link>
          <p className="today-action-meta">
            这一组 {groupSize} 题，约 {estimateMinutes(groupSize)} 分钟
          </p>
        </section>
      )
    }

    if (totalCards === 0 && buildingDecks.length > 0) {
      const covered = buildingDecks.reduce((sum, deck) => sum + deck.build.covered_chunks, 0)
      const chunks = buildingDecks.reduce((sum, deck) => sum + deck.build.total_chunks, 0)
      return (
        <section className="today-card today-action" aria-labelledby="today-action-title">
          <h2 id="today-action-title" className="today-action-title">正在准备题卡</h2>
          <p className="today-action-desc">
            {chunks > 0 ? `已覆盖 ${covered} / ${chunks} 段。` : ''}
            出好的题会自动出现在这里，不用一直等着。
          </p>
          {actionReason && <p className="today-action-reason">{actionReason}</p>}
          {chunks > 0 && <ProgressMeter value={covered} max={chunks} label="题卡生成进度" />}
        </section>
      )
    }

    if (totalCards === 0 && failedDecks.length > 0) {
      const deck = failedDecks[0]
      return (
        <section className="today-card today-action" aria-labelledby="today-action-title">
          <h2 id="today-action-title" className="today-action-title">题卡没有生成成功</h2>
          <p className="today-action-desc today-error-text">
            {deck.build.error || '生成过程中出了问题。'}
          </p>
          {actionReason && <p className="today-action-reason">{actionReason}</p>}
          <button
            type="button"
            className="today-primary"
            disabled={Boolean(buildingId)}
            onClick={() => handleBuild(deck.document_id)}
          >
            {buildingId === deck.document_id ? '正在提交…' : '重试生成'}
          </button>
        </section>
      )
    }

    if (totalCards === 0 && unbuiltDecks.length > 0) {
      const target = unbuiltDecks.find(deck => deck.document_id === today.suggested_document_id)
        ?? unbuiltDecks[0]
      return (
        <section className="today-card today-action" aria-labelledby="today-action-title">
          <h2 id="today-action-title" className="today-action-title">先为材料生成题卡</h2>
          <p className="today-action-desc">
            根据「{target.document_id}」的内容出选择题和判断题，生成后就能开始练习。
          </p>
          {actionReason && <p className="today-action-reason">{actionReason}</p>}
          <button
            type="button"
            className="today-primary"
            disabled={Boolean(buildingId)}
            onClick={() => handleBuild(target.document_id)}
          >
            {buildingId === target.document_id ? '正在提交…' : '生成题卡'}
          </button>
        </section>
      )
    }

    return (
      <section className="today-card today-action today-action-done" aria-labelledby="today-action-title">
        <h2 id="today-action-title" className="today-action-title">
          {DailyPlan && plan?.items?.length ? '今天的碎片题卡已完成' : '今天的题都做完了'}
        </h2>
        <p className="today-action-desc">
          {buildingDecks.length > 0
            ? '新题正在准备中，稍后回来就能继续。'
            : '明天再来，到期的题会按遗忘曲线回到这里。'}
        </p>
        {actionReason && <p className="today-action-reason">{actionReason}</p>}
        {unbuiltDecks.length > 0 && (
          <p className="today-action-desc">
            还有 {unbuiltDecks.length} 份材料没有生成题卡，可以在下面的材料列表里生成。
          </p>
        )}
      </section>
    )
  }

  const renderDeck = (deck) => {
    const { status } = deck.build
    const name = deck.document_id
    const practicable = deck.new + deck.due > 0
    return (
      <li className="today-deck" key={name}>
        <div className="today-deck-head">
          <h3 className="today-deck-name" title={name}>{name}</h3>
          <span className={`today-deck-status status-${status}`}>
            {BUILD_STATUS_LABELS[status]}
          </span>
        </div>
        <p className="today-deck-counts">
          {deck.total > 0
            ? `新题 ${deck.new} · 待复习 ${deck.due} · 已掌握 ${deck.mastered}`
            : '还没有题卡'}
        </p>
        {status === 'building' && deck.build.total_chunks > 0 && (
          <div className="today-deck-build">
            <span>已覆盖 {deck.build.covered_chunks} / {deck.build.total_chunks} 段</span>
            <ProgressMeter
              value={deck.build.covered_chunks}
              max={deck.build.total_chunks}
              label={`${name} 的题卡生成进度`}
            />
          </div>
        )}
        {deck.build.skipped_windows > 0 && (
          <p className="today-deck-skipped">有 {deck.build.skipped_windows} 段内容没能出题</p>
        )}
        {status === 'failed' && (
          <p className="today-deck-error">{deck.build.error || '生成过程中出了问题。'}</p>
        )}
        {(practicable || status === 'not_started' || status === 'failed'
          || (status === 'ready' && deck.new === 0)) && (
          <div className="today-deck-actions">
            {practicable && (
              <Link
                className="today-deck-button primary"
                to={practiceHref({ count, documentId: name })}
                aria-label={`练这份：${name}`}
              >
                练这份
              </Link>
            )}
            {(status === 'not_started' || status === 'failed') && (
              <button
                type="button"
                className="today-deck-button"
                disabled={Boolean(buildingId)}
                aria-label={`${status === 'failed' ? '重试生成' : '生成题卡'}：${name}`}
                onClick={() => handleBuild(name)}
              >
                {buildingId === name ? '正在提交…' : status === 'failed' ? '重试生成' : '生成题卡'}
              </button>
            )}
            {status === 'ready' && deck.new === 0 && (
              <button
                type="button"
                className="today-deck-button"
                disabled={Boolean(buildingId)}
                aria-label={`继续出题：${name}`}
                onClick={() => handleBuild(name)}
              >
                {buildingId === name ? '正在提交…' : '继续出题'}
              </button>
            )}
          </div>
        )}
      </li>
    )
  }

  // 独立版本的作答直接记进本机的进度，没有"同步"这一步。
  const syncWord = standalone ? '保存' : '同步'
  // 缓存是前几天的：不能当作今天的进度显示。
  const staleDate = today && today.date !== localDateString() ? today.date : null
  const shownData = staleDate ? `${monthDay(staleDate)}的数据` : '上次的数据'
  const blockedMessage = {
    origin: `服务器不接受从这个网址发来的作答，${outbox.pending} 条作答已保留在本机。请部署者把当前网址加入 STUDYLOOP_TRUSTED_ORIGINS。`,
    forbidden: `服务器拒绝了作答上报，${outbox.pending} 条作答已保留在本机，之后会再试。`,
  }[outbox.blocked]

  return (
    <div className="today-page">
      {/* 独立版本的引擎才会给出 clock_suspect */}
      {today?.clock_suspect && clockNoticeDismissedOn !== localDateString() && (
        <div className="today-notice" role="alert">
          <span>手机的日期好像不对（比之前记录到的日期早），复习安排可能不准。请检查系统时间。</span>
          <button
            type="button"
            className="today-notice-action"
            aria-label="知道了，今天不再提示日期问题"
            onClick={dismissClockNotice}
          >
            知道了
          </button>
        </div>
      )}

      <header className="page-header">
        <h1 className="page-title">今日</h1>
        <p className="page-desc">{DailyPlan && plan ? '从今天的目标和到期复习开始，也可以用碎片时间练几张题卡。' : '每次几分钟，按遗忘曲线复习材料里的要点。'}</p>
      </header>

      {loadState === 'offline' && (
        <div className="today-notice" role="status">
          <span>
            {loadError?.offline
              ? `当前连不上服务器，显示的是${shownData}`
              : `${standalone ? '读取今天的安排时出错' : '服务器返回了错误'}（${loadError?.message}），显示的是${shownData}`}
          </span>
          <button type="button" className="today-notice-action" onClick={load}>重试</button>
        </div>
      )}

      {outbox.stalled > 0 && (
        <div className="today-notice" role="alert">
          <span>{outbox.stalled} 条作答暂时无法{syncWord}</span>
          <span className="today-notice-actions">
            <button
              type="button"
              className="today-notice-action"
              aria-label={`重试${syncWord}这些作答`}
              onClick={retryStalledPracticeReviews}
            >
              重试
            </button>
            <button
              type="button"
              className="today-notice-action"
              aria-label="放弃这些作答"
              onClick={discardStalledPracticeReviews}
            >
              放弃
            </button>
          </span>
        </div>
      )}

      {blockedMessage && (
        <p className="today-notice" role="status">{blockedMessage}</p>
      )}

      {!outbox.persistent && (
        <p className="today-notice" role="status">
          {standalone
            ? '这台设备不允许保存数据，关闭后作答和进度可能不会保留。'
            : '这个浏览器不允许保存数据：作答只保存在本页，关闭前请保持联网。'}
        </p>
      )}

      {!today && loadState === 'loading' && (
        <div className="today-loading" role="status">
          <span className="today-spinner" aria-hidden="true" />
          <p>正在读取今天的安排…</p>
        </div>
      )}

      {!today && loadState === 'error' && (
        <div className="load-error-state" role="alert">
          <p className="state-title">暂时读不到今天的安排</p>
          <p className="state-desc">{loadError?.message}</p>
          <button type="button" className="state-action" onClick={load}>重新加载</button>
        </div>
      )}

      {!standalone && <LearningHandoff />}
      {DailyPlan && loadState === 'ready' && Array.isArray(plan?.items) && (
        <DailyPlan plan={plan} date={today.date} refresh={load} />
      )}

      {today && decks.length === 0 && (
        <section className="today-card today-empty" aria-labelledby="today-empty-title">
          <h2 id="today-empty-title" className="today-action-title">还没有学习材料</h2>
          <p className="today-action-desc">
            {standalone
              ? '导入一份讲义、教材或笔记，系统会根据内容准备题卡，之后每天在这里练几题。'
              : '用自己的讲义或笔记生成每日练习题卡。'}
          </p>
          <Link className="today-primary" to="/documents">去添加材料</Link>
          {!standalone && (
            <ol className="today-guide" aria-label="首次使用指引">
              <li className="today-guide-step">
                <span className="today-guide-num" aria-hidden="true">1</span>
                <p>
                  <strong>选一份材料</strong>
                  上传自己的笔记，或在材料页试用内置示例。
                </p>
              </li>
              <li className="today-guide-step">
                <span className="today-guide-num" aria-hidden="true">2</span>
                <p>
                  <strong>决定从哪里开始</strong>
                  先生成
                  <Link className="today-guide-link" to="/learning-path">学习路径</Link>
                  ，也可以直接做
                  <Link className="today-guide-link" to="/quiz">专项测验</Link>
                  或尝试
                  <Link className="today-guide-link" to="/adaptive">自适应学习</Link>。
                </p>
              </li>
              <li className="today-guide-step">
                <span className="today-guide-num" aria-hidden="true">3</span>
                <p>
                  <strong>回来复习</strong>
                  在「今日」复习到期题目，到
                  <Link className="today-guide-link" to="/dashboard">学习报告与记忆管理</Link>
                  查看薄弱点、调整偏好。
                </p>
              </li>
            </ol>
          )}
        </section>
      )}

      {today && decks.length > 0 && (
        <>
          <section className="today-card today-progress" aria-labelledby="today-progress-title">
            <div className="today-progress-head">
              <h2 id="today-progress-title" className="today-eyebrow">
                {staleDate ? `${monthDay(staleDate)}的进度` : DailyPlan && plan ? '今日题卡进度' : '今日进度'}
              </h2>
              {outbox.delayed && (
                <span className="today-sync">{outbox.pending} 条作答待{syncWord}</span>
              )}
              <span className="today-streak">{DailyPlan && plan ? '连续练卡' : '连续学习'} {today.streak_days} 天</span>
            </div>
            {staleDate && (
              <p className="today-stale">这是 {monthDay(staleDate)}的数据，今天的进度还没取到。</p>
            )}
            <p className="today-progress-value">
              <strong>{today.answered_today}</strong>
              {today.daily_goal > 0 ? ` / ${today.daily_goal} 题` : ' 题'}
            </p>
            {today.daily_goal > 0 && (
              <ProgressMeter
                value={today.answered_today}
                max={today.daily_goal}
                label="今日目标进度"
              />
            )}
            <p className="today-progress-note">
              {joinParts([
                today.daily_goal > 0 && (
                  today.answered_today >= today.daily_goal
                    ? '今天的目标完成了'
                    : `再做 ${today.daily_goal - today.answered_today} 题完成今天的目标`
                ),
                today.answered_today > 0 && `答对 ${today.correct_today} 题`,
              ])}
            </p>
            {!standalone && (
              <div className="today-progress-footer">
                <Link className="today-inline-link" to="/dashboard">
                  查看学习报告与记忆管理
                </Link>
              </div>
            )}
          </section>

          {renderAction()}

          {buildError && (
            <div className="error-banner" role="alert">
              <span>「{buildError.documentId}」的题卡生成请求失败：{buildError.message}</span>
              <button
                type="button"
                className="error-close today-error-close"
                aria-label="关闭提示"
                onClick={() => setBuildError(null)}
              >
                ×
              </button>
            </div>
          )}

          <section className="today-decks" aria-labelledby="today-decks-title">
            <h2 id="today-decks-title" className="today-section-title">学习材料</h2>
            <ul className="today-deck-list">
              {decks.map(renderDeck)}
            </ul>
          </section>
        </>
      )}
    </div>
  )
}
