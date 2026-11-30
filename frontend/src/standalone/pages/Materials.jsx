import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { localDateString } from '../../api/client.js'
import { flushPracticeOutboxWithin, pendingPracticeReviewCount } from '../../state/practiceOutbox.js'
import {
  discardPrefetchedPracticeSession,
  normalizePracticeDeck,
  normalizePracticeToday,
  readPracticeCount,
} from '../../state/practiceStore.js'
import ConfirmDialog from '../components/ConfirmDialog.jsx'
import { getEngine } from '../engine/index.js'
import { FILE_ACCEPT, SUPPORTED_TYPES_TEXT } from '../import/index.js'
import { importController, useImportState } from '../importStore.js'
import { messageOf, sentence } from '../messages.js'
import './Materials.css'

/* ═══════════════════════════════════════════════════════════════════
   材料 — 导入文件、查看每份材料的题卡情况、练这份、删除

   文件在手机里解析成文字后交给本地引擎；导入成功后自动开始生成题卡。
   导入的状态在 importStore 里，离开这一页再回来仍是同一次导入；
   离开时停止读文件（大 PDF 可能要读很久），已经在保存的会做完。
   ═══════════════════════════════════════════════════════════════════ */

const engine = getEngine()
// 读题卡情况前先把刚答完、还没记进进度的作答补上，最多等这么久。
const FLUSH_WAIT_MS = 2000

const BUILD_STATUS_LABELS = {
  not_started: '未生成',
  building: '生成中',
  ready: '可练习',
  complete: '已全部出题',
  failed: '生成失败',
}

function practiceHref(documentId) {
  const params = new URLSearchParams({ document: documentId, count: String(readPracticeCount()) })
  return `/practice?${params}`
}

function formatChars(count) {
  if (count >= 10_000) return `约 ${(count / 10_000).toFixed(1).replace(/\.0$/, '')} 万字`
  return `${count} 字`
}

function monthDay(iso) {
  const date = iso ? new Date(iso) : null
  return date && !Number.isNaN(date.getTime()) ? `${date.getMonth() + 1} 月 ${date.getDate()} 日` : ''
}

function importButtonLabel({ phase, progress }) {
  if (phase === 'reading') {
    return progress ? `正在读取第 ${progress.page} / ${progress.total} 页…` : '正在读取…'
  }
  if (phase === 'saving') return '正在导入…'
  if (phase === 'confirm') return '等待确认…'
  return '导入材料'
}

export default function Materials() {
  const [materials, setMaterials] = useState(null) // null：还在读取
  const [decks, setDecks] = useState({})
  const [loadError, setLoadError] = useState(null)
  const [deleteNotice, setDeleteNotice] = useState(null) // { tone: success | error, text }
  const [deleteCandidate, setDeleteCandidate] = useState(null)
  const [deletingId, setDeletingId] = useState(null)
  const [buildingId, setBuildingId] = useState(null)
  const [buildError, setBuildError] = useState(null) // { documentId, message }
  const importState = useImportState()
  const importing = importState.phase !== 'idle'
  const inputRef = useRef(null)
  const requestIdRef = useRef(0)

  const load = useCallback(async () => {
    const requestId = ++requestIdRef.current
    try {
      if (pendingPracticeReviewCount() > 0) await flushPracticeOutboxWithin(FLUSH_WAIT_MS)
      const [list, today] = await Promise.all([
        engine.listMaterials(),
        engine.getToday({ localDate: localDateString() }),
      ])
      if (requestId !== requestIdRef.current) return
      const deckList = normalizePracticeToday(today)?.decks ?? []
      setMaterials(Array.isArray(list) ? list : [])
      setDecks(Object.fromEntries(deckList.map(deck => [deck.document_id, deck])))
      setLoadError(null)
    } catch (error) {
      if (requestId !== requestIdRef.current) return
      setLoadError(messageOf(error, '读取材料列表时出错。'))
    }
  }, [])

  // 进入页面时读取一次；题卡生成有进展、导入存进了新材料时再读。
  useEffect(() => {
    load()
    let revision = importController.getState().revision
    const unsubscribeEngine = engine.subscribe(() => { load() })
    const unsubscribeImport = importController.subscribe(() => {
      const next = importController.getState().revision
      if (next !== revision) {
        revision = next
        load()
      }
    })
    return () => {
      unsubscribeEngine()
      unsubscribeImport()
      requestIdRef.current += 1
    }
  }, [load])

  // 离开材料页时停止读文件，回来后可以重新选。
  useEffect(() => () => { importController.cancel() }, [])

  /* ── 导入 ──────────────────────────────────────────────────────── */
  const handleFileChosen = (event) => {
    const file = event.target.files?.[0]
    // 清空选择，同一个文件改完后可以再选一次。
    event.target.value = ''
    if (!file) return
    setDeleteNotice(null)
    setBuildError(null)
    importController.start(file)
  }

  /* ── 生成、删除 ────────────────────────────────────────────────── */
  const handleBuild = async (documentId) => {
    if (buildingId) return
    setBuildingId(documentId)
    setBuildError(null)
    try {
      const result = await engine.buildDeck({ documentId, localDate: localDateString() })
      const deck = normalizePracticeDeck(result?.deck)
      if (deck) setDecks(current => ({ ...current, [deck.document_id]: deck }))
    } catch (error) {
      setBuildError({ documentId, message: messageOf(error, '生成题卡时出错，请重试。') })
    } finally {
      setBuildingId(null)
      load()
    }
  }

  const handleDelete = async () => {
    const documentId = deleteCandidate
    if (!documentId || deletingId) return
    setDeletingId(documentId)
    importController.dismissNotice()
    try {
      await engine.deleteMaterial(documentId)
      discardPrefetchedPracticeSession()
      setDeleteNotice({ tone: 'success', text: `已删除「${documentId}」和它的题卡、复习进度。` })
    } catch (error) {
      setDeleteNotice({ tone: 'error', text: `没有删除「${documentId}」：${sentence(messageOf(error, '请重试'))}` })
    } finally {
      setDeletingId(null)
      setDeleteCandidate(null)
      load()
    }
  }

  /* ── 渲染 ──────────────────────────────────────────────────────── */
  const notice = deleteNotice ?? importState.notice
  const existing = importState.existing
  const renderMaterial = (material) => {
    const name = material.document_id
    const deck = decks[name] ?? normalizePracticeDeck({ document_id: name })
    const { status } = deck.build
    const practicable = deck.new + deck.due > 0
    return (
      <li key={name} className="materials-item">
        <div className="materials-item-head">
          <h3 className="materials-name" title={name}>{name}</h3>
          <span className={`materials-status status-${status}`}>{BUILD_STATUS_LABELS[status]}</span>
        </div>
        <p className="materials-meta">
          {material.chunk_count} 个片段 · {formatChars(material.char_count ?? 0)}
        </p>
        <p className="materials-counts">
          {deck.total > 0
            ? `新题 ${deck.new} · 待复习 ${deck.due} · 已掌握 ${deck.mastered}`
            : '还没有题卡'}
        </p>
        {status === 'building' && deck.build.total_chunks > 0 && (
          <div className="materials-build">
            <span>已覆盖 {deck.build.covered_chunks} / {deck.build.total_chunks} 段</span>
            <div
              className="materials-meter"
              role="progressbar"
              aria-label={`${name} 的题卡生成进度`}
              aria-valuemin={0}
              aria-valuemax={deck.build.total_chunks}
              aria-valuenow={Math.min(deck.build.covered_chunks, deck.build.total_chunks)}
            >
              <span style={{ width: `${Math.round((deck.build.covered_chunks / deck.build.total_chunks) * 100)}%` }} />
            </div>
          </div>
        )}
        {deck.build.skipped_windows > 0 && (
          <p className="materials-skipped">有 {deck.build.skipped_windows} 段内容没能出题</p>
        )}
        {status === 'failed' && (
          <p className="materials-error">{deck.build.error || '生成过程中出了问题。'}</p>
        )}
        {buildError?.documentId === name && (
          <p className="materials-error" role="alert">{buildError.message}</p>
        )}
        <div className="sa-actions">
          {practicable && (
            <Link className="sa-button sa-button-soft" to={practiceHref(name)} aria-label={`练这份：${name}`}>
              练这份
            </Link>
          )}
          {(status === 'not_started' || status === 'failed') && (
            <button
              type="button"
              className="sa-button"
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
              className="sa-button"
              disabled={Boolean(buildingId)}
              aria-label={`继续出题：${name}`}
              onClick={() => handleBuild(name)}
            >
              {buildingId === name ? '正在提交…' : '继续出题'}
            </button>
          )}
          <button
            type="button"
            className="sa-button sa-button-quiet-danger"
            disabled={deletingId === name}
            aria-label={`删除：${name}`}
            onClick={() => setDeleteCandidate(name)}
          >
            删除
          </button>
        </div>
      </li>
    )
  }

  return (
    <div className="materials-page">
      <header className="page-header">
        <h1 className="page-title">材料</h1>
        <p className="page-desc">导入讲义、教材或笔记，会根据内容生成选择题和判断题。</p>
      </header>

      <section className="sa-card materials-import" aria-labelledby="materials-import-title">
        <h2 id="materials-import-title" className="materials-sr-only">导入材料</h2>
        <input
          ref={inputRef}
          id="materials-file"
          className="materials-sr-only"
          type="file"
          accept={FILE_ACCEPT}
          tabIndex={-1}
          aria-hidden="true"
          disabled={importing}
          onChange={handleFileChosen}
        />
        <button
          type="button"
          className="materials-import-button"
          disabled={importing}
          aria-busy={importing}
          onClick={() => inputRef.current?.click()}
        >
          {importButtonLabel(importState)}
        </button>
        {importState.phase === 'reading' && (
          <button
            type="button"
            className="sa-button materials-import-cancel"
            onClick={() => importController.cancel()}
          >
            停止读取
          </button>
        )}
        <p className="materials-import-hint">
          支持 {SUPPORTED_TYPES_TEXT}，单个文件不超过 30MB。扫描版 PDF 和图片暂不支持。
        </p>
        <p className="materials-sr-only" role="status">
          {importing && importState.fileName ? `正在导入「${importState.fileName}」` : ''}
        </p>
        {notice && (
          <p className={`sa-message sa-message-${notice.tone}`} role={notice.tone === 'error' ? 'alert' : 'status'}>
            {notice.text}
          </p>
        )}
      </section>

      {materials === null && !loadError && (
        <div className="sa-loading" role="status">
          <span className="sa-spinner" aria-hidden="true" />
          <p>正在读取材料…</p>
        </div>
      )}

      {loadError && (
        <div className="load-error-state" role="alert">
          <p className="state-title">暂时读不到材料列表</p>
          <p className="state-desc">{loadError}</p>
          <button type="button" className="state-action" onClick={load}>重新读取</button>
        </div>
      )}

      {materials?.length === 0 && (
        <section className="sa-empty" aria-labelledby="materials-empty-title">
          <h2 id="materials-empty-title" className="sa-empty-title">还没有材料</h2>
          <p className="sa-empty-desc">
            点上面的"导入材料"，选一份 {SUPPORTED_TYPES_TEXT} 文件。扫描版 PDF 和图片暂不支持。
          </p>
        </section>
      )}

      {materials?.length > 0 && (
        <section aria-labelledby="materials-list-title">
          <h2 id="materials-list-title" className="materials-section-title">
            已导入 {materials.length} 份
          </h2>
          <ul className="materials-list">{materials.map(renderMaterial)}</ul>
        </section>
      )}

      <ConfirmDialog
        open={Boolean(deleteCandidate)}
        title={`删除「${deleteCandidate ?? ''}」？`}
        confirmLabel="删除"
        busyLabel="正在删除…"
        danger
        busy={Boolean(deletingId)}
        onConfirm={handleDelete}
        onCancel={() => setDeleteCandidate(null)}
      >
        <p>这份材料的题卡和复习进度会一起删除，删除后不能恢复。</p>
      </ConfirmDialog>

      <ConfirmDialog
        open={importState.phase === 'confirm'}
        title={`替换「${existing?.document_id ?? ''}」？`}
        confirmLabel="替换"
        danger={Boolean(existing?.has_progress)}
        onConfirm={() => importController.confirmReplace()}
        onCancel={() => importController.cancel()}
      >
        <p>
          已经有一份同名的材料（{existing?.chunk_count ?? 0} 个片段，{formatChars(existing?.char_count ?? 0)}
          {monthDay(existing?.added_at) ? `，${monthDay(existing.added_at)}导入` : ''}）。继续导入会用新文件替换它。
        </p>
        {existing?.has_progress
          ? <p className="materials-replace-warning">原来的题卡和复习进度不保留。</p>
          : <p>它还没有复习进度，替换后会按新内容重新生成题卡。</p>}
      </ConfirmDialog>
    </div>
  )
}
