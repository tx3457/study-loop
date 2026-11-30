import { useEffect, useState } from 'react'
import { flushPracticeOutboxWithin, pendingPracticeReviewCount } from '../../state/practiceOutbox.js'
import { getEngine } from '../engine/index.js'
import './Mistakes.css'

/* ═══════════════════════════════════════════════════════════════════
   错题 — 还没答对的题，按材料分组

   最近答错的在前；每条显示题干、正确答案和解析，原文依据默认折叠。
   ═══════════════════════════════════════════════════════════════════ */

const engine = getEngine()
const OPTION_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F']
// 读错题前先把刚答完、还没记进进度的作答补上，最多等这么久。
const FLUSH_WAIT_MS = 2000

async function readMistakes() {
  if (pendingPracticeReviewCount() > 0) await flushPracticeOutboxWithin(FLUSH_WAIT_MS)
  return engine.listMistakes()
}

function monthDay(date) {
  const [, month, day] = String(date ?? '').split('-').map(Number)
  return month && day ? `${month} 月 ${day} 日` : ''
}

// 保持引擎给的顺序（最近答错的在前），材料按它最近一道错题的先后排。
function groupByMaterial(mistakes) {
  const groups = new Map()
  for (const mistake of mistakes) {
    if (!groups.has(mistake.document_id)) groups.set(mistake.document_id, [])
    groups.get(mistake.document_id).push(mistake)
  }
  return [...groups].map(([documentId, items]) => ({ documentId, items }))
}

function answerText(mistake) {
  const option = mistake.options?.[mistake.answer_index] ?? ''
  return mistake.type === 'true_false' ? option : `${OPTION_LETTERS[mistake.answer_index]}. ${option}`
}

export default function Mistakes() {
  const [mistakes, setMistakes] = useState(null)
  const [loadError, setLoadError] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let active = true
    readMistakes()
      .then(list => {
        if (!active) return
        setMistakes(Array.isArray(list) ? list : [])
        setLoadError(null)
      })
      .catch(error => {
        if (active) setLoadError(error?.message || '读取错题时出错。')
      })
    return () => { active = false }
  }, [attempt])

  const retry = () => {
    setLoadError(null)
    setAttempt(value => value + 1)
  }

  return (
    <div className="mistakes-page">
      <header className="page-header">
        <h1 className="page-title">错题</h1>
        <p className="page-desc">这些题会在到期时回到练习里，答对后从这里消失。</p>
      </header>

      {mistakes === null && !loadError && (
        <div className="sa-loading" role="status">
          <span className="sa-spinner" aria-hidden="true" />
          <p>正在读取错题…</p>
        </div>
      )}

      {loadError && (
        <div className="load-error-state" role="alert">
          <p className="state-title">暂时读不到错题</p>
          <p className="state-desc">{loadError}</p>
          <button type="button" className="state-action" onClick={retry}>重新读取</button>
        </div>
      )}

      {mistakes?.length === 0 && (
        <section className="sa-empty" aria-labelledby="mistakes-empty-title">
          <h2 id="mistakes-empty-title" className="sa-empty-title">目前没有错题</h2>
          <p className="sa-empty-desc">练习里答错的题会出现在这里。</p>
        </section>
      )}

      {groupByMaterial(mistakes ?? []).map(group => (
        <section
          key={group.documentId}
          className="mistakes-group"
          aria-label={`${group.documentId}，${group.items.length} 道错题`}
        >
          <h2 className="mistakes-group-title">
            <span className="mistakes-group-name" title={group.documentId}>{group.documentId}</span>
            <span className="mistakes-group-count">{group.items.length} 题</span>
          </h2>
          <ol className="mistakes-list">
            {group.items.map(mistake => (
              <li key={mistake.card_id} className="mistakes-item">
                <p className="mistakes-meta">
                  {[
                    mistake.lapses > 0 && `答错 ${mistake.lapses} 次`,
                    monthDay(mistake.last_wrong_on) && `最近一次 ${monthDay(mistake.last_wrong_on)}`,
                  ].filter(Boolean).join(' · ')}
                </p>
                <h3 className="mistakes-question">{mistake.question}</h3>
                <p className="mistakes-answer">
                  <span className="mistakes-answer-label">正确答案</span>
                  <span>{answerText(mistake)}</span>
                </p>
                {mistake.explanation && <p className="mistakes-explanation">{mistake.explanation}</p>}
                {mistake.source && (
                  <details className="mistakes-source">
                    <summary>原文依据</summary>
                    <div className="mistakes-source-body">
                      {mistake.page_number && <p className="mistakes-source-page">第 {mistake.page_number} 页</p>}
                      <blockquote>{mistake.source}</blockquote>
                    </div>
                  </details>
                )}
              </li>
            ))}
          </ol>
        </section>
      ))}
    </div>
  )
}
