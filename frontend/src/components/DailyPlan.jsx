import { useState } from 'react'
import { Link } from 'react-router-dom'
import { updateMemoryPreferences } from '../api/client'
import { submitMemoryMutation } from '../state/memoryMutations'
import { planDay } from '../state/studySchedule'
import StudyAction from './StudyAction'
import './DailyPlan.css'

const SETTINGS_KEY = 'study-loop.daily-plan.v1'
const TIMES = [5, 10, 20, 30, 45, 60]
const ACTIVITIES = {
  due_review: { kind: 'review', label: '到期复习', minutes: 5 },
  unresolved_error: { kind: 'error', label: '错题诊断', minutes: 8 },
  learning_goal: { kind: 'goal', label: '学习目标', minutes: 15 },
}

function readSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY))
    if (TIMES.includes(saved?.minutes) && typeof saved.deadline === 'string'
      && typeof saved.criteria === 'string') return saved
  } catch { /* Continue with defaults in private browsing. */ }
  return { minutes: 20, deadline: '', criteria: '' }
}

export default function DailyPlan({ plan, date, refresh }) {
  const [settings, setSettings] = useState(readSettings)
  const [draft, setDraft] = useState(null)
  const [short, setShort] = useState(false)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const minutes = short ? 5 : settings.minutes
  const goal = plan.current_goal || ''
  const candidates = [...plan.items]
  if (plan.goal && !candidates.some(row => row.item_id === plan.goal.item_id)) {
    candidates.push(plan.goal)
  }
  const tasks = candidates.filter(row => ACTIVITIES[row.kind]).map(row => {
    const activity = ACTIVITIES[row.kind]
    return { ...activity, id: row.item_id, row, minutes: Math.min(activity.minutes, minutes) }
  })
  const { items, remaining, recovering } = planDay({
    tasks, minutes, deadline: settings.deadline, today: date, lastStudied: plan.last_studied,
  })

  async function save(event) {
    event.preventDefault()
    if (busy) return
    setBusy(true)
    setNotice('')
    try {
      const next = draft.goal.trim()
      if (next !== goal) {
        await submitMemoryMutation(['daily-goal'], updateMemoryPreferences, {
          expected_revision: plan.preference_revision,
          scope: 'global', set_preferences: next ? { learning_goal: next } : {},
          unset_keys: next ? [] : ['learning_goal'],
        })
      }
      const local = { minutes: draft.minutes, deadline: draft.deadline, criteria: draft.criteria.trim() }
      setSettings(local)
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(local))
      } catch {
        setNotice('浏览器无法保存时间和验收标准，这些设置只在本页生效。')
      }
      setDraft(null)
      setShort(false)
      await refresh()
    } catch (err) {
      setNotice(err.message || '保存失败，请重试。')
      if (err.status === 409) await refresh()
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="today-card daily-plan" aria-label="导师安排">
      <div className="daily-heading">
        <h2>{items.length ? '今天先学这些' : '和导师一起学'}</h2>
        <button type="button" onClick={() => {
          setDraft({ ...settings, goal })
          setNotice('')
        }} disabled={busy || !!draft}>{goal ? '调整计划' : '设置目标'}</button>
      </div>
      {draft && (
        <form onSubmit={save}>
          <label>学习目标
            <input value={draft.goal} placeholder="例如，能独立解释反向传播" maxLength={160}
              onChange={e => setDraft({ ...draft, goal: e.target.value })} />
          </label>
          <div className="daily-time">
            <label>每天可用时间
              <select value={draft.minutes} onChange={e => setDraft({ ...draft, minutes: Number(e.target.value) })}>
                {TIMES.map(n => <option key={n} value={n}>{n} 分钟</option>)}
              </select>
            </label>
            <label>目标日期（选填）
              <input type="date" value={draft.deadline} onChange={e => setDraft({ ...draft, deadline: e.target.value })} />
            </label>
          </div>
          <label>验收标准（选填）
            <input value={draft.criteria} maxLength={160} placeholder="例如，独立完成两道新题并口述推导"
              onChange={e => setDraft({ ...draft, criteria: e.target.value })} />
          </label>
          <p>目标会更新全局学习偏好。时间、日期和验收标准仅保存在本浏览器。</p>
          <button className="daily-save" disabled={busy}>{busy ? '保存中…' : '保存计划'}</button>
          <button type="button" disabled={busy} onClick={() => setDraft(null)}>取消</button>
        </form>
      )}
      {notice && <p role="status">{notice}</p>}
      {!draft && (
        <>
          {items.length > 0 ? (
            <>
              <div className="daily-heading">
                <p>预计 {minutes - remaining} 分钟{settings.deadline && ' · 目标日 ' + settings.deadline}</p>
                {settings.minutes > 5 && (
                  <button type="button" onClick={() => setShort(!short)}>
                    {short ? '恢复完整安排' : '只有 5 分钟'}
                  </button>
                )}
              </div>
              {recovering && <p>隔了几天，今天先少学一点。从一项能完成的任务开始。</p>}
              <ol>
                {items.map(({ row, id, label, minutes: duration }) => (
                  <li key={id}>
                    <div>
                      <small>{label} · {duration} 分钟{row.document_id && ' · ' + row.document_id}</small>
                      <h3>{row.target}</h3>
                      <p>{row.kind === 'learning_goal' && settings.criteria
                        ? '验收标准：' + settings.criteria : row.evidence_summary}</p>
                    </div>
                    <StudyAction item={row} minutes={duration} criteria={settings.criteria} />
                  </li>
                ))}
              </ol>
            </>
          ) : (
            <p>设定一个具体目标，或直接让导师从一道问题开始了解你的基础。</p>
          )}
          <Link className="daily-tutor" to="/tutor">打开 AI 导师 <span aria-hidden="true">→</span></Link>
        </>
      )}
    </section>
  )
}
