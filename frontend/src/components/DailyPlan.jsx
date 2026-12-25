import { useState } from 'react'
import { Link } from 'react-router-dom'
import { updateMemoryPreferences } from '../api/client'
import { submitMemoryMutation } from '../state/memoryMutations'
import { planDay } from '../state/studySchedule'
import StudyAction from './StudyAction'
import './DailyPlan.css'

const TIMES = [5, 10, 20, 30, 45, 60]
const ACTIVITIES = {
  due_review: { kind: 'review', label: '到期复习', minutes: 5 },
  unresolved_error: { kind: 'error', label: '错题诊断', minutes: 8 },
  learning_goal: { kind: 'goal', label: '学习目标', minutes: 15 },
}

function readMinutes() {
  try {
    // Earlier releases stored unbound dates and criteria here. Never attach those to a new goal.
    const saved = JSON.parse(localStorage.getItem('study-loop.daily-plan.v1'))
    if (TIMES.includes(saved?.minutes)) return saved.minutes
  } catch { /* Private browsing. */ }
  return 20
}

export default function DailyPlan({ plan, date, refresh }) {
  const [localMinutes, setLocalMinutes] = useState(readMinutes)
  const details = plan.goal_plan
  const completed = details?.status === 'completed'
  const overdue = details?.status === 'overdue'
  const settings = {
    minutes: details?.daily_minutes || localMinutes,
    deadline: details?.deadline || '',
    criteria: details?.criteria || '',
    status: completed ? 'completed' : 'active',
  }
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
    tasks, minutes, deadline: completed ? null : settings.deadline, today: date, lastStudied: plan.last_studied,
  })

  async function save(values) {
    if (busy) return
    setBusy(true)
    setNotice('')
    try {
      const next = values.goal.trim()
      if (next || goal) {
        await submitMemoryMutation(['daily-goal'], updateMemoryPreferences, {
          expected_revision: values.revision,
          scope: 'global', set_preferences: next ? { learning_goal: next } : {},
          unset_keys: next ? [] : ['learning_goal'],
          ...(next && { goal_plan: {
            daily_minutes: values.minutes, deadline: values.deadline || null,
            criteria: values.criteria.trim(), status: values.status,
          } }),
        })
      }
      if (!next) {
        setLocalMinutes(values.minutes)
        try {
          localStorage.setItem('study-loop.daily-plan.v1', JSON.stringify({ minutes: values.minutes }))
        } catch {
          setNotice('浏览器无法保存时间，本次设置只在本页生效。')
        }
      }
      setDraft(null)
      setShort(false)
      await refresh()
    } catch (err) {
      setNotice(err.message || '保存失败，请重试。')
      if (err.status === 409) {
        await refresh()
        setNotice('计划已在其他地方修改。已保留草稿，请取消并重新打开最新计划。')
      }
    } finally {
      setBusy(false)
    }
  }

  function editGoal(value) {
    const reset = goal && draft.goal.trim() === goal && value.trim() !== goal
    setDraft({ ...draft, goal: value, ...(reset && { deadline: '', criteria: '', status: 'active' }) })
  }

  return (
    <section className="today-card daily-plan" aria-label="导师安排">
      <div className="daily-heading">
        <h2>{items.length ? '今天先学这些' : '和导师一起学'}</h2>
        <button type="button" onClick={() => {
          setDraft({ ...settings, goal, revision: plan.preference_revision })
          setNotice('')
        }} disabled={busy || !!draft}>{goal ? '调整计划' : '设置目标'}</button>
      </div>
      {draft && (
        <form onSubmit={event => { event.preventDefault(); save(draft) }}>
          <label>学习目标
            <input value={draft.goal} placeholder="例如，能独立解释反向传播" maxLength={160}
              onChange={e => editGoal(e.target.value)} />
          </label>
          <div className="daily-time">
            <label>每天可用时间
              <select value={draft.minutes} onChange={e => setDraft({ ...draft, minutes: Number(e.target.value) })}>
                {TIMES.map(n => <option key={n} value={n}>{n} 分钟</option>)}
              </select>
            </label>
            <label>目标日期（选填）
              <input type="date" value={draft.deadline} disabled={!draft.goal.trim()} onChange={e => setDraft({ ...draft, deadline: e.target.value })} />
            </label>
          </div>
          <label>验收标准（选填）
            <input value={draft.criteria} disabled={!draft.goal.trim()} maxLength={160} placeholder="例如，独立完成两道新题并口述推导"
              onChange={e => setDraft({ ...draft, criteria: e.target.value })} />
          </label>
          <p>{draft.goal.trim()
            ? '目标、时长、日期和验收标准一起保存到你的学习偏好。更换目标会清空原日期和标准。'
            : goal ? '保存会清除当前目标和验收标准，保留已有成绩。' : '无目标时，仅在本浏览器记住时长。'}</p>
          <button className="daily-save" disabled={busy || draft.revision !== plan.preference_revision}>{busy ? '保存中…' : '保存计划'}</button>
          <button type="button" disabled={busy} onClick={() => setDraft(null)}>取消</button>
        </form>
      )}
      {notice && <p role="status">{notice}</p>}
      {!draft && (
        <>
          {goal && (
            <div className="daily-heading">
              <p>{completed ? '自评已完成' : overdue ? '目标已过期，请调整日期' : '当前目标'} · {goal}</p>
              <button type="button" disabled={busy} onClick={() => save({
                ...settings, goal, revision: plan.preference_revision, status: completed ? 'active' : 'completed',
              })}>{completed ? '重新开启' : '标记完成'}</button>
            </div>
          )}
          {items.length > 0 ? (
            <>
              <div className="daily-heading">
                <p>预计 {minutes - remaining} 分钟{!completed && settings.deadline && ' · 目标日 ' + settings.deadline}</p>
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
            <p>{completed ? '自评不会改变成绩和复习安排。可以重新开启或设置新目标。'
              : overdue ? '调整日期后，目标会重新加入每日安排。'
                : goal ? '暂无待办任务。' : '设定一个具体目标，或直接让导师从一道问题开始了解你的基础。'}</p>
          )}
          <Link className="daily-tutor" to="/tutor">打开 AI 导师 <span aria-hidden="true">→</span></Link>
        </>
      )}
    </section>
  )
}
