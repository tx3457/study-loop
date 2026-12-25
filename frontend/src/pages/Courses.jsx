import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { getDocuments, getTutorThreads, getUserProfile, getUserSessions } from '../api/client'
import { readNotesState } from '../state/notes'
import { readCoursesState, removeCourse, saveCourse, subscribeCourses } from '../state/courses'
import './Courses.css'

function documentIds(payload) {
  return (payload?.documents || []).map(item => (
    typeof item === 'string' ? item : item?.document_id
  )).filter(value => typeof value === 'string' && value.trim())
}

function blankCourse() {
  return { id: '', name: '', goal: '', documentIds: [] }
}

function readPrompt(documentId, course) {
  return `陪我阅读《${documentId}》，围绕“${course.goal || course.name}”先了解我的问题，再只根据这份材料引导我。`
}

function scoreSampleCount(sessions, documentId) {
  return sessions.reduce((count, session) => {
    if (session?.document_id !== documentId) return count
    if (session.type === 'archive') {
      if (typeof session.avg_correct_rate !== 'number' || !Number.isFinite(session.avg_correct_rate)) {
        return count
      }
      const archivedCount = Array.isArray(session.session_ids) && session.session_ids.length > 0
        ? session.session_ids.length
        : Number.isInteger(session.session_count) ? session.session_count : 0
      return count + Math.max(archivedCount, 0)
    }
    return count + (
      typeof session.correct_rate === 'number' && Number.isFinite(session.correct_rate) ? 1 : 0
    )
  }, 0)
}

export default function Courses() {
  const [local, setLocal] = useState(readCoursesState)
  const [documents, setDocuments] = useState([])
  const [threads, setThreads] = useState([])
  const [sessions, setSessions] = useState([])
  const [profile, setProfile] = useState(null)
  const [sourceErrors, setSourceErrors] = useState([])
  const [loading, setLoading] = useState(true)
  const [activeId, setActiveId] = useState(null)
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(blankCourse)
  const [error, setError] = useState('')
  const notesState = readNotesState()

  useEffect(() => subscribeCourses(() => setLocal(readCoursesState())), [])
  useEffect(() => {
    let active = true
    Promise.allSettled([getDocuments(), getTutorThreads({}), getUserProfile(), getUserSessions()]).then(results => {
      if (!active) return
      const errors = []
      if (results[0].status === 'fulfilled') setDocuments(documentIds(results[0].value))
      else errors.push('材料列表')
      if (results[1].status === 'fulfilled') setThreads(Array.isArray(results[1].value?.items) ? results[1].value.items : [])
      else errors.push('导师对话')
      if (results[2].status === 'fulfilled') setProfile(results[2].value)
      else errors.push('学习状态')
      if (results[3].status === 'fulfilled') setSessions(Array.isArray(results[3].value) ? results[3].value : [])
      else errors.push('成绩样本')
      setSourceErrors(errors)
      setLoading(false)
    })
    return () => { active = false }
  }, [])

  const selectedId = local.courses.some(course => course.id === activeId)
    ? activeId
    : (local.courses[0]?.id || null)
  const activeCourse = local.courses.find(course => course.id === selectedId) || null
  const documentSet = useMemo(() => new Set(documents), [documents])
  const mastery = profile?.topic_mastery && typeof profile.topic_mastery === 'object'
    ? profile.topic_mastery
    : {}

  const beginCreate = () => { setDraft(blankCourse()); setEditing(true); setError('') }
  const beginEdit = () => { setDraft({ ...activeCourse, documentIds: [...activeCourse.documentIds] }); setEditing(true); setError('') }
  const toggleDocument = documentId => setDraft(current => ({
    ...current,
    documentIds: current.documentIds.includes(documentId)
      ? current.documentIds.filter(item => item !== documentId)
      : [...current.documentIds, documentId],
  }))
  const persist = event => {
    event.preventDefault()
    setError('')
    try {
      const saved = saveCourse(draft)
      setLocal(readCoursesState())
      setActiveId(saved.id)
      setEditing(false)
    } catch (caught) { setError(caught.message || '无法保存课程分组。') }
  }
  const remove = () => {
    if (!activeCourse || !confirm(`移除课程“${activeCourse.name}”？源材料、笔记和对话不会删除。`)) return
    try { removeCourse(activeCourse.id); setLocal(readCoursesState()); setEditing(false) }
    catch (caught) { setError(caught.message || '无法移除课程分组。') }
  }

  return (
    <div className="courses-page">
      <header className="courses-hero">
        <div><p className="courses-kicker">默认保存在本机</p><h1>我的课程</h1>
          <p>按课程整理材料和目标。可在「学习笔记」中备份课程分组。</p></div>
        <button className="courses-primary" type="button" onClick={beginCreate}>新建课程</button>
      </header>
      <p className="courses-boundary">课程按材料汇总笔记和学习记录。陪读和测验每次使用所选的一份材料。</p>
      {local.message && <p className="courses-alert" role="alert">{local.message}</p>}
      {notesState.message && <p className="courses-alert" role="alert">笔记：{notesState.message}</p>}
      {sourceErrors.length > 0 && <p className="courses-alert" role="status">暂时无法读取：{sourceErrors.join('、')}。已保存的课程分组仍可使用。</p>}
      {error && <p className="courses-alert danger" role="alert">{error}</p>}

      <div className={local.courses.length ? 'courses-layout' : ''}>
        {local.courses.length > 0 && <aside className="courses-list" aria-label="课程列表">
          {local.courses.map(course => (
            <button className={course.id === selectedId ? 'active' : ''} type="button" key={course.id} onClick={() => { setActiveId(course.id); setEditing(false) }}>
              <strong>{course.name}</strong><span>{course.documentIds.length} 份材料</span>
            </button>
          ))}
        </aside>}

        <section className="course-workspace">
          {editing ? (
            <form className="course-form" onSubmit={persist}>
              <h2>{draft.id ? '修改课程' : '新建课程'}</h2>
              <label>课程名称<input autoFocus value={draft.name} onChange={event => setDraft({ ...draft, name: event.target.value })} maxLength="80" /></label>
              <label>学习目标<textarea value={draft.goal} onChange={event => setDraft({ ...draft, goal: event.target.value })} rows="3" maxLength="500" placeholder="例如：理解核心概念并完成章节测验" /></label>
              <fieldset><legend>选择材料（可多选）</legend>
                {!documents.length && <p>{loading ? '正在读取材料…' : '暂无可选材料；已失效的绑定仍会保留。'}</p>}
                {documents.map(documentId => <label className="course-check" key={documentId}>
                  <input type="checkbox" checked={draft.documentIds.includes(documentId)} onChange={() => toggleDocument(documentId)} />{documentId}
                </label>)}
                {draft.documentIds.filter(id => !documentSet.has(id)).map(id => <label className="course-check missing" key={id}>
                  <input type="checkbox" checked onChange={() => toggleDocument(id)} />{id}（资料缺失，取消勾选可移出分组）
                </label>)}
              </fieldset>
              <div className="course-form-actions"><button type="button" onClick={() => setEditing(false)}>取消</button><button className="courses-primary">保存课程</button></div>
            </form>
          ) : activeCourse ? (
            <>
              <div className="course-heading"><div><h2>{activeCourse.name}</h2><p>{activeCourse.goal || '尚未填写学习目标'}</p></div>
                <div><button type="button" onClick={beginEdit}>修改</button><button className="danger" type="button" onClick={remove}>移除分组</button></div></div>
              {!activeCourse.documentIds.length && <p className="courses-empty">这个课程还没有绑定材料。修改课程即可添加。</p>}
              <div className="course-materials">
                {activeCourse.documentIds.map(documentId => {
                  const available = documentSet.has(documentId)
                  const relatedThreads = threads.filter(thread => (
                    thread?.document_id === documentId && typeof thread.conversation_id === 'string'
                  ))
                  const relatedNotes = notesState.notes.filter(note => note.documentId === documentId)
                  const score = mastery[documentId]
                  const sampleCount = scoreSampleCount(sessions, documentId)
                  return <article className="course-material" key={documentId}>
                    <div className="material-title"><h3>{documentId}</h3>{!available && <span>资料缺失</span>}</div>
                    <dl><div><dt>近期测验表现</dt><dd>{typeof score === 'number' && Number.isFinite(score) ? `${Math.round(score * 100)}%` : '暂无记录'}</dd></div>
                      <div><dt>相关对话</dt><dd>{relatedThreads.length} 个</dd></div><div><dt>相关笔记</dt><dd>{relatedNotes.length} 条</dd></div></dl>
                    {typeof score === 'number' && Number.isFinite(score) && (
                      <p className="course-score-note">
                        {sampleCount > 0
                          ? `可核验成绩样本：${sampleCount} 次已记录测验。`
                          : '当前接口未提供可核验的分材料样本数。'}
                        该数值是近期成绩的平滑结果，不代表知识点已掌握。
                      </p>
                    )}
                    {relatedThreads.length > 0 && <div className="related-threads" aria-label={`${documentId} 的相关对话`}>
                      {relatedThreads.map(thread => <Link key={thread.conversation_id} to="/tutor" state={{ conversationId: thread.conversation_id }}>
                        {thread.title || '未命名对话'}
                      </Link>)}
                    </div>}
                    {available ? <div className="material-actions">
                      <Link to="/tutor" state={{ documentId, prompt: readPrompt(documentId, activeCourse), mode: 'read' }}>陪伴阅读</Link>
                      <Link to={`/quiz?${new URLSearchParams({ document_id: documentId })}`}>开始测验</Link>
                    </div> : <p className="missing-copy">已保留历史关联。请修改课程，选择可用的材料。</p>}
                  </article>
                })}
              </div>
            </>
          ) : <div className="courses-empty large">选择或新建一门课程，开始整理自己的学习材料。</div>}
        </section>
      </div>
    </div>
  )
}
