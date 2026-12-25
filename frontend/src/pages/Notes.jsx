import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import LessonText from '../components/LessonText'
import LearningBackup from '../components/LearningBackup'
import {
  deleteNote, notesAsMarkdown, readNotesState, saveNote,
  storageUsage, subscribeNotes, updateNote,
} from '../state/notes'
import './Notes.css'

function practicePrompt(notes) {
  return [
    '请根据以下学习材料和我的笔记逐题自测。先只出一道题，等我回答后再点评、纠偏并继续下一题。',
    '',
    ...notes.flatMap((note, index) => [
      `${index + 1}. 材料：${note.documentId || '未关联材料'}`,
      `笔记：${note.text}`,
      '',
    ]),
  ].join('\n').trim()
}

function downloadMarkdown(notes) {
  const url = URL.createObjectURL(new Blob([notesAsMarkdown(notes)], { type: 'text/markdown;charset=utf-8' }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `学习笔记-${new Date().toISOString().slice(0, 10)}.md`
  anchor.click()
  setTimeout(() => URL.revokeObjectURL(url), 0)
}

export default function Notes() {
  const [state, setState] = useState(readNotesState)
  const [draft, setDraft] = useState({ text: '', documentId: '' })
  const [query, setQuery] = useState('')
  const [material, setMaterial] = useState('')
  const [editing, setEditing] = useState(null)
  const [error, setError] = useState('')
  const refresh = () => setState(readNotesState())

  useEffect(() => subscribeNotes(refresh), [])

  const materials = useMemo(() => [...new Set(state.notes.map(note => note.documentId).filter(Boolean))].sort(), [state.notes])
  const visible = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase('zh-CN')
    return state.notes.filter(note => (
      (!material || note.documentId === material)
      && (!needle || `${note.documentId || ''}\n${note.text}`.toLocaleLowerCase('zh-CN').includes(needle))
    ))
  }, [material, query, state.notes])
  const usage = storageUsage()

  const persist = action => {
    setError('')
    try { action(); refresh(); return true } catch (caught) { setError(caught.message || '操作失败，内容仍保留在页面中。'); return false }
  }

  const addNote = event => {
    event.preventDefault()
    if (persist(() => saveNote(draft))) setDraft({ text: '', documentId: '' })
  }

  return (
    <div className="notes-page">
      <header className="notes-hero">
        <div>
          <p className="notes-kicker">默认保存在本机</p>
          <h1>学习笔记</h1>
          <p>收集讲解，写下自己的理解，也可以交给导师逐题提问。</p>
        </div>
        <div className="notes-hero-actions">
          <button type="button" onClick={() => downloadMarkdown(visible)} disabled={!visible.length}>导出 Markdown</button>
          {visible.length > 0 && (
            <Link to="/tutor" state={{ documentId: visible.every(note => note.documentId === visible[0].documentId) ? visible[0].documentId : '', prompt: practicePrompt(visible), mode: 'exam' }}>
              用当前笔记自测
            </Link>
          )}
        </div>
      </header>

      {!state.storageAvailable && <p className="notes-alert danger" role="alert">{state.message}</p>}
      {state.corrupted && <p className="notes-alert" role="alert">{state.message} {state.backedUp ? '新保存会基于已恢复内容继续。' : '备份失败，已暂停写入。'}</p>}
      {usage.nearLimit && <p className="notes-alert" role="status">本地笔记接近浏览器容量上限，请先导出备份。</p>}
      {error && <p className="notes-alert danger" role="alert">{error}</p>}

      <LearningBackup onLocalChange={refresh} />

      <section className="notes-grid">
        <form className="notes-compose" onSubmit={addNote}>
          <div className="notes-section-title"><span>新笔记</span><small>{draft.text ? '草稿未保存' : ''}</small></div>
          <label>关联材料（选填）
            <input value={draft.documentId} onChange={event => setDraft({ ...draft, documentId: event.target.value })} list="note-materials" placeholder="例如：线性代数.pdf" />
          </label>
          <label>笔记内容
            <textarea value={draft.text} onChange={event => setDraft({ ...draft, text: event.target.value })} rows="7" placeholder="记录核心概念、易错点或自己的理解…" />
          </label>
          <button className="notes-primary" disabled={!draft.text.trim() || !state.storageAvailable}>确认保存</button>
        </form>

        <section className="notes-library" aria-label="已保存笔记">
          <div className="notes-section-title"><span>{state.notes.length} 条已确认笔记</span><small>占用约 {usage.label}</small></div>
          <div className="notes-filters">
            <input aria-label="搜索笔记" value={query} onChange={event => setQuery(event.target.value)} placeholder="搜索材料或笔记内容" />
            <select aria-label="按材料筛选" value={material} onChange={event => setMaterial(event.target.value)}>
              <option value="">全部材料</option>
              {materials.map(item => <option key={item} value={item}>{item}</option>)}
            </select>
          </div>
          {!visible.length && <div className="notes-empty">{state.notes.length ? '没有匹配的笔记' : '还没有笔记。从一条真正想记住的内容开始。'}</div>}
          <div className="notes-list">
            {visible.map(note => (
              <article className="note-card" key={note.id}>
                <div className="note-meta"><span>{note.documentId || '未关联材料'}</span><time>{new Date(note.updatedAt).toLocaleDateString('zh-CN')}</time></div>
                {editing?.id === note.id ? (
                  <form onSubmit={event => {
                    event.preventDefault()
                    if (persist(() => updateNote(note.id, editing.text))) setEditing(null)
                  }}>
                    <textarea aria-label="编辑笔记内容" rows="6" value={editing.text} onChange={event => setEditing({ ...editing, text: event.target.value })} />
                    <div className="note-actions"><button type="button" onClick={() => setEditing(null)}>取消</button><button className="notes-primary">保存修改</button></div>
                  </form>
                ) : (
                  <>
                    <LessonText text={note.text} />
                    <div className="note-actions">
                      <Link to="/tutor" state={{ documentId: note.documentId || '', prompt: practicePrompt([note]), mode: 'exam' }}>逐题自测</Link>
                      <button type="button" onClick={() => setEditing({ id: note.id, text: note.text })}>编辑</button>
                      <button className="danger-text" type="button" onClick={() => { if (confirm('确定删除这条笔记？此操作无法撤销。')) persist(() => deleteNote(note.id)) }}>删除</button>
                    </div>
                  </>
                )}
              </article>
            ))}
          </div>
        </section>
      </section>
      <datalist id="note-materials">{materials.map(item => <option key={item} value={item} />)}</datalist>
    </div>
  )
}
