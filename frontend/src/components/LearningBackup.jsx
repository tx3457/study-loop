import { useRef, useState } from 'react'

import {
  deleteLearningBackup,
  getLearningBackup,
  putLearningBackup,
} from '../api/client'
import {
  buildLocalBackup,
  mergeBackupIntoStorage,
  serializeBackup,
  validateBackup,
} from '../state/learningBackup'

function downloadJson(snapshot) {
  const url = URL.createObjectURL(new Blob(
    [serializeBackup(snapshot)],
    { type: 'application/json;charset=utf-8' },
  ))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `StudyLoop-学习备份-${new Date().toISOString().slice(0, 10)}.json`
  anchor.click()
  setTimeout(() => URL.revokeObjectURL(url), 0)
}

function resultText(result) {
  return [
    `已新增 ${result.notes.added} 条笔记、${result.courses.added} 个课程。`,
    `因本机已有同 ID，跳过 ${result.notes.skipped} 条笔记、${result.courses.skipped} 个课程。`,
  ].join('')
}

export default function LearningBackup({ onLocalChange }) {
  const fileRef = useRef(null)
  const [busy, setBusy] = useState('')
  const [server, setServer] = useState(null)
  const [pending, setPending] = useState(null)
  const [notice, setNotice] = useState(null)

  const reportError = error => {
    setNotice({ tone: 'danger', text: error?.message || '备份操作失败，请稍后重试。' })
  }

  const loadServer = async () => {
    setBusy('load')
    setNotice(null)
    setPending(null)
    try {
      const response = await getLearningBackup()
      setServer({
        revision: response.revision,
        snapshot: response.snapshot ? validateBackup(response.snapshot) : null,
      })
    } catch (error) {
      reportError(error)
    } finally {
      setBusy('')
    }
  }

  const refreshAfterConflict = async error => {
    if (error?.status !== 409) return false
    try {
      const response = await getLearningBackup()
      setServer({
        revision: response.revision,
        snapshot: response.snapshot ? validateBackup(response.snapshot) : null,
      })
      setPending(null)
      setNotice({ tone: 'warning', text: '服务器备份版本已变化，已刷新当前版本。请核对后重新确认。' })
    } catch (refreshError) {
      reportError(refreshError)
    }
    return true
  }

  const exportLocal = () => {
    setNotice(null)
    try {
      downloadJson(buildLocalBackup())
      setNotice({ tone: 'success', text: '已导出笔记与课程分组的统一 JSON 备份。' })
    } catch (error) {
      reportError(error)
    }
  }

  const importLocal = async event => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    setBusy('import')
    setNotice(null)
    try {
      if (file.size > 8 * 1024 * 1024) throw new Error('备份文件过大，无法安全读取。')
      const parsed = JSON.parse(await file.text())
      const result = mergeBackupIntoStorage(parsed)
      onLocalChange?.()
      setNotice({ tone: 'success', text: resultText(result) })
    } catch (error) {
      reportError(error instanceof SyntaxError ? new Error('备份文件不是有效的 JSON。') : error)
    } finally {
      setBusy('')
    }
  }

  const startUpload = () => {
    try {
      setPending({ action: 'upload', revision: server.revision, snapshot: buildLocalBackup() })
      setNotice(null)
    } catch (error) {
      reportError(error)
    }
  }

  const confirmPending = async () => {
    if (!pending) return
    if (pending.action === 'merge') {
      setBusy('merge')
      try {
        const result = mergeBackupIntoStorage(pending.snapshot)
        setPending(null)
        onLocalChange?.()
        setNotice({ tone: 'success', text: resultText(result) })
      } catch (error) {
        reportError(error)
      } finally {
        setBusy('')
      }
      return
    }

    setBusy(pending.action)
    try {
      const response = pending.action === 'upload'
        ? await putLearningBackup(pending.revision, pending.snapshot)
        : await deleteLearningBackup(pending.revision)
      setServer({
        revision: response.revision,
        snapshot: response.snapshot ? validateBackup(response.snapshot) : null,
      })
      setPending(null)
      setNotice({
        tone: 'success',
        text: pending.action === 'upload' ? '本机版本已上传到服务器。' : '服务器学习备份已删除。',
      })
    } catch (error) {
      if (!(await refreshAfterConflict(error))) reportError(error)
    } finally {
      setBusy('')
    }
  }

  const pendingLabel = pending?.action === 'upload'
    ? '确认用当前本机版本替换服务器备份？'
    : pending?.action === 'merge'
      ? '确认将服务器版本合并到本机？同 ID 项会保留本机版本。'
      : '确认删除服务器学习备份？本机数据不会被删除。'

  return (
    <details className="learning-backup">
      <summary>备份与恢复</summary>
      <div className="learning-backup-body">
        <p>
          备份只包含已确认笔记和课程分组，不含材料原文、测验成绩或聊天记录。
          JSON 导入导出在本机完成。确认上传后，服务器才会收到这份备份。
        </p>
        <p className="learning-backup-retention">
          服务器保留一份备份，直到你删除或替换。能访问同一单用户实例的人也能读取它。导师不会自动读取备份。
        </p>
        <div className="learning-backup-actions">
          <button type="button" onClick={exportLocal} disabled={Boolean(busy)}>导出统一 JSON</button>
          <button type="button" onClick={() => fileRef.current?.click()} disabled={Boolean(busy)}>
            {busy === 'import' ? '正在导入…' : '导入并合并 JSON'}
          </button>
          <button type="button" onClick={loadServer} disabled={Boolean(busy)}>
            {busy === 'load' ? '正在查看…' : server ? '刷新服务器版本' : '查看服务器版本'}
          </button>
          <input
            ref={fileRef}
            className="learning-backup-file"
            type="file"
            accept="application/json,.json"
            onChange={importLocal}
            aria-label="选择学习备份 JSON"
          />
        </div>

        {server && (
          <div className="learning-backup-server" aria-label="服务器备份状态">
            <div>
              <strong>服务器版本 {server.revision}</strong>
              <span>
                {server.snapshot
                  ? `${server.snapshot.notes.length} 条笔记，${server.snapshot.courses.length} 个课程`
                  : '当前没有保存内容'}
              </span>
            </div>
            <div className="learning-backup-actions">
              <button type="button" onClick={startUpload} disabled={Boolean(busy)}>上传本机版本</button>
              {server.snapshot && (
                <button
                  type="button"
                  onClick={() => {
                    setPending({ action: 'merge', revision: server.revision, snapshot: server.snapshot })
                    setNotice(null)
                  }}
                  disabled={Boolean(busy)}
                >合并恢复到本机</button>
              )}
              {server.snapshot && (
                <button
                  className="learning-backup-danger"
                  type="button"
                  onClick={() => {
                    setPending({ action: 'delete', revision: server.revision })
                    setNotice(null)
                  }}
                  disabled={Boolean(busy)}
                >删除服务器版本</button>
              )}
            </div>
          </div>
        )}

        {pending && (
          <div className="learning-backup-confirm" role="alert">
            <p>{pendingLabel}</p>
            <div className="learning-backup-actions">
              <button type="button" onClick={() => setPending(null)} disabled={Boolean(busy)}>取消</button>
              <button className="notes-primary" type="button" onClick={confirmPending} disabled={Boolean(busy)}>
                {busy ? '正在处理…' : '确认执行'}
              </button>
            </div>
          </div>
        )}

        {notice && (
          <p className={`learning-backup-notice ${notice.tone}`} role={notice.tone === 'danger' ? 'alert' : 'status'}>
            {notice.text}
          </p>
        )}
      </div>
    </details>
  )
}
