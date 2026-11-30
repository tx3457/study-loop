import { useEffect, useId, useRef, useState } from 'react'
import {
  getDocuments,
  readAuthToken,
  UNAUTHORIZED_EVENT,
  writeAuthToken,
} from '../api/client'
import './AuthGate.css'

/**
 * 访问令牌入口。
 * 后端开启共享访问令牌后，任何请求收到 401 都会在 window 上派发 UNAUTHORIZED_EVENT；
 * 这里接住后用全屏表单替换整个应用，令牌验证通过再刷新页面重新进入。
 * 平时直接渲染子组件，不额外发请求。
 */
export default function AuthGate({ children }) {
  const [locked, setLocked] = useState(false)

  useEffect(() => {
    const lock = () => setLocked(true)
    window.addEventListener(UNAUTHORIZED_EVENT, lock)
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, lock)
  }, [])

  return locked ? <TokenForm onUnlock={() => setLocked(false)} /> : children
}

function TokenForm({ onUnlock }) {
  // 出现这个界面时设备上已有令牌，说明它没通过验证（多半是部署时换了令牌）
  const [hadSavedToken] = useState(() => Boolean(readAuthToken()))
  const [token, setToken] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  // 令牌验证通过但浏览器不让保存：本次可以继续用，刷新后要重新输入。
  const [unsaved, setUnsaved] = useState(false)
  const inputRef = useRef(null)
  const continueRef = useRef(null)
  const inputId = useId()
  const errorId = useId()

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  function showError(message) {
    setError(message)
    setBusy(false)
    window.requestAnimationFrame(() => {
      inputRef.current?.focus()
      inputRef.current?.select()
    })
  }

  async function handleSubmit(event) {
    event.preventDefault()
    if (busy) return

    const value = token.trim()
    if (!value) {
      showError('请先输入访问令牌。')
      return
    }

    setBusy(true)
    setError('')
    const persisted = writeAuthToken(value)
    try {
      await getDocuments()
      if (persisted) {
        // 通过验证：刷新页面，让应用带着令牌从头加载
        window.location.reload()
        return
      }
      // 存不下来时刷新会丢掉令牌、又回到这里，所以不刷新，直接用内存里的令牌继续。
      setBusy(false)
      setUnsaved(true)
      window.requestAnimationFrame(() => continueRef.current?.focus())
    } catch (err) {
      if (err?.status === 401) {
        writeAuthToken('')
        showError('令牌不正确，请检查后重新输入。')
      } else if (err?.status) {
        showError(`服务器暂时无法响应（${err.status}），请稍后再试。`)
      } else {
        showError('连不上服务器，请检查网络后再试。')
      }
    }
  }

  return (
    <main className="auth-gate">
      <div className="auth-gate-card">
        <div className="auth-gate-mark" aria-hidden="true">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
            <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" />
            <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />
          </svg>
        </div>
        <h1 className="auth-gate-title">输入访问令牌</h1>
        <p className="auth-gate-desc">
          StudyLoop 开启了访问保护，请输入部署时设置的访问令牌。
        </p>
        <p className="auth-gate-hint">
          即服务器环境变量 STUDYLOOP_AUTH_TOKEN 的值。令牌只保存在这台设备的浏览器里。
        </p>
        {hadSavedToken && !error && (
          <p className="auth-gate-note">这台设备上保存的令牌没有通过验证，可能已经更换。</p>
        )}

        {unsaved ? (
          <div className="auth-gate-form">
            <p className="auth-gate-note" role="status">
              令牌验证通过。浏览器禁止保存数据，刷新后需要重新输入令牌。
            </p>
            <button
              ref={continueRef}
              type="button"
              className="auth-gate-submit"
              onClick={onUnlock}
            >
              继续使用
            </button>
          </div>
        ) : (
          <form className="auth-gate-form" onSubmit={handleSubmit} noValidate>
            <label className="auth-gate-label" htmlFor={inputId}>访问令牌</label>
            <div className="auth-gate-field">
              <input
                ref={inputRef}
                id={inputId}
                className="auth-gate-input"
                type={visible ? 'text' : 'password'}
                value={token}
                onChange={event => setToken(event.target.value)}
                autoComplete="current-password"
                autoCapitalize="off"
                autoCorrect="off"
                spellCheck={false}
                enterKeyHint="go"
                aria-invalid={error ? 'true' : 'false'}
                aria-describedby={errorId}
              />
              <button
                type="button"
                className="auth-gate-toggle"
                onClick={() => setVisible(current => !current)}
                aria-controls={inputId}
                aria-label={visible ? '隐藏令牌' : '显示令牌'}
              >
                {visible ? '隐藏' : '显示'}
              </button>
            </div>
            <p id={errorId} className="auth-gate-error" aria-live="assertive">{error}</p>
            <button
              type="submit"
              className="auth-gate-submit"
              aria-disabled={busy ? 'true' : undefined}
            >
              {busy ? '正在验证…' : '进入'}
            </button>
          </form>
        )}
      </div>
    </main>
  )
}
