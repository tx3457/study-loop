import { useEffect, useState } from 'react'
import { Link, Navigate, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import Practice from '../pages/Practice.jsx'
import Today from '../pages/Today.jsx'
import { flushPracticeOutbox } from '../state/practiceOutbox.js'
import { getEngine } from './engine/index.js'
import Materials from './pages/Materials.jsx'
import Mistakes from './pages/Mistakes.jsx'
import Settings from './pages/Settings.jsx'
import './App.css'

/* ═══════════════════════════════════════════════════════════════════
   独立版本的外壳：顶部较矮的品牌栏、底部四个标签（今日 / 材料 / 错题 / 设置）。
   练习页是沉浸模式，不显示顶栏和标签栏。
   ═══════════════════════════════════════════════════════════════════ */

const engine = getEngine()
// 题卡生成有进展时让今日页立即刷新；引用保持不变，订阅不会反复重建。
const subscribeEngine = listener => engine.subscribe(listener)

const TABS = [
  { to: '/today', icon: 'today', label: '今日' },
  { to: '/documents', icon: 'document', label: '材料' },
  { to: '/mistakes', icon: 'mistakes', label: '错题' },
  { to: '/settings', icon: 'settings', label: '设置' },
]

const IMMERSIVE_PATHS = new Set(['/practice'])

const ICONS = {
  today: <><rect x="3" y="5" width="18" height="16" rx="2" /><path d="M8 3v4M16 3v4M3 10h18" /><path d="m9 15 2 2 4-4" /></>,
  document: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6" /><path d="M8 13h8M8 17h8" /></>,
  mistakes: <><path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v17H6.5A2.5 2.5 0 0 0 4 21.5z" /><path d="M4 21.5A2.5 2.5 0 0 1 6.5 19H20v3H6.5" /><path d="m10 7.5 5 5M15 7.5l-5 5" /></>,
  settings: <><path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1" /><circle cx="15" cy="6" r="2" /><circle cx="9" cy="12" r="2" /><circle cx="17" cy="18" r="2" /></>,
}

function LineIcon({ name }) {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {ICONS[name]}
    </svg>
  )
}

function BrandMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" />
      <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />
    </svg>
  )
}

export default function App() {
  const { pathname } = useLocation()
  const [settings, setSettings] = useState(null)
  const immersive = IMMERSIVE_PATHS.has(pathname)
  const apiKeyMissing = settings !== null && !String(settings.api_key ?? '').trim()

  useEffect(() => {
    let active = true
    engine.getSettings()
      .then(value => { if (active) setSettings(value) })
      .catch(() => {
        // 读不到设置时不显示引导；设置页会给出具体的错误。
      })
    return () => { active = false }
  }, [])

  // 启动时把上次没记进进度的作答补上。
  useEffect(() => {
    flushPracticeOutbox()
  }, [])

  return (
    <div className={`sa-app${immersive ? ' sa-app-immersive' : ''}`}>
      <a className="sa-skip-link" href="#main-content">跳到主要内容</a>

      {!immersive && (
        <header className="sa-header">
          <span className="sa-brand">
            <span className="sa-brand-mark"><BrandMark /></span>
            StudyLoop
          </span>
        </header>
      )}

      <main id="main-content" className="sa-main">
        {!immersive && apiKeyMissing && (
          <p className="sa-key-notice" role="status">
            <span>还没有填写模型的 API Key，生成题卡前需要先填写。</span>
            {pathname !== '/settings' && (
              <Link className="sa-key-notice-link" to="/settings">去设置</Link>
            )}
          </p>
        )}
        <Routes>
          <Route path="/today" element={<Today standalone subscribe={subscribeEngine} />} />
          <Route path="/practice" element={<Practice standalone />} />
          <Route path="/documents" element={<Materials />} />
          <Route path="/mistakes" element={<Mistakes />} />
          <Route path="/settings" element={<Settings onSettingsChange={setSettings} />} />
          <Route path="*" element={<Navigate to="/today" replace />} />
        </Routes>
      </main>

      {!immersive && (
        <nav className="sa-tabs" aria-label="底部导航">
          {TABS.map(tab => (
            <NavLink
              key={tab.to}
              to={tab.to}
              className={({ isActive }) => `sa-tab${isActive ? ' active' : ''}`}
            >
              <LineIcon name={tab.icon} />
              <span className="sa-tab-label">{tab.label}</span>
            </NavLink>
          ))}
        </nav>
      )}
    </div>
  )
}
