import { Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { getKnowledgeCapabilities } from '../api/client'
import { flushPracticeOutbox } from '../state/practiceOutbox'
import './Layout.css'

const NAV_ITEMS = [
  { to: '/today', icon: 'today', label: '今日' },
  { to: '/tutor', icon: 'tutor', label: 'AI 导师' },
  { to: '/courses', icon: 'knowledge', label: '我的课程' },
  { to: '/documents', icon: 'document', label: '文档管理' },
  { to: '/notes', icon: 'notes', label: '学习笔记' },
  { to: '/knowledge-bases', icon: 'knowledge', label: '知识库', optional: true },
  { to: '/learning-path', icon: 'path', label: '学习路径' },
  { to: '/quiz', icon: 'quiz', label: '答题练习' },
  { to: '/autonomous', icon: 'agent', label: '自主 Agent' },
  { to: '/adaptive', icon: 'adaptive', label: '自适应辅导' },
  { to: '/dashboard', icon: 'report', label: '学习报告' },
]

// 手机底部标签栏：最常用的四项直达，其余功能收在"更多"打开的抽屉里。
const TAB_ITEMS = [
  { to: '/today', icon: 'today', label: '今日' },
  { to: '/documents', icon: 'document', label: '材料' },
  { to: '/quiz', icon: 'quiz', label: '答题' },
  { to: '/dashboard', icon: 'report', label: '报告' },
]

// 练习页在手机上是沉浸模式：不显示顶部品牌栏和底部标签栏。
const IMMERSIVE_PATHS = new Set(['/practice'])

const ICONS = {
  tutor: <><path d="M21 14a4 4 0 0 1-4 4H9l-6 4V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3z"/><path d="M8 8h8M8 13h5"/></>,
  notes: <><path d="M12 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7"/><path d="m18 2 4 4-10 10-5 1 1-5z"/></>,
  today: <><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M8 3v4M16 3v4M3 10h18"/><path d="m9 15 2 2 4-4"/></>,
  more: <><circle cx="5" cy="12" r="1.3"/><circle cx="12" cy="12" r="1.3"/><circle cx="19" cy="12" r="1.3"/></>,
  document: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h8"/></>,
  knowledge: <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H11v17H6.5A2.5 2.5 0 0 0 4 22z"/><path d="M20 5.5A2.5 2.5 0 0 0 17.5 3H13v17h4.5A2.5 2.5 0 0 1 20 22z"/></>,
  path: <><circle cx="6" cy="18" r="2"/><circle cx="18" cy="6" r="2"/><path d="M8 18h3a3 3 0 0 0 3-3V9a3 3 0 0 1 3-3"/></>,
  quiz: <><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L8 18l-4 1 1-4z"/></>,
  agent: <><rect x="4" y="7" width="16" height="13" rx="3"/><path d="M9 11h.01M15 11h.01M8 16h8M12 7V3M9 3h6"/></>,
  adaptive: <><path d="m3 8 9-5 9 5-9 5z"/><path d="M7 10.5V15c0 1.7 2.2 3 5 3s5-1.3 5-3v-4.5M21 8v6"/></>,
  report: <><path d="M4 19V9M10 19V5M16 19v-7M22 19H2"/></>,
}

function LineIcon({ name, size = 20 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {ICONS[name]}
    </svg>
  )
}

function BrandMark({ size = 28 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>
      <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>
    </svg>
  )
}

export default function Layout() {
  const { pathname } = useLocation()
  const [mobileOpen, setMobileOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia('(max-width: 768px)').matches
  )
  const [knowledgeAvailable, setKnowledgeAvailable] = useState(false)
  const menuButtonRef = useRef(null)
  const sidebarRef = useRef(null)
  const closeButtonRef = useRef(null)

  const closeMobileNavigation = useCallback(() => {
    setMobileOpen(false)
    window.requestAnimationFrame(() => menuButtonRef.current?.focus())
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    getKnowledgeCapabilities({ signal: controller.signal })
      .then(result => setKnowledgeAvailable(
        result?.enabled === true && result?.available === true,
      ))
      .catch(() => {})
    return () => controller.abort()
  }, [])

  // 应用启动和网络恢复时，把离线期间没送出去的练习作答补发出去。
  useEffect(() => {
    flushPracticeOutbox()
    const handleOnline = () => { flushPracticeOutbox() }
    window.addEventListener('online', handleOnline)
    return () => window.removeEventListener('online', handleOnline)
  }, [])

  useEffect(() => {
    const query = window.matchMedia('(max-width: 768px)')
    const syncViewport = () => {
      setIsMobile(query.matches)
      if (!query.matches) setMobileOpen(false)
    }
    query.addEventListener('change', syncViewport)
    return () => query.removeEventListener('change', syncViewport)
  }, [])

  useEffect(() => {
    if (!isMobile || !mobileOpen) return undefined

    const previousOverflow = document.body.style.overflow
    const focusFrame = window.requestAnimationFrame(() => closeButtonRef.current?.focus())
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        closeMobileNavigation()
        return
      }

      if (event.key === 'Tab') {
        const sidebar = sidebarRef.current
        if (!sidebar) return
        const focusable = [...sidebar.querySelectorAll(
          'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])'
        )]
        const first = focusable[0]
        const last = focusable.at(-1)

        if (!first || !last) return
        if (event.shiftKey && (document.activeElement === first || !sidebar.contains(document.activeElement))) {
          event.preventDefault()
          last.focus()
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault()
          first.focus()
        }
      }
    }

    document.body.style.overflow = 'hidden'
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      window.cancelAnimationFrame(focusFrame)
      document.body.style.overflow = previousOverflow
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [closeMobileNavigation, isMobile, mobileOpen])

  const navigationHidden = isMobile && !mobileOpen
  const immersive = IMMERSIVE_PATHS.has(pathname)
  const backgroundHidden = isMobile && mobileOpen
  const matchesPath = item => pathname === item.to || pathname.startsWith(`${item.to}/`)
  // 当前页不在四个标签里时由"更多"代表它，读屏也要能听到现在在哪一页。
  const morePage = TAB_ITEMS.some(matchesPath) ? null : NAV_ITEMS.find(matchesPath)

  return (
    <div className={`layout${immersive ? ' layout-immersive' : ''}`}>
      <a className="skip-link" href="#main-content">跳到主要内容</a>

      <header
        className="mobile-header"
        aria-hidden={backgroundHidden ? true : undefined}
        inert={backgroundHidden}
      >
        <NavLink className="mobile-brand" to="/today" aria-label="StudyLoop 首页" onClick={() => setMobileOpen(false)}>
          <span className="mobile-brand-mark"><BrandMark size={18} /></span>
          <span>StudyLoop</span>
        </NavLink>
      </header>

      <button
        type="button"
        className={`sidebar-backdrop ${mobileOpen ? 'visible' : ''}`}
        aria-label="关闭导航"
        aria-hidden="true"
        tabIndex={-1}
        onClick={closeMobileNavigation}
      />

      <aside
        ref={sidebarRef}
        id="primary-navigation"
        className={`sidebar ${mobileOpen ? 'open' : ''}`}
        role={isMobile ? 'dialog' : undefined}
        aria-modal={isMobile && mobileOpen ? true : undefined}
        aria-label="主要导航"
        aria-hidden={navigationHidden ? true : undefined}
        inert={navigationHidden}
      >
        <div className="sidebar-brand">
          <div className="brand-icon"><BrandMark /></div>
          <div className="brand-copy">
            <h1 className="brand-title">StudyLoop</h1>
            <p className="brand-subtitle">私人 AI 家教</p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            className="mobile-close"
            aria-label="关闭导航"
            tabIndex={navigationHidden ? -1 : undefined}
            onClick={closeMobileNavigation}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
              <path d="m6 6 12 12M18 6 6 18" />
            </svg>
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="学习功能">
          {NAV_ITEMS.filter(item => !item.optional || knowledgeAvailable).map(item => (
            <NavLink
              key={item.to}
              to={item.to}
              tabIndex={navigationHidden ? -1 : undefined}
              onClick={isMobile ? closeMobileNavigation : undefined}
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              <span className="nav-icon"><LineIcon name={item.icon} /></span>
              <span className="nav-label">{item.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="footer-divider" />
          <p className="footer-text">学习 · 练习 · 复测</p>
        </div>
      </aside>

      <main
        id="main-content"
        className="main-content"
        aria-hidden={backgroundHidden ? true : undefined}
        inert={backgroundHidden}
      >
        <Suspense fallback={<p role="status">正在打开页面…</p>}>
          <Outlet />
        </Suspense>
      </main>

      <nav
        className="tab-bar"
        aria-label="底部导航"
        aria-hidden={backgroundHidden ? true : undefined}
        inert={backgroundHidden}
      >
        {TAB_ITEMS.map(item => (
          <NavLink
            key={item.to}
            to={item.to}
            className={({ isActive }) => `tab-item ${isActive ? 'active' : ''}`}
          >
            <LineIcon name={item.icon} size={22} />
            <span className="tab-label">{item.label}</span>
          </NavLink>
        ))}
        <button
          ref={menuButtonRef}
          type="button"
          className={`tab-item ${morePage ? 'active' : ''}`}
          aria-label={morePage ? `更多，当前页面：${morePage.label}` : undefined}
          aria-expanded={mobileOpen}
          aria-controls="primary-navigation"
          aria-haspopup="dialog"
          onClick={() => setMobileOpen(true)}
        >
          <LineIcon name="more" size={22} />
          <span className="tab-label">更多</span>
        </button>
      </nav>
    </div>
  )
}
