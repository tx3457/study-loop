import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
// 字体随应用一起打包，不从第三方域名加载
import '@fontsource-variable/outfit'
import '@fontsource-variable/cormorant-garamond'
import '@fontsource-variable/cormorant-garamond/wght-italic.css'
import '../index.css'
import { setPracticeTransport } from '../api/client.js'
import { getEngine } from './engine/index.js'
import { createPracticeTransport } from './practiceTransport.js'
import App from './App.jsx'

/* 不依赖服务器的独立版本：材料、题卡和进度都在本机，碎片练习的请求交给本地引擎。
   不注册 Service Worker（打包进 app 的文件本来就在本地），也没有访问令牌界面。 */

// standalone.html 里的内联脚本发现 WebView 太旧时已经在页面上给出说明，这里不再启动。
if (!window.__STUDYLOOP_UNSUPPORTED__) {
  setPracticeTransport(createPracticeTransport(getEngine()))

  // 请求持久存储：手机空间紧张时，系统不会自动清掉题卡和进度。不支持或被拒绝都不影响使用。
  try {
    Promise.resolve(navigator.storage?.persist?.()).catch(() => {})
  } catch {
    // 个别 WebView 调用时直接抛错：同样不影响使用。
  }

  createRoot(document.getElementById('root')).render(
    <StrictMode>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </StrictMode>,
  )
}
