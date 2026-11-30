/* ═══════════════════════════════════════════════════════════════════
   把一段文字存成文件交给用户（导出备份用）

   安卓 app（Capacitor）里 WebView 不支持用链接下载文件：先写到应用的缓存目录，
   再调起系统分享面板，让用户存到"文件"或发给自己。普通浏览器里用下载链接。
   Capacitor 的插件只在 app 里按需加载。
   ═══════════════════════════════════════════════════════════════════ */

function isNativeApp() {
  return Boolean(globalThis.Capacitor?.isNativePlatform?.())
}

async function shareFromCache({ fileName, text, dialogTitle }) {
  const [{ Directory, Encoding, Filesystem }, { Share }] = await Promise.all([
    import('@capacitor/filesystem'),
    import('@capacitor/share'),
  ])
  const { uri } = await Filesystem.writeFile({
    path: fileName,
    data: text,
    directory: Directory.Cache,
    encoding: Encoding.UTF8,
  })
  try {
    await Share.share({ title: fileName, files: [uri], dialogTitle })
  } catch (error) {
    // 用户关掉了分享面板：不算出错。
    if (/cancel/i.test(String(error?.message ?? ''))) return { method: 'share', cancelled: true }
    throw error
  }
  return { method: 'share', cancelled: false }
}

function download({ fileName, text, mimeType }) {
  const url = URL.createObjectURL(new Blob([text], { type: mimeType }))
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  link.hidden = true
  document.body.append(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
  return { method: 'download', cancelled: false }
}

/**
 * 保存文字文件。返回 { method: 'share' | 'download', cancelled }。
 * dialogTitle 是安卓分享面板的标题。
 */
export async function saveTextFile({ fileName, text, mimeType = 'application/json', dialogTitle = fileName }) {
  if (isNativeApp()) return shareFromCache({ fileName, text, dialogTitle })
  return download({ fileName, text, mimeType })
}
