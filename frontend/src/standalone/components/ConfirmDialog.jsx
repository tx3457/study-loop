import { useEffect, useId, useRef } from 'react'

/**
 * 确认对话框。用原生 <dialog> 的模态模式：焦点限制在对话框内、Esc 关闭、背景不可操作，
 * 都由浏览器处理。open 为 true 时打开；busy 期间不能关闭。
 * 系统也可能不经过 cancel 事件直接关掉对话框（例如安卓的返回手势），所以还要听 close：
 * 外面仍认为它开着时，当作取消；正在处理时重新打开，保持和外面的状态一致。
 */
export default function ConfirmDialog({
  open,
  title,
  children,
  confirmLabel,
  busyLabel,
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
}) {
  const dialogRef = useRef(null)
  const titleId = useId()
  const bodyId = useId()

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return
    if (open && !dialog.open) dialog.showModal()
    if (!open && dialog.open) dialog.close()
  }, [open])

  return (
    <dialog
      ref={dialogRef}
      className="sa-dialog"
      aria-labelledby={titleId}
      aria-describedby={bodyId}
      onCancel={(event) => {
        event.preventDefault()
        if (!busy) onCancel()
      }}
      onClose={(event) => {
        if (!open) return
        if (busy) event.currentTarget.showModal()
        else onCancel()
      }}
    >
      <h2 id={titleId} className="sa-dialog-title">{title}</h2>
      <div id={bodyId} className="sa-dialog-body">{children}</div>
      <div className="sa-dialog-actions">
        <button type="button" className="sa-button" disabled={busy} onClick={onCancel} autoFocus>
          取消
        </button>
        <button
          type="button"
          className={`sa-button ${danger ? 'sa-button-danger' : 'sa-button-primary'}`}
          disabled={busy}
          onClick={onConfirm}
        >
          {busy && busyLabel ? busyLabel : confirmLabel}
        </button>
      </div>
    </dialog>
  )
}
