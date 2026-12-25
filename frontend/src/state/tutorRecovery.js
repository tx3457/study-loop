const RECOVERY_KEY = 'study-loop.tutor.recovery.v1'
const VALID_MODES = new Set(['guide', 'direct', 'feynman', 'exam', 'interview', 'read', 'diagnose'])

function normalizeRecovery(value) {
  if (!value || typeof value !== 'object') return null
  const message = typeof value.message === 'string' ? value.message.trim() : ''
  const conversationId = typeof value.conversationId === 'string' ? value.conversationId : ''
  const idempotencyKey = typeof value.idempotencyKey === 'string' ? value.idempotencyKey : ''
  if (
    !message
    || message.length > 16000
    || !/^[A-Za-z0-9_-]{8,100}$/u.test(conversationId)
    || typeof value.useMemory !== 'boolean'
    || (value.documentId !== null && (
      typeof value.documentId !== 'string' || !value.documentId.trim() || value.documentId.length > 512
    ))
    || !/^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$/u.test(idempotencyKey)
    || !VALID_MODES.has(value.mode)
  ) return null
  const recovery = {
    message,
    conversationId,
    idempotencyKey,
    documentId: value.documentId,
    mode: value.mode,
    useMemory: value.useMemory,
  }
  if (Number.isInteger(value.turnCountBefore) && value.turnCountBefore >= 0) {
    recovery.turnCountBefore = value.turnCountBefore
  }
  return recovery
}

export function readTutorRecovery(storage) {
  try {
    const saved = JSON.parse((storage ?? globalThis.sessionStorage).getItem(RECOVERY_KEY) || 'null')
    return saved?.version === 1 ? normalizeRecovery(saved) : null
  } catch {
    return null
  }
}

export function writeTutorRecovery(request, storage) {
  const normalized = normalizeRecovery(request)
  if (!normalized) return false
  try {
    (storage ?? globalThis.sessionStorage).setItem(RECOVERY_KEY, JSON.stringify({ version: 1, ...normalized }))
    return true
  } catch {
    return false
  }
}

export function clearTutorRecovery(idempotencyKey, storage) {
  const current = readTutorRecovery(storage)
  if (!current || current.idempotencyKey !== idempotencyKey) return false
  try {
    (storage ?? globalThis.sessionStorage).removeItem(RECOVERY_KEY)
    return true
  } catch {
    return false
  }
}
