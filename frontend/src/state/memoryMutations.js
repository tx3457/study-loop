import { createIdempotencyKey } from '../api/client'
import { isIdempotencyKey } from './recoveryValidation'

const fallback = new Map()

function readPending(slot) {
  if (fallback.has(slot)) return fallback.get(slot)
  try {
    return JSON.parse(globalThis.sessionStorage.getItem(slot))
  } catch {
    return null
  }
}

function writePending(slot, record) {
  try {
    if (record) globalThis.sessionStorage.setItem(slot, JSON.stringify(record))
    else globalThis.sessionStorage.removeItem(slot)
    fallback.delete(slot)
  } catch {
    fallback.set(slot, record)
  }
}

// A retry must carry the original revisions even if the first write succeeded
// and its response was lost. Only the action and its target identify a retry.
export async function submitMemoryMutation(slotKey, send, payload) {
  const slot = 'study-loop.memory.pending.v1.' + JSON.stringify(slotKey)
  const { expected_revision, expected_preference_revision, ...action } = payload
  const intent = JSON.stringify(action)
  const prior = readPending(slot)
  const reuse = prior?.intent === intent
    && isIdempotencyKey(prior.key)
    && Number.isSafeInteger(prior.expected_revision)
    && (expected_preference_revision == null || Number.isSafeInteger(prior.expected_preference_revision))
  const record = reuse
    ? prior
    : { key: createIdempotencyKey(), intent, expected_revision, expected_preference_revision }
  writePending(slot, record)

  const clearIfCurrent = () => {
    if (readPending(slot)?.key === record.key) writePending(slot, null)
  }
  try {
    const response = await send({
      ...action,
      expected_revision: record.expected_revision,
      expected_preference_revision: record.expected_preference_revision,
      idempotency_key: record.key,
    })
    clearIfCurrent()
    return response
  } catch (error) {
    const status = error?.status
    if (status >= 400 && status < 500 && status !== 408 && status !== 429) clearIfCurrent()
    throw error
  }
}
