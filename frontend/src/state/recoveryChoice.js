// This decision never mutates local recovery. Even a start without a reply
// must be resolved in its original page before another task can replace it.
export function recoveryChoice(current, sessionId, kind) {
  if (!['quiz', 'adaptive'].includes(kind) || typeof sessionId !== 'string' || !sessionId.trim()) return 'conflict'
  if (current === null) return 'new'
  const stored = current?.session?.[kind === 'quiz' ? 'session_id' : 'adaptive_session_id']
  if (!stored) return 'conflict'
  if (stored === sessionId) return 'resume'
  if (current.pending_answer || current.pending_submit) return 'conflict'
  if (kind === 'adaptive' && current.snapshot?.done === true) return 'new'
  if (kind === 'quiz' && current.intent?.kind === 'standard'
      && current.acknowledged_answer_count >= current.intent.request.count) return 'new'
  return 'conflict'
}
