import assert from 'node:assert/strict'
import test from 'node:test'

import {
  buildGoalScopePayload,
  buildPrerequisitePracticeIntent,
  collectConceptOptions,
  normalizeLearningKnowledgeReview,
} from './learningKnowledge.js'

test('normalizes missing review sections without inventing progress or evidence', () => {
  assert.deepEqual(normalizeLearningKnowledgeReview(null), {
    goalProgress: null,
    goals: [],
    recentEvidence: [],
    misconceptions: [],
    prerequisiteSuggestions: [],
    prerequisites: [],
    links: [],
    teachingMethodReviews: [],
  })
})

test('keeps evidence traceability and defaults missing hint state to unknown', () => {
  const review = normalizeLearningKnowledgeReview({
    goals: [],
    recent_evidence: [{
      evidence_id: 'ev-1',
      document_id: 'algorithms.pdf',
      business_date: '2026-12-24',
      question_index: 2,
      attribution_status: 'verified',
      hint_status: 'unknown',
      correct: false,
      answer: 'must never reach the UI',
    }],
  })

  assert.deepEqual(review.recentEvidence, [{
    evidenceId: 'ev-1',
    documentId: 'algorithms.pdf',
    businessDate: '2026-12-24',
    questionIndex: 2,
    attributionStatus: 'verified',
    helpStatus: 'unknown',
    correct: false,
    conceptId: '',
    conceptLabel: '',
    sourceKind: 'historical',
  }])
  assert.equal('answer' in review.recentEvidence[0], false)
})

test('builds a revisioned goal scope payload from trimmed concepts only', () => {
  assert.deepEqual(buildGoalScopePayload({
    expectedRevision: 7,
    concepts: [
      { conceptId: 'dp', label: ' 动态规划 ' },
      { conceptId: '', label: 'ignore' },
    ],
  }), {
    expected_revision: 7,
    concepts: [{ concept_id: 'dp', label: '动态规划' }],
  })
})

test('normalizes existing goals and combines a selected bound scope with progress', () => {
  const review = normalizeLearningKnowledgeReview({
    revision: 5,
    goals: [{
      goal_id: 'goal-1',
      title: '掌握动态规划',
      document_id: null,
      goal_plan: { status: 'active' },
      bound_scope: {
        goal_id: 'goal-1', document_id: 'algorithms.pdf', scope_version: 2,
        concepts: [{ concept_id: 'dp', label: '动态规划' }],
      },
    }],
    goal_progress: {
      goal_id: 'goal-1', scope_version: 2, verified: 0, total: 1,
      items: [{ concept_id: 'dp', label: '动态规划', status: 'needs_retest', reason: '最近失败' }],
    },
  })

  assert.equal(review.goals[0].isBound, true)
  assert.equal(review.goalProgress.title, '掌握动态规划')
  assert.equal(review.goalProgress.documentId, 'algorithms.pdf')
  assert.equal(review.goalProgress.items[0].status, 'needs_retest')
})

test('normalizes teaching reviews without turning an unknown status into a causal claim', () => {
  const review = normalizeLearningKnowledgeReview({
    teaching_reviews: [{
      review_id: 'review-1',
      label: '提示引导',
      summary: '暂时没有后续成绩可用于观察',
      method: 'hint',
      status: 'unknown',
      causal_claim: false,
      observations: [],
    }],
  })

  assert.deepEqual(review.teachingMethodReviews, [{
    reviewId: 'review-1',
    label: '提示引导',
    summary: '暂时没有后续成绩可用于观察',
    method: 'hint',
    status: 'unknown',
    causalClaim: false,
    observations: [],
  }])
})

test('collects selectable concepts only from returned goal scopes and attributed evidence', () => {
  const review = normalizeLearningKnowledgeReview({
    goals: [{
      goal_id: 'goal-1', title: '算法', document_id: 'algorithms.pdf', goal_plan: {},
      bound_scope: {
        goal_id: 'goal-1', document_id: 'algorithms.pdf', scope_version: 1,
        concepts: [{ concept_id: 'dp', label: '动态规划' }],
      },
    }],
    recent_evidence: [{
      evidence_id: 'ev-1', document_id: 'algorithms.pdf', concept_id: 'recursion',
      concept_label: '递归', attribution_status: 'verified', hint_status: 'unknown',
    }, {
      evidence_id: 'ev-2', document_id: 'algorithms.pdf', concept_id: 'guess-only',
      concept_label: '', attribution_status: 'unknown', hint_status: 'unknown',
    }],
  })

  assert.deepEqual(collectConceptOptions(review, 'algorithms.pdf'), [
    { conceptId: 'dp', label: '动态规划', documentId: 'algorithms.pdf' },
    { conceptId: 'recursion', label: '递归', documentId: 'algorithms.pdf' },
  ])
})

test('builds a confirmable tutor practice draft from an accepted prerequisite suggestion', () => {
  assert.deepEqual(buildPrerequisitePracticeIntent({
    status: 'accepted',
    documentId: 'algorithms.pdf',
    prerequisite: { conceptId: 'recursion', label: '递归' },
    dependent: { conceptId: 'dp', label: '动态规划' },
  }), {
    documentId: 'algorithms.pdf',
    prompt: '请用一道新情境题检查我对「递归」的理解，说明它与「动态规划」的关系。这个先修微测可以跳过。',
    mode: 'guide',
    action: 'practice',
    count: 1,
  })
  assert.equal(buildPrerequisitePracticeIntent({ status: 'pending' }), null)
})
