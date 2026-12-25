import test from 'node:test';
import assert from 'node:assert/strict';
import { planDay } from './studySchedule.js';

test('selects feasible tasks in suggested order and skips oversized items', () => {
  const tasks = [
    { id: 'r1', kind: 'review', minutes: 15, title: 'Spaced review' },
    { id: 'e1', kind: 'error', minutes: 20, title: 'Fix past mistakes' },
    { id: 'g1', kind: 'goal', minutes: 10, title: 'Read section 1' },
    { id: 'g2', kind: 'goal', minutes: 10, title: 'Practice set' },
  ];

  const plan = planDay({
    tasks,
    minutes: 30,
    today: '2026-05-10',
    lastStudied: '2026-05-09',
    deadline: '2026-05-30',
  });

  assert.deepEqual(
    plan.items.map((item) => item.id),
    ['r1', 'g1'],
  );
  assert.equal(plan.remaining, 5);
  assert.equal(plan.recovering, false);
});

test('supports short days and zero or unschedulable budgets', () => {
  const tasks = [
    { id: 'r1', kind: 'review', minutes: 25, title: 'Long review' },
    { id: 'e1', kind: 'error', minutes: 10, title: 'Quick error drill' },
    { id: 'g1', kind: 'goal', minutes: 15, title: 'New lesson' },
  ];

  const shortPlan = planDay({ tasks, minutes: 10 });
  assert.deepEqual(
    shortPlan.items.map((item) => item.id),
    ['e1'],
  );
  assert.equal(shortPlan.remaining, 0);
  assert.equal(shortPlan.recovering, false);

  const tooShort = planDay({ tasks, minutes: 5 });
  assert.deepEqual(tooShort, { items: [], remaining: 5, recovering: false });

  const zeroDay = planDay({ tasks, minutes: 0 });
  assert.deepEqual(zeroDay, { items: [], remaining: 0, recovering: false });
});

test('enters recovery after missing 3 or more full days and eases workload', () => {
  const tasks = [
    { id: 'g1', kind: 'goal', minutes: 15, title: 'New chapter' },
    { id: 'e1', kind: 'error', minutes: 15, title: 'Error review' },
    { id: 'r1', kind: 'review', minutes: 15, title: 'Core review' },
    { id: 'r2', kind: 'review', minutes: 10, title: 'Quick recall' },
  ];

  // Missed 2 days (May 2, May 3): not recovering yet.
  const normal = planDay({
    tasks,
    minutes: 60,
    today: '2026-05-04',
    lastStudied: '2026-05-01',
  });
  assert.equal(normal.recovering, false);
  assert.deepEqual(
    normal.items.map((item) => item.id),
    ['g1', 'e1', 'r1', 'r2'],
  );
  assert.equal(normal.remaining, 5);

  // Missed 3 days (May 2, May 3, May 4): recovering, capped at 30m and 2 tasks, review first.
  const recovering = planDay({
    tasks,
    minutes: 60,
    today: '2026-05-05',
    lastStudied: '2026-05-01',
  });
  assert.equal(recovering.recovering, true);
  assert.deepEqual(
    recovering.items.map((item) => item.id),
    ['r1', 'r2'],
  );
  assert.equal(recovering.remaining, 35);
});

test('recovery keeps short days usable and falls back to one lightest feasible task', () => {
  const shortRecovery = planDay({
    tasks: [
      { id: 'r1', kind: 'review', minutes: 10, title: 'Warm-up review' },
      { id: 'g1', kind: 'goal', minutes: 10, title: 'New concept' },
    ],
    minutes: 10,
    today: '2026-05-10',
    lastStudied: '2026-05-01',
  });
  assert.equal(shortRecovery.recovering, true);
  assert.deepEqual(
    shortRecovery.items.map((item) => item.id),
    ['r1'],
  );
  assert.equal(shortRecovery.remaining, 0);

  // Target recovery budget is 15m (half of 30m), so fallback selects lightest <= 30m.
  const fallbackRecovery = planDay({
    tasks: [
      { id: 'g1', kind: 'goal', minutes: 25, title: 'Deep work' },
      { id: 'r1', kind: 'review', minutes: 20, title: 'Catch-up review' },
    ],
    minutes: 30,
    today: '2026-05-10',
    lastStudied: '2026-05-01',
  });
  assert.equal(fallbackRecovery.recovering, true);
  assert.deepEqual(
    fallbackRecovery.items.map((item) => item.id),
    ['r1'],
  );
  assert.equal(fallbackRecovery.remaining, 10);
});

test('prioritizes a feasible goal when deadline is within 7 days', () => {
  const tasks = [
    { id: 'r1', kind: 'review', minutes: 15, title: 'Review' },
    { id: 'e1', kind: 'error', minutes: 10, title: 'Errors' },
    { id: 'gBig', kind: 'goal', minutes: 30, title: 'Full mock exam' },
    { id: 'gFit', kind: 'goal', minutes: 15, title: 'Targeted goal' },
  ];

  const soon = planDay({
    tasks,
    minutes: 25,
    today: '2026-05-01',
    deadline: '2026-05-04',
  });
  assert.deepEqual(
    soon.items.map((item) => item.id),
    ['gFit', 'e1'],
  );
  assert.equal(soon.remaining, 0);

  const pair = [
    { id: 'r1', kind: 'review', minutes: 10, title: 'Review' },
    { id: 'g1', kind: 'goal', minutes: 10, title: 'Goal' },
  ];

  // Deadline today (0 days) and in 7 days both count as soon.
  assert.deepEqual(
    planDay({ tasks: pair, minutes: 10, today: '2026-05-01', deadline: '2026-05-01' }).items.map(
      (i) => i.id,
    ),
    ['g1'],
  );
  assert.deepEqual(
    planDay({ tasks: pair, minutes: 10, today: '2026-05-01', deadline: '2026-05-08' }).items.map(
      (i) => i.id,
    ),
    ['g1'],
  );

  // Deadline 8 days away or already passed does not override suggested order.
  assert.deepEqual(
    planDay({ tasks: pair, minutes: 10, today: '2026-05-01', deadline: '2026-05-09' }).items.map(
      (i) => i.id,
    ),
    ['r1'],
  );
  assert.deepEqual(
    planDay({ tasks: pair, minutes: 10, today: '2026-05-01', deadline: '2026-04-30' }).items.map(
      (i) => i.id,
    ),
    ['r1'],
  );
});

test('combines recovery mode and soon deadline without overloading', () => {
  const tasks = [
    { id: 'r1', kind: 'review', minutes: 10, title: 'Review' },
    { id: 'e1', kind: 'error', minutes: 10, title: 'Error drill' },
    { id: 'g1', kind: 'goal', minutes: 20, title: 'Milestone' },
    { id: 'g2', kind: 'goal', minutes: 15, title: 'Stretch goal' },
  ];

  const plan = planDay({
    tasks,
    minutes: 60,
    today: '2026-05-10',
    lastStudied: '2026-05-01',
    deadline: '2026-05-12',
  });

  assert.equal(plan.recovering, true);
  assert.deepEqual(
    plan.items.map((item) => item.id),
    ['g1', 'r1'],
  );
  assert.equal(plan.remaining, 30);
});

test('handles missing/invalid dates, leap years, and invalid task or budget inputs', () => {
  assert.deepEqual(planDay(), { items: [], remaining: 0, recovering: false });

  const tasks = [
    { id: 'bad0', kind: 'review', minutes: 0, title: 'Zero' },
    { id: 'badNeg', kind: 'review', minutes: -5, title: 'Negative' },
    { id: 'badNan', kind: 'review', minutes: Number.NaN, title: 'NaN' },
    { id: 'ok', kind: 'review', minutes: 10, title: 'Valid' },
  ];

  const invalidDates = planDay({
    tasks,
    minutes: 20,
    today: '2026-02-30',
    lastStudied: '2026-01-01',
    deadline: 'not-a-date',
  });
  assert.deepEqual(
    invalidDates.items.map((item) => item.id),
    ['ok'],
  );
  assert.equal(invalidDates.remaining, 10);
  assert.equal(invalidDates.recovering, false);

  // 2024 is a leap year: Feb 28 -> Mar 3 misses Feb 29, Mar 1, Mar 2 (3 days).
  assert.equal(
    planDay({ tasks, minutes: 20, today: '2024-03-03', lastStudied: '2024-02-28' }).recovering,
    true,
  );
  // 2025 is not a leap year: Feb 28 -> Mar 3 misses Mar 1, Mar 2 (2 days).
  assert.equal(
    planDay({ tasks, minutes: 20, today: '2025-03-03', lastStudied: '2025-02-28' }).recovering,
    false,
  );

  // Missing today disables date-based heuristics deterministically.
  assert.equal(
    planDay({ tasks, minutes: 20, lastStudied: '2020-01-01', deadline: '2026-05-01' }).recovering,
    false,
  );

  assert.deepEqual(planDay({ tasks, minutes: -10 }), {
    items: [],
    remaining: 0,
    recovering: false,
  });
});

test('never mutates input objects or arrays and isolates returned items', () => {
  const tasks = Object.freeze([
    Object.freeze({ id: 'r1', kind: 'review', minutes: 10, title: 'Review' }),
    Object.freeze({ id: 'e1', kind: 'error', minutes: 10, title: 'Errors' }),
    Object.freeze({ id: 'g1', kind: 'goal', minutes: 15, title: 'Goal' }),
  ]);
  const input = Object.freeze({
    tasks,
    minutes: 60,
    today: '2026-05-10',
    lastStudied: '2026-05-01',
    deadline: '2026-05-12',
  });

  const snapshot = structuredClone(tasks);
  const plan = planDay(input);

  assert.deepEqual(tasks, snapshot);
  plan.items[0].title = 'Mutated by caller';
  assert.equal(tasks[2].title, 'Goal');
});
