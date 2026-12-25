const MS_PER_DAY = 86_400_000;
const ISO_DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

const RECOVERY_MISSED_DAYS = 3;
const RECOVERY_BUDGET_RATIO = 0.5;
const RECOVERY_MAX_ITEMS = 2;
const SHORT_DAY_MINUTES = 15;
const DEADLINE_SOON_DAYS = 7;

const RECOVERY_KIND_PRIORITY = Object.freeze({
  review: 0,
  error: 1,
  goal: 3,
});

function parseIsoDate(value) {
  if (typeof value !== 'string') return null;
  const match = ISO_DATE_RE.exec(value);
  if (!match) return null;

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const ms = Date.UTC(year, month - 1, day);
  const date = new Date(ms);

  if (
    date.getUTCFullYear() !== year ||
    date.getUTCMonth() !== month - 1 ||
    date.getUTCDate() !== day
  ) {
    return null;
  }

  return ms / MS_PER_DAY;
}

function normalizeKind(kind) {
  return typeof kind === 'string' ? kind.trim().toLowerCase() : '';
}

function isFeasibleTask(task, maxMinutes) {
  return (
    task !== null &&
    typeof task === 'object' &&
    typeof task.minutes === 'number' &&
    Number.isFinite(task.minutes) &&
    task.minutes > 0 &&
    task.minutes <= maxMinutes
  );
}

function recoveryRank(task) {
  const kind = normalizeKind(task.kind);
  return Object.hasOwn(RECOVERY_KIND_PRIORITY, kind)
    ? RECOVERY_KIND_PRIORITY[kind]
    : 2;
}

function promoteFeasibleGoal(tasks, primaryBudget, fallbackBudget) {
  let goalIndex = tasks.findIndex(
    (task) => normalizeKind(task.kind) === 'goal' && task.minutes <= primaryBudget,
  );

  if (goalIndex === -1 && fallbackBudget > primaryBudget) {
    goalIndex = tasks.findIndex(
      (task) => normalizeKind(task.kind) === 'goal' && task.minutes <= fallbackBudget,
    );
  }

  if (goalIndex <= 0) return tasks;

  return [
    tasks[goalIndex],
    ...tasks.slice(0, goalIndex),
    ...tasks.slice(goalIndex + 1),
  ];
}

export function planDay({
  tasks = [],
  minutes = 0,
  deadline,
  today,
  lastStudied,
} = {}) {
  const budget =
    typeof minutes === 'number' && Number.isFinite(minutes) && minutes > 0
      ? Math.floor(minutes)
      : 0;

  const todayDay = parseIsoDate(today);
  const lastStudiedDay = parseIsoDate(lastStudied);
  const deadlineDay = parseIsoDate(deadline);

  const missedDays =
    todayDay !== null && lastStudiedDay !== null
      ? Math.max(0, todayDay - lastStudiedDay - 1)
      : 0;
  const recovering = missedDays >= RECOVERY_MISSED_DAYS;

  const daysUntilDeadline =
    todayDay !== null && deadlineDay !== null ? deadlineDay - todayDay : null;
  const deadlineSoon =
    daysUntilDeadline !== null &&
    daysUntilDeadline >= 0 &&
    daysUntilDeadline <= DEADLINE_SOON_DAYS;

  if (budget === 0 || !Array.isArray(tasks) || tasks.length === 0) {
    return { items: [], remaining: budget, recovering };
  }

  let candidates = tasks.filter((task) => isFeasibleTask(task, budget));
  if (candidates.length === 0) {
    return { items: [], remaining: budget, recovering };
  }

  const targetBudget = recovering
    ? Math.min(
        budget,
        Math.max(SHORT_DAY_MINUTES, Math.floor(budget * RECOVERY_BUDGET_RATIO)),
      )
    : budget;
  const maxItems = recovering ? RECOVERY_MAX_ITEMS : Infinity;

  if (recovering) {
    candidates.sort((a, b) => recoveryRank(a) - recoveryRank(b));
  }

  if (deadlineSoon) {
    candidates = promoteFeasibleGoal(candidates, targetBudget, budget);
  }

  const items = [];
  let used = 0;

  for (const task of candidates) {
    if (items.length >= maxItems) break;
    if (used + task.minutes <= targetBudget) {
      items.push({ ...task });
      used += task.minutes;
    }
  }

  // If every feasible task exceeds the reduced recovery target, pick one lightest task.
  if (recovering && items.length === 0) {
    let lightest = candidates[0];
    for (let i = 1; i < candidates.length; i += 1) {
      if (candidates[i].minutes < lightest.minutes) {
        lightest = candidates[i];
      }
    }
    items.push({ ...lightest });
    used = lightest.minutes;
  }

  return {
    items,
    remaining: budget - used,
    recovering,
  };
}
