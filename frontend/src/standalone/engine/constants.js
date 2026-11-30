// 碎片练习本地引擎的常量。数值与 services/practice.py 保持一致，改动前先看那边的说明。

// 每次出题读几个连续片段、出几道题。两个片段约 1000 字，出三道题。
export const WINDOW_CHUNKS = 2
export const QUESTIONS_PER_WINDOW = 3
// 模型多给的题最多收这么多；题卡的顺序号是 片段号 × ORDER_STRIDE + 题在窗口里的位置。
export const MAX_QUESTIONS_PER_WINDOW = QUESTIONS_PER_WINDOW * 2
export const ORDER_STRIDE = 1000
// 一次后台生成处理几个窗口，这几个窗口并发出题；也是所有材料共用的出题并发上限。
export const BUILD_BATCH_WINDOWS = 3
// 一副题卡一张都还没有时，最多再往后多试几个窗口（开头可能是封面、目录等出不了题的内容）。
export const MAX_EMPTY_WINDOWS = 12
// 窗口文字太少（例如只有页眉）就跳过，不调用模型。
export const MIN_WINDOW_CHARS = 80
// 同一个窗口因为模型服务的问题连续失败这么多次后就跳过它。
export const MAX_WINDOW_FAILURES = 3
// 某份材料的新题少于这个数，取题时顺手在后台续出下一批。
export const TOPUP_THRESHOLD = 8
// 复习间隔达到这个天数算"已掌握"，只用于展示。
export const MASTERED_INTERVAL_DAYS = 21

export const MAX_QUESTION_CHARS = 600
export const MAX_OPTION_CHARS = 240
export const MAX_EXPLANATION_CHARS = 1200
export const MAX_SOURCE_CHARS = 800
export const MAX_APPLIED_REVIEWS = 500
// 离线作答最晚隔多少天送达仍算在作答当天；更早的按送达当天算。
export const MAX_LATE_REVIEW_DAYS = 30
export const MAX_DAYS_KEPT = 120
// 设备的今天比见过的最晚日期早这么多天，就提示手机时间可能不对。
export const CLOCK_SUSPECT_DAYS = 2
export const DEFAULT_EF = 2.5
export const MIN_EF = 1.3
export const MAX_EF = 5
// 复习间隔最长 100 年，日期加减不会超出范围。
export const MAX_INTERVAL_DAYS = 36500
// 复习次数、答错次数等计数的上限，只用于校验备份。
export const MAX_COUNTER = 100000
export const QUALITY_CORRECT = 4
export const QUALITY_WRONG = 2

// 一组题的数量上限，与 models/practice.py 的 PracticeSessionRequest 一致。
export const MIN_SESSION_CARDS = 1
export const MAX_SESSION_CARDS = 20

// 切片参数，与 services/chunker.py 一致。
export const CHUNK_SIZE = 500
export const MIN_CHUNK_SIZE = 100

export const BUILD_FAILED_MESSAGE = '题卡生成失败，请稍后重试'
export const NO_CARDS_MESSAGE = '这份材料没有生成出可用的题目，可以重试'
export const NO_CARDS_YET_MESSAGE = '材料前面这部分没有出成题，点重试会接着往后出'

export const DOCUMENT_NOT_FOUND_MESSAGE = '材料不存在或已删除'
export const CARD_NOT_FOUND_MESSAGE = '题卡不存在或已作废'
export const INVALID_CHOICE_MESSAGE = '所选选项不在这张题卡上'
export const REVIEW_NOT_SAVED_MESSAGE = '作答暂时没有保存成功，请稍后重试'
export const STORAGE_UNAVAILABLE_MESSAGE = '本地存储暂时不可用，请稍后重试'
export const STORAGE_FULL_MESSAGE = '手机存储空间不足，请清理一些空间后重试'
export const MATERIAL_EXISTS_MESSAGE = '已经有同名的材料'

export const DEFAULT_SETTINGS = Object.freeze({
  base_url: 'https://api.deepseek.com',
  model: 'deepseek-v4-flash',
  api_key: '',
  daily_goal: 10,
})

// 存储里的几个表。materials 以外都按 document_id 或 card_id 存一条一条的记录。
//   materials：材料概况；chunks：每份材料的全部片段（一条记录）；cards：题卡正文（写入后不改）；
//   schedule：每张题卡的排期；decks：每份材料的出题进度；meta：每日统计等小状态和设置。
export const STORE_NAMES = Object.freeze(['materials', 'chunks', 'cards', 'schedule', 'decks', 'meta'])

export const BACKUP_FORMAT = 'studyloop-practice-backup'
export const BACKUP_VERSION = 1
