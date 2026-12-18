"""碎片练习（题卡 + 间隔重复）单测：纯逻辑 + InMemoryStore，不调用模型。

覆盖：
  1) card_from_question：答案与选项的对应、不合格题目被丢弃
  2) build_deck_batch：按片段顺序分批生成、去重、失败后从原处重试、空窗口继续往后
  3) start_session：到期在前、新题按顺序、积压时留一题给新内容、材料范围、自动续题
  4) record_review：SM-2 推进与重置、幂等重放、retry、同一天不重复推进、错题本联动
  5) today_summary：计数、连续天数、建议材料、同名材料重新上传后旧题卡作废

运行：python -m pytest tests/test_practice.py -q
"""

from __future__ import annotations

import asyncio
import sys
import unittest
import uuid
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from openai import APIStatusError

from models.quiz import Question, QuizResponse
from services import practice
from services.memory import get_bank_events, list_errors, read_bank_state, resolve_error
from services.provider_config import ProviderConfigurationError
from services.retry import RetryExhausted
from services.practice import (
    NO_CARDS_MESSAGE,
    NO_CARDS_YET_MESSAGE,
    PracticeCardNotFoundError,
    PracticeDocumentNotFoundError,
    PracticeInvalidChoiceError,
    PracticeStorageError,
    build_deck_batch,
    card_from_question,
    record_review,
    request_build,
    resolve_today,
    start_session,
    today_summary,
)

DAY0 = date(2026, 11, 30)


def _collection(name: str, version: str = "v1") -> SimpleNamespace:
    return SimpleNamespace(name=name, metadata={"source_document_id": name}, id=version)


def _chunks(count: int) -> list[dict]:
    return [
        {
            "chunk_id": f"doc_chunk_{index}",
            "chunk_index": index,
            "text": f"第 {index} 段。" + "反向传播通过链式法则逐层计算梯度。" * 6,
            "page_number": index + 1,
        }
        for index in range(count)
    ]


def _question(text: str, question_type: str = "choice", answer: str = "B") -> Question:
    if question_type == "true_false":
        return Question(
            question=text,
            options=["正确", "错误"],
            answer="错误",
            explanation="原文说的是相反的情况。",
            source="原文片段",
            type="true_false",
        )
    return Question(
        question=text,
        options=["A. 甲", "B. 乙", "C. 丙", "D. 丁"],
        answer=answer,
        explanation="因为原文这样写。",
        source="原文片段",
        type="choice",
    )


class _Generator:
    """替身出题函数：每次调用返回 count 道互不相同的题，并记录调用。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.fail_next = False
        self.unusable_calls = 0

    async def __call__(self, chunks, count, difficulty, type):
        self.calls.append({"chunks": chunks, "count": count, "type": type})
        if self.fail_next:
            self.fail_next = False
            raise RetryExhausted("provider unavailable")
        if self.unusable_calls > 0:
            self.unusable_calls -= 1
            # 答案不属于任何选项：整批都不合格。
            return QuizResponse(
                questions=[_question(f"坏题 {len(self.calls)}-{i}", answer="Z") for i in range(count)]
            )
        return QuizResponse(
            questions=[
                _question(f"题 {len(self.calls)}-{index}", type) for index in range(count)
            ]
        )


class PracticeTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.user = f"practice-{uuid.uuid4().hex}"
        self.today = DAY0
        self.generator = _Generator()
        self.documents = {"notes.md": "v1"}
        self.chunks = {"notes.md": _chunks(20)}
        self.scheduled: list[tuple] = []

        async def get_all_document(*, owner_id):
            return [_collection(name, version) for name, version in self.documents.items()]

        async def get_document_chunks(document_id, *, owner_id):
            return self.chunks[document_id]

        def schedule_build(user_id, document_id, version):
            self.scheduled.append((user_id, document_id, version))
            return True

        for target, replacement in (
            ("get_all_document", get_all_document),
            ("get_document_chunks", get_document_chunks),
            ("generate_question_from_chunks", self.generator),
            ("schedule_build", schedule_build),
            ("resolve_today", lambda local_date=None, **_: self.today),
        ):
            patcher = patch.object(practice, target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def _state(self) -> dict:
        return await read_bank_state(self.user, practice.STATE_BANK) or {}

    async def _answer(self, card: dict, *, correct: bool, retry: bool = False, review_id=None):
        selected = card["answer_index"] if correct else (card["answer_index"] + 1) % len(card["options"])
        return await record_review(
            self.user,
            review_id=review_id or uuid.uuid4().hex,
            card_id=card["card_id"],
            selected_index=selected,
            retry=retry,
        )


class TestCardFromQuestion(unittest.TestCase):
    def _card(self, question: Question, question_type: str = "choice"):
        return card_from_question(question, question_type, "notes.md", order=0, page_number=3)

    def test_letter_answer_maps_to_its_option(self):
        card = self._card(_question("哪一个？", answer="C"))
        self.assertEqual(card["answer_index"], 2)
        self.assertEqual(card["type"], "choice")
        self.assertEqual(card["page_number"], 3)
        self.assertRegex(card["card_id"], r"^pc_[0-9a-f]{24}$")

    def test_model_supplied_option_letters_are_removed_without_reordering(self):
        card = self._card(_question("哪一个？", answer="C"))
        self.assertEqual(card["options"], ["甲", "乙", "丙", "丁"])
        self.assertEqual(card["answer_index"], 2)

        mixed = Question(
            question="哪一个？", options=["A、甲", "（B）乙", "C: 丙", "D．丁"], answer="D",
            explanation="", source="",
        )
        self.assertEqual(self._card(mixed)["options"], ["甲", "乙", "丙", "丁"])
        self.assertEqual(self._card(mixed)["answer_index"], 3)

    def test_options_keep_their_text_when_letters_are_not_positional_labels(self):
        for options in (
            ["B. 甲", "A. 乙", "C. 丙", "D. 丁"],      # 字母和位置对不上
            ["A. 甲", "乙", "C. 丙", "D. 丁"],          # 不是每一项都带字母
            ["A. 相同", "B. 相同", "C. 丙", "D. 丁"],  # 去掉后会重复
            ["A/B 测试", "灰度发布", "回滚", "压测"],   # 开头的字母是正文
        ):
            with self.subTest(options=options):
                question = Question(
                    question="哪一个？", options=options, answer=options[2],
                    explanation="", source="",
                )
                card = self._card(question)
                self.assertEqual(card["options"], options)
                self.assertEqual(card["answer_index"], 2)

    def test_answer_given_as_option_text(self):
        question = Question(
            question="RRF 做什么？",
            options=["融合多路排序", "存储向量", "切分文档", "生成答案"],
            answer="融合多路排序",
            explanation="",
            source="",
        )
        self.assertEqual(self._card(question)["answer_index"], 0)

    def test_answer_outside_the_options_is_rejected(self):
        self.assertIsNone(self._card(_question("哪一个？", answer="Z")))

    def test_duplicate_options_are_rejected(self):
        question = Question(
            question="哪一个？", options=["甲", "甲", "乙", "丙"], answer="乙",
            explanation="", source="",
        )
        self.assertIsNone(self._card(question))

    def test_true_false_uses_fixed_options(self):
        question = Question(
            question="学习率越大越好。", options=["对", "错"], answer="错",
            explanation="", source="", type="true_false",
        )
        card = self._card(question, "true_false")
        self.assertEqual(card["options"], ["正确", "错误"])
        self.assertEqual(card["answer_index"], 1)

    def test_true_false_with_unreadable_answer_is_rejected(self):
        question = Question(
            question="学习率越大越好。", options=["对", "错"], answer="视情况而定",
            explanation="", source="", type="true_false",
        )
        self.assertIsNone(self._card(question, "true_false"))

    def test_oversized_question_is_rejected(self):
        self.assertIsNone(self._card(_question("长" * 2000)))


class TestBuildDeck(PracticeTestCase):
    async def test_batch_follows_document_order_and_stops_after_its_windows(self):
        created = await build_deck_batch(self.user, "notes.md", "v1")

        self.assertEqual(created, 9)
        self.assertEqual([call["type"] for call in self.generator.calls],
                         ["choice", "choice", "true_false"])
        self.assertTrue(self.generator.calls[0]["chunks"][0].startswith("第 0 段"))
        self.assertTrue(self.generator.calls[1]["chunks"][0].startswith("第 2 段"))
        self.assertEqual([len(call["chunks"]) for call in self.generator.calls], [2, 2, 2])
        state = await self._state()
        deck = state["decks"]["notes.md"]
        self.assertEqual((deck["status"], deck["next_chunk"], deck["total_chunks"]),
                         ("ready", 6, 20))
        self.assertEqual(deck["collection"], "v1")
        self.assertEqual(len(state["cards"]), 9)

    async def test_later_batches_resume_and_finish_the_document(self):
        for _ in range(4):
            await build_deck_batch(self.user, "notes.md", "v1")

        state = await self._state()
        deck = state["decks"]["notes.md"]
        self.assertEqual((deck["status"], deck["next_chunk"]), ("complete", 20))
        # 20 个片段 = 10 个窗口，分 4 批（3 + 3 + 3 + 1）。
        self.assertEqual(len(self.generator.calls), 10)
        self.assertEqual(len(state["cards"]), 30)

        calls_before = len(self.generator.calls)
        self.assertEqual(await build_deck_batch(self.user, "notes.md", "v1"), 0)
        self.assertEqual(len(self.generator.calls), calls_before)

    async def test_repeated_questions_are_not_added_twice(self):
        async def same_questions(chunks, count, difficulty, type):
            return QuizResponse(questions=[_question("同一道题"), _question("同 一 道 题")])

        with patch.object(practice, "generate_question_from_chunks", same_questions):
            created = await build_deck_batch(self.user, "notes.md", "v1")

        self.assertEqual(created, 1)
        self.assertEqual(len((await self._state())["cards"]), 1)

    async def test_failure_is_recorded_and_retry_resumes_at_the_same_window(self):
        await build_deck_batch(self.user, "notes.md", "v1", windows=1)
        self.generator.fail_next = True

        await practice._run_build(self.user, "notes.md", "v1")

        state = await self._state()
        self.assertEqual(state["decks"]["notes.md"]["status"], "failed")
        self.assertEqual(state["decks"]["notes.md"]["next_chunk"], 2)
        self.assertEqual(len(state["cards"]), 3)
        summary = await today_summary(self.user)
        self.assertEqual(summary["decks"][0]["build"]["status"], "failed")
        self.assertEqual(summary["decks"][0]["build"]["error"], practice.BUILD_FAILED_MESSAGE)

        await build_deck_batch(self.user, "notes.md", "v1", windows=1)
        state = await self._state()
        self.assertEqual(state["decks"]["notes.md"]["status"], "ready")
        self.assertEqual(state["decks"]["notes.md"]["next_chunk"], 4)
        self.assertTrue(self.generator.calls[-1]["chunks"][0].startswith("第 2 段"))

    async def test_a_window_failing_mid_batch_keeps_the_windows_before_it(self):
        calls = 0

        async def second_window_fails(chunks, count, difficulty, type):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RetryExhausted("provider unavailable")
            return QuizResponse(questions=[_question(f"题 {calls}-{i}") for i in range(count)])

        with patch.object(practice, "generate_question_from_chunks", second_window_fails):
            await practice._run_build(self.user, "notes.md", "v1")

        state = await self._state()
        self.assertEqual(state["decks"]["notes.md"]["status"], "failed")
        # 第一个窗口已落盘；第三个窗口虽然出了题，但要等第二个重试成功后再按顺序写入。
        self.assertEqual(state["decks"]["notes.md"]["next_chunk"], 2)
        self.assertEqual(len(state["cards"]), 3)

    async def test_content_the_model_cannot_use_is_skipped_not_retried_forever(self):
        calls = 0

        async def second_window_is_unusable(chunks, count, difficulty, type):
            nonlocal calls
            calls += 1
            if calls == 2:
                # 例如服务商的内容审核 400、模型拒答导致解析不出结构。
                raise ValueError("refused")
            return QuizResponse(questions=[_question(f"题 {calls}-{i}", type) for i in range(count)])

        with patch.object(practice, "generate_question_from_chunks", second_window_is_unusable):
            created = await build_deck_batch(self.user, "notes.md", "v1")

        deck = (await self._state())["decks"]["notes.md"]
        self.assertEqual(created, 6)
        self.assertEqual((deck["status"], deck["next_chunk"]), ("ready", 6))
        self.assertEqual(deck["skipped_windows"], 1)

    async def test_a_window_that_keeps_failing_is_skipped_after_three_attempts(self):
        attempts_on_stuck_window = 0

        async def first_window_always_times_out(chunks, count, difficulty, type):
            nonlocal attempts_on_stuck_window
            if chunks[0].startswith("第 0 段"):
                attempts_on_stuck_window += 1
                raise RetryExhausted("timeout")
            marker = chunks[0][:5]
            return QuizResponse(questions=[_question(f"{marker} {i}", type) for i in range(count)])

        with patch.object(practice, "generate_question_from_chunks", first_window_always_times_out):
            for expected_count in (1, 2, 3):
                await practice._run_build(self.user, "notes.md", "v1")
                deck = (await self._state())["decks"]["notes.md"]
                # 第一个窗口就失败，进度还没有被写过。
                self.assertEqual((deck["status"], deck.get("next_chunk", 0)), ("failed", 0))
                self.assertEqual((deck["fail_at"], deck["fail_count"]), (0, expected_count))

            # 第四次不再碰那个窗口，直接从后面继续。
            await practice._run_build(self.user, "notes.md", "v1")

        deck = (await self._state())["decks"]["notes.md"]
        self.assertEqual(attempts_on_stuck_window, 3)
        self.assertEqual(deck["status"], "ready")
        self.assertEqual(deck["next_chunk"], 8)
        self.assertEqual(deck["skipped_windows"], 1)
        self.assertNotIn("fail_at", deck)
        self.assertEqual(len((await self._state())["cards"]), 9)

    async def test_a_cancelled_window_stops_the_batch_instead_of_being_stored(self):
        async def cancelled(chunks, count, difficulty, type):
            raise asyncio.CancelledError()

        with patch.object(practice, "generate_question_from_chunks", cancelled):
            with self.assertRaises(asyncio.CancelledError):
                await build_deck_batch(self.user, "notes.md", "v1")

        self.assertEqual((await self._state()).get("cards", {}), {})

    async def test_no_cards_yet_is_reported_differently_from_an_exhausted_document(self):
        self.chunks["notes.md"] = _chunks(60)
        self.generator.unusable_calls = 100

        await build_deck_batch(self.user, "notes.md", "v1")

        deck = (await self._state())["decks"]["notes.md"]
        self.assertEqual((deck["status"], deck["error"]), ("failed", NO_CARDS_YET_MESSAGE))
        self.assertEqual(deck["next_chunk"], 24)  # 12 个窗口后停下，材料还没走完
        self.assertNotEqual(NO_CARDS_YET_MESSAGE, NO_CARDS_MESSAGE)

    async def test_unusable_opening_windows_do_not_end_the_batch_empty(self):
        self.generator.unusable_calls = 4

        created = await build_deck_batch(self.user, "notes.md", "v1")

        # 第一批 3 个窗口都没有合格题目，于是再来一批；其中第 1 个仍不合格，后 2 个出了题。
        self.assertEqual(len(self.generator.calls), 6)
        self.assertEqual(created, 6)
        self.assertEqual((await self._state())["decks"]["notes.md"]["status"], "ready")

    async def test_document_without_usable_questions_reports_a_retryable_failure(self):
        self.chunks["notes.md"] = _chunks(4)
        self.generator.unusable_calls = 10

        await build_deck_batch(self.user, "notes.md", "v1")

        deck = (await self._state())["decks"]["notes.md"]
        self.assertEqual((deck["status"], deck["error"]), ("failed", NO_CARDS_MESSAGE))

        # 重试：整份材料已经走完且一张卡都没有，要从头再来。
        await request_build(self.user, "notes.md")
        self.assertEqual((await self._state())["decks"]["notes.md"]["next_chunk"], 0)
        self.assertEqual(self.scheduled, [(self.user, "notes.md", "v1")])

    async def test_short_windows_are_skipped_without_calling_the_model(self):
        self.chunks["notes.md"] = [
            {"chunk_id": "doc_chunk_0", "chunk_index": 0, "text": "目录", "page_number": 1},
        ] + _chunks(4)[1:]

        await build_deck_batch(self.user, "notes.md", "v1", windows=1)

        # 第一个窗口够长（含后两个片段），正常出题。
        self.assertEqual(len(self.generator.calls), 1)
        self.chunks["tiny.md"] = [
            {"chunk_id": "t_chunk_0", "chunk_index": 0, "text": "封面", "page_number": 1},
        ]
        self.documents["tiny.md"] = "v1"
        await build_deck_batch(self.user, "tiny.md", "v1")
        self.assertEqual(len(self.generator.calls), 1)

    async def test_request_build_rejects_an_unknown_document(self):
        with self.assertRaises(PracticeDocumentNotFoundError):
            await request_build(self.user, "missing.md")
        self.assertEqual(self.scheduled, [])

    async def test_request_build_does_nothing_for_a_finished_deck(self):
        for _ in range(4):
            await build_deck_batch(self.user, "notes.md", "v1")

        deck = await request_build(self.user, "notes.md")

        self.assertEqual(deck["build"]["status"], "complete")
        self.assertEqual(self.scheduled, [])


class TestStartSession(PracticeTestCase):
    async def test_new_cards_come_in_document_order_without_a_model_call(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        calls = len(self.generator.calls)

        session = await start_session(self.user, count=5)

        self.assertEqual(len(self.generator.calls), calls)
        self.assertEqual([card["kind"] for card in session["cards"]], ["new"] * 5)
        self.assertEqual([card["question"] for card in session["cards"]],
                         ["题 1-0", "题 1-1", "题 1-2", "题 2-0", "题 2-1"])
        self.assertEqual((session["remaining_due"], session["remaining_new"]), (0, 4))
        self.assertRegex(session["session_id"], r"^ps_[0-9a-f]{16}$")
        self.assertEqual(session["cards"][0]["page_number"], 1)

    async def test_taking_cards_does_not_change_the_schedule(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        before = (await self._state())["cards"]

        first = await start_session(self.user, count=3)
        second = await start_session(self.user, count=3)

        self.assertEqual([c["card_id"] for c in first["cards"]],
                         [c["card_id"] for c in second["cards"]])
        after = await self._state()
        self.assertEqual(after["cards"], before)
        self.assertEqual((after["days"], after["applied"]), ({}, []))
        # 取题唯一写下的东西：新题来自哪份材料。
        self.assertEqual(after["last_document_id"], "notes.md")

    async def test_due_reviews_come_first_most_overdue_first(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        session = await start_session(self.user, count=3)
        late, wrong, _ = session["cards"]
        await self._answer(late, correct=True)
        self.today = DAY0 + timedelta(days=1)
        await self._answer(wrong, correct=False)
        self.today = DAY0 + timedelta(days=3)

        session = await start_session(self.user, count=4)

        self.assertEqual([card["kind"] for card in session["cards"]],
                         ["review", "review", "new", "new"])
        self.assertEqual(session["cards"][0]["card_id"], late["card_id"])
        self.assertEqual(session["cards"][1]["card_id"], wrong["card_id"])
        self.assertEqual(session["cards"][0]["streak"], 1)
        self.assertEqual(session["cards"][1]["streak"], 0)

    async def test_a_backlog_still_leaves_one_slot_for_new_material(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        for card in (await start_session(self.user, count=6))["cards"]:
            await self._answer(card, correct=True)
        self.today = DAY0 + timedelta(days=1)

        five = await start_session(self.user, count=5)
        three = await start_session(self.user, count=3)

        self.assertEqual([card["kind"] for card in five["cards"]],
                         ["review"] * 4 + ["new"])
        self.assertEqual(five["remaining_due"], 2)
        self.assertEqual([card["kind"] for card in three["cards"]], ["review"] * 3)

    async def test_document_scope_and_unknown_document(self):
        self.documents["other.md"] = "v1"
        self.chunks["other.md"] = _chunks(3)
        await build_deck_batch(self.user, "notes.md", "v1", windows=1)
        await build_deck_batch(self.user, "other.md", "v1", windows=1)

        session = await start_session(self.user, count=10, document_id="other.md")

        self.assertEqual({card["document_id"] for card in session["cards"]}, {"other.md"})
        self.assertEqual(len(session["cards"]), 3)
        self.assertEqual(session["deck"]["document_id"], "other.md")
        with self.assertRaises(PracticeDocumentNotFoundError):
            await start_session(self.user, count=5, document_id="missing.md")

    async def test_cards_of_a_deleted_document_no_longer_appear(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        del self.documents["notes.md"]

        session = await start_session(self.user, count=5)
        summary = await today_summary(self.user)

        self.assertEqual(session["cards"], [])
        self.assertIsNone(session["deck"])
        self.assertEqual((summary["new_count"], summary["decks"]), (0, []))

    async def test_running_low_tops_up_only_a_deck_that_was_started(self):
        # 没生成过题卡的材料：取题不会悄悄启动生成。
        empty = await start_session(self.user, count=5)
        self.assertEqual(empty["cards"], [])
        self.assertEqual(empty["deck"]["build"]["status"], "not_started")
        self.assertEqual(self.scheduled, [])

        await build_deck_batch(self.user, "notes.md", "v1")
        await start_session(self.user, count=1)
        self.assertEqual(self.scheduled, [])  # 还剩 8 道新题，不低于阈值

        await start_session(self.user, count=5)
        self.assertEqual(self.scheduled, [(self.user, "notes.md", "v1")])

    async def test_finished_and_failed_decks_are_not_topped_up(self):
        self.chunks["notes.md"] = _chunks(3)
        await build_deck_batch(self.user, "notes.md", "v1")
        await start_session(self.user, count=5)
        self.assertEqual(self.scheduled, [])

        await practice._mark_build_failed(self.user, "notes.md", "x")
        await start_session(self.user, count=5)
        self.assertEqual(self.scheduled, [])


class TestRecordReview(PracticeTestCase):
    async def asyncSetUp(self) -> None:
        await build_deck_batch(self.user, "notes.md", "v1")
        self.cards = (await start_session(self.user, count=5))["cards"]

    async def test_correct_answers_stretch_the_interval_day_by_day(self):
        card = self.cards[0]

        first = await self._answer(card, correct=True)
        self.assertEqual((first["correct"], first["applied"], first["interval_days"]),
                         (True, True, 1))
        self.assertEqual(first["next_due"], (DAY0 + timedelta(days=1)).isoformat())
        self.assertEqual(first["today"]["answered"], 1)
        self.assertEqual(first["today"]["correct"], 1)

        self.today = DAY0 + timedelta(days=1)
        second = await self._answer(card, correct=True)
        self.assertEqual(second["interval_days"], 6)

        self.today = DAY0 + timedelta(days=7)
        third = await self._answer(card, correct=True)
        self.assertGreater(third["interval_days"], 6)

    async def test_wrong_answer_comes_back_tomorrow_and_enters_the_wrong_question_log(self):
        card = self.cards[0]
        await self._answer(card, correct=True)
        self.today = DAY0 + timedelta(days=1)

        result = await self._answer(card, correct=False)

        self.assertEqual((result["correct"], result["interval_days"]), (False, 1))
        self.assertEqual(result["answer_index"], card["answer_index"])
        errors = await list_errors(self.user, document_id="notes.md")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["question"], card["question"])
        self.assertEqual(errors[0]["correct_answer"], card["options"][card["answer_index"]])
        self.assertEqual(errors[0]["options"], ["甲", "乙", "丙", "丁"])
        self.assertEqual(errors[0]["question_type"], "choice")

        # 第二天答对：错题标为已解决，不再留在错题本里。
        self.today = DAY0 + timedelta(days=2)
        await self._answer(card, correct=True)
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

    async def test_replaying_a_review_id_never_counts_twice(self):
        card = self.cards[0]
        first = await self._answer(card, correct=True, review_id="review-0001")
        state = await self._state()

        replay = await self._answer(card, correct=True, review_id="review-0001")

        self.assertTrue(first["applied"])
        self.assertFalse(replay["applied"])
        self.assertEqual(replay["next_due"], first["next_due"])
        self.assertEqual(replay["today"]["answered"], 1)
        self.assertEqual(await self._state(), state)

    async def test_retry_within_a_session_leaves_schedule_and_stats_alone(self):
        card = self.cards[0]
        wrong = await self._answer(card, correct=False)
        state = await self._state()

        retry = await self._answer(card, correct=True, retry=True)

        self.assertTrue(retry["correct"])
        self.assertFalse(retry["applied"])
        self.assertEqual(retry["next_due"], wrong["next_due"])
        self.assertEqual(retry["today"]["answered"], 1)
        after = await self._state()
        self.assertEqual(after["cards"], state["cards"])
        self.assertEqual(after["days"], state["days"])
        self.assertEqual(len(await list_errors(self.user, document_id="notes.md")), 1)

    async def test_a_card_advances_at_most_once_per_day(self):
        card = self.cards[0]
        first = await self._answer(card, correct=True)

        again = await self._answer(card, correct=True)
        self.assertFalse(again["applied"])
        self.assertEqual(again["interval_days"], first["interval_days"])
        self.assertEqual(again["today"]["answered"], 1)

        # 当天先对后错：按答错处理，但今日已答数不重复计。
        wrong = await self._answer(card, correct=False)
        self.assertTrue(wrong["applied"])
        self.assertEqual(wrong["today"]["answered"], 1)
        self.assertEqual((await self._state())["cards"][card["card_id"]]["n"], 0)

    async def test_late_delivery_counts_on_the_day_it_was_answered(self):
        card = self.cards[0]
        answered_on = date.today() - timedelta(days=3)

        with patch.object(practice, "resolve_today", resolve_today):
            result = await record_review(
                self.user, review_id="review-late-01", card_id=card["card_id"],
                selected_index=card["answer_index"], local_date=answered_on.isoformat(),
            )

        self.assertTrue(result["applied"])
        self.assertEqual(result["next_due"], (answered_on + timedelta(days=1)).isoformat())
        state = await self._state()
        self.assertEqual(state["days"], {answered_on.isoformat(): {"answered": 1, "correct": 1}})
        self.assertEqual(state["cards"][card["card_id"]]["last"], answered_on.isoformat())

    async def test_late_delivery_does_not_rewind_a_card_reviewed_since(self):
        card = self.cards[0]
        self.today = DAY0 + timedelta(days=3)
        await self._answer(card, correct=True)
        state = await self._state()

        # 第 1 天离线答错的那次，第 3 天之后才送达。
        self.today = DAY0 + timedelta(days=1)
        late = await self._answer(card, correct=False)

        self.assertFalse(late["applied"])
        self.assertEqual((await self._state())["cards"], state["cards"])
        self.assertEqual((await self._state())["days"], state["days"])
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

    async def test_unknown_or_retired_card_is_reported(self):
        with self.assertRaises(PracticeCardNotFoundError):
            await record_review(
                self.user, review_id="review-0002",
                card_id="pc_" + "0" * 24, selected_index=0,
            )

    async def test_a_choice_that_is_not_on_the_card_is_rejected_without_a_trace(self):
        before = await self._state()

        with self.assertRaises(PracticeInvalidChoiceError):
            await record_review(
                self.user, review_id="review-0003",
                card_id=self.cards[0]["card_id"], selected_index=9,
            )

        self.assertEqual(await self._state(), before)
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

    async def test_wrong_again_after_the_wrong_question_bank_resolved_it_is_logged_again(self):
        card = self.cards[0]
        await self._answer(card, correct=False)
        first = (await list_errors(self.user, document_id="notes.md"))[0]["error_id"]
        # 学习者在错题本里重练答对：那条记录被标为已解决，题卡这边并不知道。
        self.assertTrue(await resolve_error(self.user, first, "wrong-question-repractice"))
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

        self.today = DAY0 + timedelta(days=1)
        await self._answer(card, correct=False)

        errors = await list_errors(self.user, document_id="notes.md")
        self.assertEqual(len(errors), 1)
        self.assertNotEqual(errors[0]["error_id"], first)
        self.assertEqual((await self._state())["cards"][card["card_id"]]["open_error"],
                         errors[0]["error_id"])

        # 之后答对，新的那条被解决。
        self.today = DAY0 + timedelta(days=2)
        await self._answer(card, correct=True)
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])
        self.assertIsNone((await self._state())["cards"][card["card_id"]]["open_error"])

    async def test_a_still_open_mistake_is_not_logged_twice(self):
        card = self.cards[0]
        await self._answer(card, correct=False)
        self.today = DAY0 + timedelta(days=1)
        await self._answer(card, correct=False)

        self.assertEqual(len(await list_errors(self.user, document_id="notes.md")), 1)
        self.assertEqual((await self._state())["cards"][card["card_id"]]["lapses"], 2)

    async def test_failed_wrong_question_write_asks_for_a_resend_that_repairs_it(self):
        card = self.cards[0]
        selected = (card["answer_index"] + 1) % len(card["options"])

        async def answer():
            return await record_review(
                self.user, review_id="review-heal-01",
                card_id=card["card_id"], selected_index=selected,
            )

        with patch.object(practice, "append_error", AsyncMock(side_effect=TimeoutError("store"))):
            with self.assertRaises(PracticeStorageError):
                await answer()
        # 排期已经落盘，错题本还没有这条。
        state = await self._state()
        self.assertEqual(state["days"][DAY0.isoformat()], {"answered": 1, "correct": 0})
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

        resent = await answer()

        self.assertFalse(resent["applied"])
        self.assertEqual(resent["today"]["answered"], 1)
        errors = await list_errors(self.user, document_id="notes.md")
        self.assertEqual([error["question"] for error in errors], [card["question"]])
        self.assertEqual((await self._state())["cards"][card["card_id"]]["lapses"], 1)

    async def test_resending_a_review_that_never_counted_does_not_invent_a_mistake(self):
        card = self.cards[0]
        self.today = DAY0 + timedelta(days=3)
        await self._answer(card, correct=True)
        # 更早的一次离线答错迟到了：不计，重发也不应该写进错题本。
        self.today = DAY0 + timedelta(days=1)
        for _ in range(2):
            late = await self._answer(card, correct=False, review_id="review-late-wrong")
            self.assertFalse(late["applied"])

        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

    async def test_unsaved_snapshot_is_an_error_and_the_resend_does_not_double_count(self):
        card = self.cards[0]

        async def answer():
            return await record_review(
                self.user, review_id="review-disk-01",
                card_id=card["card_id"], selected_index=card["answer_index"],
            )

        with patch.object(practice, "persist_memory_snapshot", AsyncMock(return_value=False)):
            with self.assertRaises(PracticeStorageError):
                await answer()

        resent = await answer()
        self.assertFalse(resent["applied"])
        self.assertEqual(resent["today"], {"answered": 1, "correct": 1,
                                           "daily_goal": 10, "streak_days": 1})

    async def test_early_correct_answers_do_not_stretch_the_interval(self):
        card = self.cards[0]
        await self._answer(card, correct=True)      # 第 0 天，明天到期
        self.today = DAY0 + timedelta(days=1)
        due = await self._answer(card, correct=True)  # 到期复习，6 天后再来
        self.assertEqual(due["interval_days"], 6)

        # 第 3 天（还没到期）又做到这张卡并答对：不应该提前把间隔再拉长。
        self.today = DAY0 + timedelta(days=3)
        early = await self._answer(card, correct=True)

        self.assertFalse(early["applied"])
        self.assertEqual((early["interval_days"], early["next_due"]),
                         (6, (DAY0 + timedelta(days=7)).isoformat()))
        self.assertEqual(early["today"]["answered"], 0)

    async def test_failed_error_resolution_repairs_on_resend_without_double_updating_stats_or_schedule(
        self,
    ):
        card = self.cards[0]
        await self._answer(card, correct=False, review_id="r-resolve-day0")
        errors_day0 = await list_errors(self.user, document_id="notes.md")
        self.assertEqual(len(errors_day0), 1)
        original_error_id = errors_day0[0]["error_id"]

        self.today = DAY0 + timedelta(days=1)
        with patch.object(practice, "resolve_error", AsyncMock(side_effect=TimeoutError("store"))):
            with self.assertRaises(PracticeStorageError):
                await record_review(
                    self.user,
                    review_id="r-resolve-day1",
                    session_id="ps_day1_origin",
                    card_id=card["card_id"],
                    selected_index=card["answer_index"],
                )

        # Schedule and daily stats were applied once; error is still unresolved and pending repair.
        state_mid = await self._state()
        self.assertEqual(state_mid["days"][self.today.isoformat()], {"answered": 1, "correct": 1})
        self.assertEqual(state_mid["cards"][card["card_id"]]["n"], 1)
        self.assertEqual(state_mid["cards"][card["card_id"]]["interval"], 1)
        self.assertEqual(
            state_mid["cards"][card["card_id"]]["due"],
            (DAY0 + timedelta(days=2)).isoformat(),
        )
        self.assertEqual(len(await list_errors(self.user, document_id="notes.md")), 1)
        self.assertIn("r-resolve-day1", state_mid.get("pending_resolves", {}))

        # Resending the same review_id repairs error resolution with original correlation marker
        # without advancing SM-2 or daily stats a second time.
        resolve_spy = AsyncMock(wraps=practice.resolve_error)
        with patch.object(practice, "resolve_error", resolve_spy):
            resent = await record_review(
                self.user,
                review_id="r-resolve-day1",
                card_id=card["card_id"],
                selected_index=card["answer_index"],
            )

        self.assertFalse(resent["applied"])
        self.assertEqual(resent["interval_days"], 1)
        self.assertEqual(resent["next_due"], (DAY0 + timedelta(days=2)).isoformat())
        self.assertEqual(resent["today"]["answered"], 1)
        self.assertEqual(resent["today"]["correct"], 1)
        resolve_spy.assert_awaited_once_with(self.user, original_error_id, "ps_day1_origin")
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])
        state_after = await self._state()
        self.assertIsNone(state_after["cards"][card["card_id"]]["open_error"])
        self.assertEqual(state_after["cards"][card["card_id"]]["n"], 1)
        self.assertNotIn("r-resolve-day1", state_after.get("pending_resolves", {}))

        # A third replay is a clean no-op and never re-invokes resolve_error.
        second_spy = AsyncMock(wraps=practice.resolve_error)
        with patch.object(practice, "resolve_error", second_spy):
            third = await record_review(
                self.user,
                review_id="r-resolve-day1",
                card_id=card["card_id"],
                selected_index=card["answer_index"],
            )
        self.assertFalse(third["applied"])
        second_spy.assert_not_awaited()
        self.assertEqual(await self._state(), state_after)

    async def test_false_resolution_keeps_pending_and_original_error_for_retry(self):
        card = self.cards[0]
        await self._answer(card, correct=False)
        self.today += timedelta(days=1)
        key = "retry-unconfirmed-resolution"
        with patch.object(practice, "resolve_error", AsyncMock(return_value=False)):
            with self.assertRaises(PracticeStorageError):
                await self._answer(card, correct=True, review_id=key)
        state = await self._state()
        self.assertEqual(state["pending_resolves"][key]["error_id"],
                         state["cards"][card["card_id"]]["open_error"])
        replay = await self._answer(card, correct=True, review_id=key)
        self.assertFalse(replay["applied"])
        self.assertEqual(replay["today"]["answered"], 1)
        self.assertEqual(await list_errors(self.user), [])

    async def test_failed_error_resolution_compensation_survives_restart_replay(self):
        import os
        import tempfile
        from langgraph.store.memory import InMemoryStore
        import services.memory as memory
        import services.memory_persist as memory_persist

        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = Path(tmpdir) / "practice_restart.json"
            with (
                patch.object(memory, "store", InMemoryStore()),
                patch.object(memory_persist, "snapshot_path", return_value=str(snap_path)),
                patch.dict(os.environ, {"DATABASE_URL": "", "MEMORY_SNAPSHOT_PATH": str(snap_path)}),
            ):
                await build_deck_batch(self.user, "notes.md", "v1")
                card = (await start_session(self.user, count=1))["cards"][0]

                await self._answer(card, correct=False, review_id="r-restart-0")
                self.assertEqual(len(await list_errors(self.user, document_id="notes.md")), 1)

                self.today = DAY0 + timedelta(days=1)
                with patch.object(
                    practice,
                    "resolve_error",
                    AsyncMock(side_effect=RuntimeError("transient error store outage")),
                ):
                    with self.assertRaises(PracticeStorageError):
                        await record_review(
                            self.user,
                            review_id="r-restart-1",
                            session_id="ps_restart_origin",
                            card_id=card["card_id"],
                            selected_index=card["answer_index"],
                        )

                # Simulate clean process restart from local snapshot on disk.
                memory.store = InMemoryStore()
                self.assertGreater(memory_persist.load_snapshot(str(snap_path)), 0)
                self.assertEqual(len(await list_errors(self.user, document_id="notes.md")), 1)
                reloaded_state = await self._state()
                self.assertIn("r-restart-1", reloaded_state.get("pending_resolves", {}))

                # Resending the original review_id after restart completes the pending resolution.
                resent = await record_review(
                    self.user,
                    review_id="r-restart-1",
                    session_id="ps_restart_origin",
                    card_id=card["card_id"],
                    selected_index=card["answer_index"],
                )
                self.assertFalse(resent["applied"])
                self.assertEqual(resent["today"]["answered"], 1)
                self.assertEqual(resent["today"]["correct"], 1)
                self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])

                # Reload a second time to verify the repaired state is durable on disk.
                memory.store = InMemoryStore()
                self.assertGreater(memory_persist.load_snapshot(str(snap_path)), 0)
                self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])
                final_state = await self._state()
                self.assertIsNone(final_state["cards"][card["card_id"]]["open_error"])
                self.assertEqual(final_state["cards"][card["card_id"]]["n"], 1)
                self.assertEqual(final_state.get("pending_resolves", {}), {})

    async def test_old_resolve_retry_never_closes_later_mistake_on_same_card(self):
        card = self.cards[0]
        # Day 0: wrong -> first error created.
        await self._answer(card, correct=False, review_id="r-seq-0")
        errors_0 = await list_errors(self.user, document_id="notes.md")
        self.assertEqual(len(errors_0), 1)
        first_error_id = errors_0[0]["error_id"]

        # Day 1: correct, but resolve_error transiently fails.
        self.today = DAY0 + timedelta(days=1)
        with patch.object(practice, "resolve_error", AsyncMock(side_effect=TimeoutError("store"))):
            with self.assertRaises(PracticeStorageError):
                await record_review(
                    self.user,
                    review_id="r-seq-1",
                    session_id="ps_seq_day1",
                    card_id=card["card_id"],
                    selected_index=card["answer_index"],
                )

        # Day 2: learner gets the same card wrong again BEFORE r-seq-1 retries.
        self.today = DAY0 + timedelta(days=2)
        await self._answer(card, correct=False, review_id="r-seq-2")
        errors_after_new_wrong = await list_errors(self.user, document_id="notes.md")
        error_ids = {err["error_id"] for err in errors_after_new_wrong}
        self.assertEqual(len(error_ids), 2)
        self.assertIn(first_error_id, error_ids)
        second_error_id = next(eid for eid in error_ids if eid != first_error_id)
        self.assertEqual((await self._state())["cards"][card["card_id"]]["open_error"], second_error_id)

        # Now the delayed retry of Day 1's r-seq-1 arrives (even carrying Day 1's date):
        # it MUST resolve ONLY first_error_id and MUST NOT close second_error_id or clear open_error.
        self.today = DAY0 + timedelta(days=1)
        replayed = await record_review(
            self.user,
            review_id="r-seq-1",
            session_id="ps_seq_day1",
            card_id=card["card_id"],
            selected_index=card["answer_index"],
        )
        self.assertFalse(replayed["applied"])

        remaining_errors = await list_errors(self.user, document_id="notes.md")
        self.assertEqual([err["error_id"] for err in remaining_errors], [second_error_id])
        state_mid = await self._state()
        self.assertEqual(state_mid["cards"][card["card_id"]]["open_error"], second_error_id)
        self.assertEqual(state_mid["cards"][card["card_id"]]["n"], 0)
        self.assertEqual(state_mid["cards"][card["card_id"]]["due"], (DAY0 + timedelta(days=3)).isoformat())
        self.assertEqual(state_mid.get("pending_resolves", {}), {})

        # Day 3: answering correct now resolves the newer second_error_id cleanly.
        self.today = DAY0 + timedelta(days=3)
        await self._answer(card, correct=True, review_id="r-seq-3")
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])
        self.assertIsNone((await self._state())["cards"][card["card_id"]]["open_error"])

    async def test_pending_resolve_and_wrong_replay_never_cross_cards(self):
        card_a, card_b, card_c = self.cards[0], self.cards[1], self.cards[2]
        await self._answer(card_a, correct=False, review_id="r-cross-a0")
        await self._answer(card_b, correct=False, review_id="r-cross-b0")
        errors_before = await list_errors(self.user, document_id="notes.md")
        self.assertEqual(len(errors_before), 2)
        state_before = await self._state()
        err_a = state_before["cards"][card_a["card_id"]]["open_error"]
        err_b = state_before["cards"][card_b["card_id"]]["open_error"]
        self.assertTrue(err_a and err_b and err_a != err_b)

        # Day 1: card A correct fails resolve_error.
        self.today = DAY0 + timedelta(days=1)
        with patch.object(practice, "resolve_error", AsyncMock(side_effect=TimeoutError("store"))):
            with self.assertRaises(PracticeStorageError):
                await record_review(
                    self.user,
                    review_id="r-cross-a1",
                    session_id="ps_cross_a1",
                    card_id=card_a["card_id"],
                    selected_index=card_a["answer_index"],
                )

        # Replaying card A's review_id against card B must NOT touch card A or card B's errors.
        wrong_card_replay = await record_review(
            self.user,
            review_id="r-cross-a1",
            card_id=card_b["card_id"],
            selected_index=card_b["answer_index"],
        )
        self.assertFalse(wrong_card_replay["applied"])
        still_open = {err["error_id"] for err in await list_errors(self.user, document_id="notes.md")}
        self.assertEqual(still_open, {err_a, err_b})
        state_mid = await self._state()
        self.assertEqual(state_mid["cards"][card_b["card_id"]]["open_error"], err_b)
        self.assertIn("r-cross-a1", state_mid.get("pending_resolves", {}))

        # Replaying card A's review_id against card A resolves ONLY card A.
        fixed = await record_review(
            self.user,
            review_id="r-cross-a1",
            card_id=card_a["card_id"],
            selected_index=card_a["answer_index"],
        )
        self.assertFalse(fixed["applied"])
        self.assertEqual(
            [err["error_id"] for err in await list_errors(self.user, document_id="notes.md")],
            [err_b],
        )
        state_after = await self._state()
        self.assertIsNone(state_after["cards"][card_a["card_id"]]["open_error"])
        self.assertEqual(state_after["cards"][card_b["card_id"]]["open_error"], err_b)

        # Cross-card guard for failed wrong-question append too: card C wrong review_id
        # resent against card A must not invent a mistake for card A, while resending
        # against card C still repairs card C's error entry.
        self.today = DAY0 + timedelta(days=2)
        with patch.object(practice, "append_error", AsyncMock(side_effect=TimeoutError("store"))):
            with self.assertRaises(PracticeStorageError):
                await self._answer(card_c, correct=False, review_id="r-cross-c-wrong")
        await self._answer(card_a, correct=False, review_id="r-cross-c-wrong")
        open_after_mismatch = {
            err["error_id"] for err in await list_errors(self.user, document_id="notes.md")
        }
        self.assertEqual(open_after_mismatch, {err_b})
        await self._answer(card_c, correct=False, review_id="r-cross-c-wrong")
        open_after_repair = {
            err["error_id"] for err in await list_errors(self.user, document_id="notes.md")
        }
        self.assertEqual(len(open_after_repair), 2)
        self.assertIn(err_b, open_after_repair)

    async def test_legacy_state_without_pending_resolves_remains_readable(self):
        card = self.cards[0]
        await self._answer(card, correct=False, review_id="r-legacy-0")

        # Strip new optional fields to simulate pre-R5 persisted state.
        def strip_new_fields(current):
            state = dict(current or {})
            state.pop("pending_resolves", None)
            state.pop("wrong_review_cards", None)
            return state, None

        await practice.mutate_bank_state(self.user, practice.STATE_BANK, strip_new_fields)
        summary = await today_summary(self.user)
        self.assertEqual(summary["answered_today"], 1)

        # In-session retry leaves error untouched on legacy state.
        retry_res = await self._answer(card, correct=True, retry=True, review_id="r-legacy-retry")
        self.assertFalse(retry_res["applied"])
        self.assertEqual(len(await list_errors(self.user, document_id="notes.md")), 1)

        # Next-day correct resolves cleanly on legacy state.
        self.today = DAY0 + timedelta(days=1)
        resolved = await self._answer(card, correct=True, review_id="r-legacy-1")
        self.assertTrue(resolved["applied"])
        self.assertEqual(await list_errors(self.user, document_id="notes.md"), [])


class TestTodaySummary(PracticeTestCase):
    async def test_counts_progress_and_streak(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        for offset in range(3):
            self.today = DAY0 + timedelta(days=offset)
            card = (await start_session(self.user, count=1))["cards"][0]
            await self._answer(card, correct=offset != 1)

        summary = await today_summary(self.user)

        self.assertEqual(summary["date"], (DAY0 + timedelta(days=2)).isoformat())
        self.assertEqual((summary["answered_today"], summary["correct_today"]), (1, 1))
        self.assertEqual(summary["streak_days"], 3)
        self.assertEqual(summary["daily_goal"], 10)
        self.assertEqual(summary["suggested_document_id"], "notes.md")
        deck = summary["decks"][0]
        self.assertEqual((deck["total"], deck["build"]["status"]), (9, "ready"))
        self.assertEqual((deck["build"]["covered_chunks"], deck["build"]["total_chunks"]), (6, 20))
        self.assertEqual(deck["new"] + deck["due"] <= deck["total"], True)

        # 次日早上还没学：连续天数仍从昨天往前数；隔一天没学就归零。
        self.today = DAY0 + timedelta(days=3)
        self.assertEqual((await today_summary(self.user))["streak_days"], 3)
        self.today = DAY0 + timedelta(days=4)
        self.assertEqual((await today_summary(self.user))["streak_days"], 0)

    async def test_untouched_documents_are_listed_as_not_started(self):
        summary = await today_summary(self.user)

        self.assertEqual((summary["due_count"], summary["new_count"]), (0, 0))
        self.assertEqual(summary["suggested_document_id"], "notes.md")
        self.assertEqual(summary["decks"][0]["build"],
                         {"status": "not_started", "covered_chunks": 0,
                          "total_chunks": 0, "error": None})

    async def test_a_streak_longer_than_the_history_window_is_not_cut_short(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        card = (await start_session(self.user, count=1))["cards"][0]
        days = 150

        def many_days(current):
            state = practice._normalize_state(current)
            for offset in range(days):
                day = (DAY0 - timedelta(days=offset + 1)).isoformat()
                state["days"][day] = {"answered": 3, "correct": 2}
            # 很久以前、和当前这段不相连的记录，应该被清掉。
            for offset in range(300, 320):
                day = (DAY0 - timedelta(days=offset)).isoformat()
                state["days"][day] = {"answered": 1, "correct": 1}
            return state, None

        await practice.mutate_bank_state(self.user, practice.STATE_BANK, many_days)

        result = await self._answer(card, correct=True)

        self.assertEqual(result["today"]["streak_days"], days + 1)
        kept = (await self._state())["days"]
        self.assertEqual(len(kept), days + 1)
        self.assertNotIn((DAY0 - timedelta(days=300)).isoformat(), kept)

    async def test_answers_for_a_deleted_document_are_refused(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        card = (await start_session(self.user, count=1))["cards"][0]
        del self.documents["notes.md"]

        with self.assertRaises(PracticeCardNotFoundError):
            await self._answer(card, correct=False)

        state = await self._state()
        self.assertEqual(state["days"], {})
        self.assertEqual(await list_errors(self.user), [])

    async def test_a_document_that_comes_back_unchanged_keeps_its_progress(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        card = (await start_session(self.user, count=1))["cards"][0]
        await self._answer(card, correct=True)
        before = (await self._state())["cards"]

        # 材料暂时不见了（例如存储卷没挂上）：题卡不出现，但进度先留着。
        del self.documents["notes.md"]
        self.assertEqual((await today_summary(self.user))["decks"], [])
        missing = await self._state()
        self.assertEqual(missing["cards"], before)
        self.assertIn("missing_since", missing["decks"]["notes.md"])

        self.documents["notes.md"] = "v1"
        summary = await today_summary(self.user)

        self.assertEqual(summary["decks"][0]["total"], 9)
        state = await self._state()
        self.assertEqual(state["cards"], before)
        self.assertNotIn("missing_since", state["decks"]["notes.md"])

    async def test_a_document_gone_past_the_grace_period_is_cleaned_up(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        card_ids = list((await self._state())["cards"])
        del self.documents["notes.md"]
        await today_summary(self.user)

        def long_ago(current):
            state = practice._normalize_state(current)
            gone_on = date.today() - timedelta(days=practice.RETIRED_GRACE_DAYS + 1)
            state["decks"]["notes.md"]["missing_since"] = gone_on.isoformat()
            return state, None

        await practice.mutate_bank_state(self.user, practice.STATE_BANK, long_ago)
        await today_summary(self.user)

        state = await self._state()
        self.assertEqual((state["cards"], state["decks"]), ({}, {}))
        self.assertEqual(await get_bank_events(self.user, practice.CARD_BANK, card_ids), {})

    async def test_reuploading_under_the_same_name_retires_the_old_deck(self):
        await build_deck_batch(self.user, "notes.md", "v1")
        old = (await start_session(self.user, count=1))["cards"][0]
        self.documents["notes.md"] = "v2"

        # 换版后、重新备题之前送达的旧卡作答：不计分，不进错题本。
        with self.assertRaises(PracticeCardNotFoundError):
            await self._answer(old, correct=False)
        self.assertEqual((await self._state())["days"], {})
        self.assertEqual(await list_errors(self.user), [])
        self.assertEqual(await get_bank_events(self.user, practice.CARD_BANK, [old["card_id"]]), {})

        summary = await today_summary(self.user)
        self.assertEqual(summary["decks"][0]["total"], 0)
        self.assertEqual(summary["decks"][0]["build"]["status"], "not_started")
        self.assertEqual((await start_session(self.user, count=5))["cards"], [])
        # 这份材料之前练过，换版后自动重新备题。
        self.assertEqual(self.scheduled[-1], (self.user, "notes.md", "v2"))

        await build_deck_batch(self.user, "notes.md", "v2")
        state = await self._state()
        self.assertNotIn(old["card_id"], state["cards"])
        self.assertEqual(state["decks"]["notes.md"]["collection"], "v2")
        self.assertEqual(len(state["cards"]), 9)
        with self.assertRaises(PracticeCardNotFoundError):
            await self._answer(old, correct=True)

    async def test_daily_goal_comes_from_the_environment(self):
        with patch.dict("os.environ", {"PRACTICE_DAILY_GOAL": "25"}):
            self.assertEqual((await today_summary(self.user))["daily_goal"], 25)
        with patch.dict("os.environ", {"PRACTICE_DAILY_GOAL": "nonsense"}):
            self.assertEqual((await today_summary(self.user))["daily_goal"], 10)


class TestGenerationFailureKinds(unittest.TestCase):
    @staticmethod
    def _status_error(status: int) -> APIStatusError:
        request = httpx.Request("POST", "http://provider.invalid/v1/chat/completions")
        return APIStatusError(
            "provider error", response=httpx.Response(status, request=request), body=None
        )

    def test_provider_trouble_is_retried_later(self):
        for error in (
            RetryExhausted("gave up"),
            TimeoutError("deadline"),
            ProviderConfigurationError("structured", ("missing key",)),
            self._status_error(401),
            self._status_error(404),
            self._status_error(429),
            self._status_error(503),
        ):
            with self.subTest(error=type(error).__name__, status=getattr(error, "status_code", None)):
                self.assertTrue(practice._should_retry_generation(error))

    def test_content_specific_failures_are_skipped(self):
        for error in (
            self._status_error(400),   # 内容审核、请求体不被接受
            self._status_error(422),
            AttributeError("'NoneType' object has no attribute 'questions'"),
            ValueError("could not parse structured output"),
        ):
            with self.subTest(error=type(error).__name__, status=getattr(error, "status_code", None)):
                self.assertFalse(practice._should_retry_generation(error))


class TestResolveToday(unittest.TestCase):
    def test_client_date_is_trusted_only_near_the_server_date(self):
        server = date.today()
        self.assertEqual(resolve_today(None), server)
        self.assertEqual(resolve_today("not-a-date"), server)
        tomorrow = server + timedelta(days=1)
        self.assertEqual(resolve_today(tomorrow.isoformat()), tomorrow)
        self.assertEqual(resolve_today((server + timedelta(days=30)).isoformat()), server)
        self.assertEqual(resolve_today((server - timedelta(days=2)).isoformat()), server)

    def test_reviews_may_arrive_late_but_never_from_the_future(self):
        server = date.today()
        week_ago = server - timedelta(days=7)
        self.assertEqual(resolve_today(week_ago.isoformat(), allow_past_days=30), week_ago)
        self.assertEqual(
            resolve_today((server - timedelta(days=31)).isoformat(), allow_past_days=30), server
        )
        self.assertEqual(
            resolve_today((server + timedelta(days=2)).isoformat(), allow_past_days=30), server
        )


class TestBackgroundBuild(unittest.IsolatedAsyncioTestCase):
    async def test_one_task_per_document_and_shutdown_cancels_it(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_batch(user_id, document_id, version):
            started.set()
            await release.wait()

        user = f"practice-{uuid.uuid4().hex}"
        with patch.object(practice, "build_deck_batch", slow_batch):
            self.assertTrue(practice.schedule_build(user, "notes.md", "v1"))
            self.assertFalse(practice.schedule_build(user, "notes.md", "v1"))
            await started.wait()
            self.assertTrue(practice._is_building(user, "notes.md"))

            await practice.cancel_practice_builds()

        self.assertFalse(practice._is_building(user, "notes.md"))
        self.assertEqual(practice._build_tasks, {})

    async def test_finished_task_is_forgotten_so_the_next_batch_can_start(self):
        batch = AsyncMock(return_value=0)
        user = f"practice-{uuid.uuid4().hex}"
        with patch.object(practice, "build_deck_batch", batch):
            practice.schedule_build(user, "notes.md", "v1")
            await asyncio.gather(*practice._build_tasks.values())
            await asyncio.sleep(0)
            self.assertFalse(practice._is_building(user, "notes.md"))
            self.assertTrue(practice.schedule_build(user, "notes.md", "v1"))
            await asyncio.gather(*practice._build_tasks.values())
            await asyncio.sleep(0)
        self.assertEqual(batch.await_count, 2)
        self.assertEqual(practice._build_tasks, {})


if __name__ == "__main__":
    unittest.main()
