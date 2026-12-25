"""The other pair of eyes. It is played by a function here."""

import numpy as np
import pytest

from engineer.judge import MOST, compare, read_answer, same, spread

SEEN = {"dark": [(("r", i), i < 30) for i in range(100)]}
PICTURE = lambda where: np.full((4, 4, 3), where[1], np.uint8)  # noqa: E731


def judge(says):
    return lambda questions, pictures: [{k: says(int(p[0, 0, 0])) for k in questions} for p in pictures]


@pytest.mark.parametrize(
    "says, ok, words",
    (
        (lambda i: i < 30, True, "24 张一致"),
        (lambda i: i < 32, True, "一致"),
        (lambda i: i >= 30, False, "0 张一致"),
        (lambda i: False, False, "12 张一致"),  # the program sees something that is not there
        (lambda i: None, False, "说不准"),
    ),
)
def test_the_program_is_believed_only_if_somebody_else_sees_the_same(says, ok, words):
    o = compare(judge(says), {"dark": "暗吗？"}, SEEN, PICTURE, 1)
    assert o.ok is ok and words in o.lines[0] and bool(o.wrong) is ("0 张一致" in words or "12 张一致" in words or bool(o.wrong))


def test_what_never_happened_in_the_recordings_cannot_be_judged():
    o = compare(judge(lambda i: False), {"dark": "暗吗？"}, {"dark": [(("r", i), False) for i in range(100)]}, PICTURE, 1)
    assert not o.ok and "没法核对" in o.lines[0]


def test_rare_answers_are_looked_at_as_often_as_common_ones():
    seen = [(i, "battle" if i < 8 else "map") for i in range(300)]
    first, second = spread(seen, 1), spread(seen, 2)
    assert len(first) == MOST and sum(v == "battle" for _, v in first) == 8 and first != second


def test_answers():
    assert read_answer('好的：```json\n{"1": {"a": true}, "3": {"a": null}}\n```', 3) == [{"a": True}, {}, {"a": None}]
    assert read_answer("我不知道", 2) == [{}, {}]
    assert same("逸剑，风云！", "逸剑风云") and same(12, "12") and same("今天天气真好啊", "今天天气真妤啊") and not same("第12回合", "第13回合")
    assert not same(True, "true") and not same(None, False) and same(False, False)
