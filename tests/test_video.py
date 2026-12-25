"""The panels of the video. Whether they look right is for a person to say."""

from pal_llm.video import Chat, reword


def test_the_conversation_leaves_out_what_is_not_chinese():
    chat = Chat((420, 300))
    assert chat.feed({"type": "say", "text": "右边的檐下走廊没走过，先去那边。"})
    assert not chat.feed({"type": "say", "text": "The cursor is already on the hammer."})
    assert [x[0] for x in chat.entries] == ["Claude　右边的檐下走廊没走过，先去那边。"]
    assert chat.draw().size == (420, 300)


def test_old_recordings_did_not_say_what_their_tools_are_called():
    def shown(run):
        chat = Chat((420, 300))
        chat.feed({"type": "run", **run})
        chat.feed({"type": "call", "tool": "press_keys", "args": {"why": "看看", "keys": ["left", "enter"]}})
        return chat.plan[1]

    assert shown({"words": {"left": "左上"}}) == "→ 按键　← 确认"
    assert shown({"words": {}, "tools": {"press_keys": "敲"}}) == "→ 敲　← enter"


def test_sentences_put_right_by_hand():
    events = [
        {"type": "say", "text": "Two婢女在台阶下。"},
        {"type": "call", "tool": "travel_to", "args": {"why": "去找Two婢女", "place": "Two婢女"}},
        {"type": "journal", "changed": "quest", "sections": {"quest": "Two婢女见places；回头用 travel_to。"}},
        {"type": "result", "result": "没有找到“Two婢女”。"},
    ]
    reword(events, {"Two婢女": "两个婢女"})
    assert events[0]["text"] == "两个婢女在台阶下。"
    assert events[1]["args"] == {"why": "去找两个婢女", "place": "Two婢女"}
    assert events[2]["sections"] == {"quest": "两个婢女见places；回头用 travel_to。"}
    assert events[3]["result"] == "没有找到“Two婢女”。"  # what the program said stays
