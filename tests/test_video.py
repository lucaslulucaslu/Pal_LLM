"""The panels of the video. Whether they look right is for a person to say."""

from pal_llm.video import Chat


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

    assert shown({"words": {"left": "左上"}}) == "→ 按键　左上 确认"
    assert shown({"words": {}, "tools": {"press_keys": "敲"}}) == "→ 敲　left enter"
