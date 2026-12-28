from fake_window import FakeWindow

from games.baldurs_gate_3.kit import Kit
from pal_llm.controls import Hands


def test_the_mouse_rests_long_enough_for_the_game_to_see_it():
    win = FakeWindow()
    win.hands = Hands(0, borrow=True)
    before = win.hands.settle
    Kit(win)
    assert before < 2 / 30 < win.hands.settle  # two pictures of the game
