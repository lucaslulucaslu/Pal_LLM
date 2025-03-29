import pyautogui
import pygetwindow as gw
import pydirectinput
import time


def focus_window(title):
    try:
        window = gw.getWindowsWithTitle(title)[
            0
        ]  # Get the first window with the given title
        if window.isMinimized:  # Check if the window is minimized
            window.restore()  # Restore the window if it's minimized
        window.activate()  # Bring the window to the front
    except IndexError:
        print(f"No window with title '{title}' found.")


def execute_command(command, duration=0.25):
    if command in ["up", "down", "left", "right", "space", "esc"]:
        pydirectinput.press(command)  # Press the key down
        time.sleep(duration)    # Wait for the duration specified
        # pydirectinput.keyUp(command)
    else:
        print("Invalid command")
