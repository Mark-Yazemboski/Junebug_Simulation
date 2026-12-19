import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.InputDevice import InputDevice
from src.Inputs.Keyboard import Keyboard
import time

Keyboard = Keyboard()

while True:
    Keyboard.update()

    print("Forward: ", Keyboard.forward_backward, "Horizontal: ", Keyboard.left_right, "Yaw: ", Keyboard.yaw, "Up/Down: ", Keyboard.up_down)
    # print(Keyboard.raw_input)
    time.sleep(0.1)