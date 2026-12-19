import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.InputDevice import InputDevice
from src.Inputs.Joysticks import Joysticks
import time

Joysticks = Joysticks()

while True:
    Joysticks.update()

    print("Forward: ", Joysticks.forward_backward, "Horizontal: ", Joysticks.left_right, "Yaw: ", Joysticks.yaw, "Up/Down: ", Joysticks.up_down)
    # print(Joysticks.raw_input)
    time.sleep(0.1)