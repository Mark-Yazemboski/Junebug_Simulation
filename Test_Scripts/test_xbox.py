import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.InputDevice import InputDevice
from src.Inputs.Xbox_Controller import XboxController
import time

Xbox = XboxController()

while True:
    Xbox.update()

    print("Forward: ", Xbox.forward_backward, "Horizontal: ", Xbox.left_right, "Yaw: ", Xbox.yaw, "Up/Down: ", Xbox.up_down)
    # print(raw_input)
    time.sleep(0.1)