# Advanced Air Mobility Vehicle Simulation
'''
File originally created: 9/9/2026
Authors: Mark Yazemboski
'''

'''
This class will be the super class for any of the input types in the simulation, this will
Allow for the seamless use of the joysticks, Xbox controllers, keyboards, and other input devices
in the simulation.
'''

from abc import ABC, abstractmethod

class InputDevice(ABC):
    """
    Each subclass owns two separate jobs, which should stay separate:
        1. Reading its own raw hardware input into self.raw_input, however it
           needs to (background thread, polling, etc.).
        2. Mapping that raw input into the semantic actions below. This is
           where device- and control-scheme-specific logic lives 
    """

    def __init__(self):
        self.raw_input = None
        self.exit_sim = False
        self.up_down = 0.0
        self.left_right = 0.0
        self.forward_backward = 0.0
        self.yaw = 0.0
        self.stop = False
        self.reset = False
        self.view_toggle = 0
        self.freecam_toggle = False
        self.camera_pan = 0.0

    @abstractmethod
    def get_raw_input(self):
        """Refresh self.raw_input to the latest hardware snapshot (and return it)."""

    @abstractmethod
    def get_exit_sim(self) -> bool:
        """True if the user has requested the simulation exit."""

    @abstractmethod
    def get_up_down(self) -> float:
        """Commanded 'vertical' axis, built from self.raw_input."""

    @abstractmethod
    def get_left_right(self) -> float:
        """Commanded 'horizontal' axis, built from self.raw_input."""

    @abstractmethod
    def get_forward_backward(self) -> float:
        """Commanded 'forward backward' axis, built from self.raw_input."""

    @abstractmethod
    def get_yaw(self) -> float:
        """Commanded yaw axis, built from self.raw_input."""

    @abstractmethod
    def get_reset(self) -> bool:
        """True if a reset simulation command has been received."""

    @abstractmethod
    def get_view_toggle(self) -> bool:
        """True if a view toggle command has been received."""

    @abstractmethod
    def get_camera_pan(self) -> float:
        """Commanded camera pan axis, built from self.raw_input."""

    @abstractmethod
    def print_controls(self):
        """Print how to use the controls for the input device to the console."""
        

    def update(self):
        """Refresh raw input, then recompute every semantic action from it."""
        self.raw_input = self.get_raw_input()
        self.left_right = self.get_left_right()
        self.forward_backward = self.get_forward_backward()
        self.yaw = self.get_yaw()
        self.up_down = self.get_up_down()
        self.reset = self.get_reset()
        self.view_toggle = self.get_view_toggle()
        self.exit_sim = self.get_exit_sim()
        self.camera_pan = self.get_camera_pan()
