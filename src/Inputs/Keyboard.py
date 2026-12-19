# Advanced Air Mobility Vehicle Simulation

'''
File originally created: 9/9/2026
Authors: Mark Yazemboski
'''

'''
This file contains the Keyboard class for the simulation, an
InputDevice subclass for reading commands from a keyboard, and 
mapping them to the same semantic actions as the other input devices.
'''

from pynput import keyboard
import threading

from src.InputDevice import InputDevice

class Keyboard(InputDevice):
    """
        InputDevice subclass for a keyboard.
    """

    

    def __init__(self):
        super().__init__()

        #Raw tracked inputs from the keyboard, stored as a dictionary of key states
        self.raw_input = {
            'w': False,
            'a': False,
            's': False,
            'd': False,
            'up': False,
            'down': False,
            'left': False,
            'right': False,
            'space': False,
            'shift': False,
            'q': False,
            'e': False,
            'l': False,
            ',': False,
            '.': False,
        }

        #Start the keyboard listener
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release
        )

        self._listener.daemon = True
        self._listener.start()

    """The following methods are the abstract methods from the InputDevice class that are implemented for the keyboard input device.
    Each method maps the raw input from the keyboard to the corresponding semantic action for the simulation.
    They are designed to be easily understood and modified if needed"""
    def get_raw_input(self):
        #Returns all of the tracked inputs from the keyboard in a dictionary format
        return self.raw_input

    def get_left_right(self) -> float:
        #Maps the inputs from the keyboard to a left/right command for the simulation
        return ((self.raw_input['d'] + self.raw_input['right']) - (self.raw_input['a'] + self.raw_input['left'])) / 2

    def get_forward_backward(self) -> float:
        #Maps the inputs from the keyboard to a forward/backward command for the simulation
        return ((self.raw_input['w'] + self.raw_input['up']) - (self.raw_input['s'] + self.raw_input['down'])) / 2


    def get_yaw(self) -> float:
        #Maps the inputs from the keyboard to a yaw command for the simulation
        return ((self.raw_input['w'] + self.raw_input['down']) - (self.raw_input['s'] + self.raw_input['up']))  / 2

    def get_up_down(self) -> float:
        #Maps the inputs from the keyboard to an up/down command for the simulation
        return ((self.raw_input['d'] + self.raw_input['left'])/2 - (self.raw_input['a'] + self.raw_input['right'])/2)

    def get_reset(self) -> bool:
        #Maps the inputs from the keyboard to a reset command for the simulation
        return self.raw_input['q']

    def get_exit_sim(self) -> bool:
        #Maps the inputs from the keyboard to an exit command for the simulation
        return self.raw_input['q'] and self.raw_input['e']

    def get_view_toggle(self) -> bool:
        #Maps the inputs from the keyboard to a freecam on/off command for the simulation
        return self.raw_input['l']

    def get_camera_pan(self) -> float:
        #Maps the inputs from the keyboard to a freecam orbit command for the simulation
        return self.raw_input['.'] - self.raw_input[',']

    def print_controls(self):
        """Print how to use the controls for the keyboard to the console."""

        print("""
        =========================== KEYBOARD CONTROLS ===========================

        TRANSLATION
            W  +  Up arrow .......... forward
            S  +  Down arrow ........ backward
            A  +  Left arrow ........ left
            D  +  Right arrow ....... right

        YAW
            W  +  Down arrow ........ yaw left
            S  +  Up arrow .......... yaw right

        ALTITUDE
            Space ................... up
            Shift ................... down

        SIM COMMANDS
            Q ....................... reset
            Q  +  E ................. exit simulation
            L ....................... toggle view mode
            , / . ................... camera pan left/right

        =========================================================================
        """)


    def _on_press(self, key):
        """Callback for when a key is pressed. Updates the raw_input dictionary accordingly."""
        try:
            if key.char in self.raw_input:
                self.raw_input[key.char] = True

        except AttributeError:

            if key == keyboard.Key.up:
                self.raw_input['up'] = True
            elif key == keyboard.Key.down:
                self.raw_input['down'] = True
            elif key == keyboard.Key.left:
                self.raw_input['left'] = True
            elif key == keyboard.Key.right:
                self.raw_input['right'] = True
            elif key == keyboard.Key.space:
                self.raw_input['space'] = True
            elif key == keyboard.Key.shift:
                self.raw_input['shift'] = True


    def _on_release(self, key):
        """Callback for when a key is released. Updates the raw_input dictionary accordingly."""
        try:
            if key.char in self.raw_input:
                self.raw_input[key.char] = False

        except AttributeError:

            if key == keyboard.Key.up:
                self.raw_input['up'] = False
            elif key == keyboard.Key.down:
                self.raw_input['down'] = False
            elif key == keyboard.Key.left:
                self.raw_input['left'] = False
            elif key == keyboard.Key.right:
                self.raw_input['right'] = False
            elif key == keyboard.Key.space:
                self.raw_input['space'] = False
            elif key == keyboard.Key.shift:
                self.raw_input['shift'] = False
