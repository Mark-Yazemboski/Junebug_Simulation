# Advanced Air Mobility Vehicle Simulation
'''
File originally created: 10/5/2026
Authors: Utku Hafizoglu
'''

'''
This file contains the PS5Controller class for the simulation, an
InputDevice subclass for reading commands from a PS5 DualSense controller via
pygame's joystick module. Uses the standard mode-2 layout: right stick is
roll/pitch, left stick is yaw/altitude. Maps the controller's axes and buttons
to the same semantic actions as the other input devices.
'''

import os
import logging

# Needed to set these environment variables before importing pygame to ensure that the controller is detected correctly
os.environ.setdefault('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '1')
os.environ.setdefault('SDL_JOYSTICK_RAWINPUT', '0')

import pygame

from src.InputDevice import InputDevice

class PS5Controller(InputDevice):
    """
        InputDevice subclass for a PS5 DualSense controller.
    """

    #Constants for the PS5 controller's axes and buttons (DualSense reports no hats, the d-pad is buttons)
    AXIS_LEFT_X = 0
    AXIS_LEFT_Y = 1
    AXIS_RIGHT_X = 2
    AXIS_RIGHT_Y = 3
    AXIS_LEFT_TRIGGER = 4
    AXIS_RIGHT_TRIGGER = 5
    CROSS_BUTTON = 0
    CIRCLE_BUTTON = 1
    SQUARE_BUTTON = 2
    TRIANGLE_BUTTON = 3
    L1_BUTTON = 9
    R1_BUTTON = 10
    DPAD_UP_BUTTON = 11
    DPAD_DOWN_BUTTON = 12
    DPAD_LEFT_BUTTON = 13
    DPAD_RIGHT_BUTTON = 14

    DEADBAND = 0.05 # stick values inside this band are treated as centred

    def __init__(self):
        super().__init__()

        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No PS5 controller detected by pygame")

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

        logging.debug("PS5 controller initialized: %s", self.joystick.get_name())

        # Raw control inputs from the PS5 controller, stored in a dictionary format
        self.raw_input = {
            'left_stick_x': 0.0,
            'left_stick_y': 0.0,
            'right_stick_x': 0.0,
            'right_stick_y': 0.0,
            'left_trigger': 0.0,
            'right_trigger': 0.0,
            'cross': False,
            'circle': False,
            'square': False,
            'triangle': False,
            'l1': False,
            'r1': False,
            'dpad_up': False,
            'dpad_down': False,
            'dpad_left': False,
            'dpad_right': False
        }

    def _stick(self, axis : int, invert : bool = False) -> float:
        #Reads one stick axis, applies the deadband, and optionally flips the sign
        val = self.joystick.get_axis(axis)
        if invert: val = -val
        if abs(val) < self.DEADBAND: val = 0.0
        return round(val, 3)

    def get_raw_input(self):

        # Pumps input and empties queued events
        pygame.event.clear()

        #Accumulates all of the tracked axes and buttons on the PS5 controller into one dictionary
        self.raw_input = {
                'left_stick_x': self._stick(self.AXIS_LEFT_X),
                'left_stick_y': self._stick(self.AXIS_LEFT_Y, invert=True),   # up = +1
                'right_stick_x': self._stick(self.AXIS_RIGHT_X),
                'right_stick_y': self._stick(self.AXIS_RIGHT_Y, invert=True), # up = +1
                'left_trigger': round((self.joystick.get_axis(self.AXIS_LEFT_TRIGGER) + 1) / 2, 3),
                'right_trigger': round((self.joystick.get_axis(self.AXIS_RIGHT_TRIGGER) + 1) / 2, 3),
                'cross': self.joystick.get_button(self.CROSS_BUTTON) > 0,
                'circle': self.joystick.get_button(self.CIRCLE_BUTTON) > 0,
                'square': self.joystick.get_button(self.SQUARE_BUTTON) > 0,
                'triangle': self.joystick.get_button(self.TRIANGLE_BUTTON) > 0,
                'l1': self.joystick.get_button(self.L1_BUTTON) > 0,
                'r1': self.joystick.get_button(self.R1_BUTTON) > 0,
                'dpad_up': self.joystick.get_button(self.DPAD_UP_BUTTON) > 0,
                'dpad_down': self.joystick.get_button(self.DPAD_DOWN_BUTTON) > 0,
                'dpad_left': self.joystick.get_button(self.DPAD_LEFT_BUTTON) > 0,
                'dpad_right': self.joystick.get_button(self.DPAD_RIGHT_BUTTON) > 0,
            }

        #Returns all of the tracked inputs from the PS5 controller in a dictionary format
        return self.raw_input

    def get_left_right(self) -> float:
        #Matching horizontal stick inputs command left/right translation
        return (self.raw_input['left_stick_x'] + self.raw_input['right_stick_x']) / 2

    def get_forward_backward(self) -> float:
        #Matching vertical stick inputs command forward/backward translation
        return (self.raw_input['left_stick_y'] + self.raw_input['right_stick_y']) / 2

    def get_yaw(self) -> float:
        #Opposing vertical stick inputs command yaw, matching the keyboard mapping
        return (self.raw_input['left_stick_y'] - self.raw_input['right_stick_y']) / 2

    def get_up_down(self) -> float:
        #Sticks inward command ascent; sticks outward command descent
        return (self.raw_input['left_stick_x'] - self.raw_input['right_stick_x']) / 2

    def get_reset(self) -> bool:
        #Maps the cross button to a reset command for the simulation
        return self.raw_input['cross']

    def get_view_toggle(self) -> bool:
        #Maps the triangle button to a view toggle command for the simulation
        return self.raw_input['triangle']

    def get_camera_pan(self) -> float:
        #Maps the d-pad left/right to a camera pan command for the simulation
        return round((self.raw_input['dpad_right'] - self.raw_input['dpad_left']) / 2, 3)

    def get_exit_sim(self) -> bool:
        #Maps L1 + R1 + square to an exit command for the simulation
        return self.raw_input['l1'] and self.raw_input['r1'] and self.raw_input['square']

    def print_controls(self):
        """Print how to use the controls for the PS5 controller to the console."""

        print("""
        ======================== PS5 CONTROLLER CONTROLS ========================

        ZERO-TURN MOWER CONTROLS (use both sticks together)
            Directions below refer to physical stick movement.

        TRANSLATION
            Both sticks up .......... forward
            Both sticks down ........ backward
            Both sticks left ........ left
            Both sticks right ....... right

        YAW
            Left up + right down .... yaw left
            Left down + right up .... yaw right

        ALTITUDE
            Sticks inward ........... up (left rightward, right leftward)
            Sticks outward .......... down (left leftward, right rightward)

        Move both sticks equally for a pure command. Unequal inputs mix
        translation with yaw or altitude; one stick alone mixes both
        at half strength. Center both sticks for zero motion commands.

        SIM COMMANDS
            Cross ................... reset
            L1  +  R1  +  Square .... exit simulation
            Triangle ................ toggle view mode
            D-pad left/right ........ camera pan left/right
            

        =========================================================================
        """)