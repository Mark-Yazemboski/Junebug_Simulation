# Advanced Air Mobility Vehicle Simulation
'''
File originally created: 9/9/2026
Authors: Mark Yazemboski
'''

'''
This file contains the XboxController class for the simulation, an
InputDevice subclass for reading commands from an Xbox controller via
pygame's joystick module. Maps the controller's axes and buttons to the
same semantic actions as the other input devices.
'''

import os 
import threading 
import logging 
from time import sleep 

# Needed to set these environment variables before importing pygame to ensure that the Xbox controller is detected correctly
os.environ.setdefault('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '1')
os.environ.setdefault('SDL_JOYSTICK_RAWINPUT', '0')

import pygame

from src.InputDevice import InputDevice

class XboxController(InputDevice):
    """
        InputDevice subclass for an Xbox controller.
    """

    #Constants for the Xbox controller's axes and buttons
    AXIS_LEFT_X = 0
    AXIS_LEFT_Y = 1
    AXIS_RIGHT_X = 3
    AXIS_RIGHT_Y = 4
    AXIS_LEFT_TRIGGER = 2
    AXIS_RIGHT_TRIGGER = 5
    A_BUTTON = 0
    X_BUTTON = 2
    Y_BUTTON = 3
    B_BUTTON = 1
    LB_BUTTON = 4
    RB_BUTTON = 5
    LEFT_STICK_PRESS = 8
    RIGHT_STICK_PRESS = 9

    def __init__(self):
        super().__init__()

        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No Xbox controller detected by pygame")

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

        logging.debug("Xbox controller initialized: %s", self.joystick.get_name())

        # Raw control inputs from the Xbox controller these are all of the buttons and axes that are tracked from the controller,
        # they are all stored in a dictionary format
        self.raw_input = {
            'left_stick_x': 0.0,
            'left_stick_y': 0.0,
            'right_stick_x': 0.0,
            'right_stick_y': 0.0,
            'left_trigger': 0.0,
            'right_trigger': 0.0,
            'a': False,
            'x': False,
            'y': False,
            'b': False,
            'lb': False,
            'rb': False,
            'left_stick_press': False,
            'right_stick_press': False,
            'dpad_up': False,
            'dpad_down': False,
            'dpad_left': False,
            'dpad_right': False
        }


    def get_raw_input(self):

        # Pumps input and empties queued events
        pygame.event.clear()  

        #Acumulates all of the tracked buttons on the xbox controller into one dictionary
        self.raw_input = {
                'left_stick_x': round(self.joystick.get_axis(self.AXIS_LEFT_X), 3),
                'left_stick_y': round(-self.joystick.get_axis(self.AXIS_LEFT_Y), 3),
                'right_stick_x': round(self.joystick.get_axis(self.AXIS_RIGHT_X), 3),
                'right_stick_y': round(-self.joystick.get_axis(self.AXIS_RIGHT_Y), 3),
                'left_trigger': round((self.joystick.get_axis(self.AXIS_LEFT_TRIGGER) + 1) / 2, 3),
                'right_trigger': round((self.joystick.get_axis(self.AXIS_RIGHT_TRIGGER) + 1) / 2, 3),
                'a': self.joystick.get_button(self.A_BUTTON) > 0,
                'x': self.joystick.get_button(self.X_BUTTON) > 0,
                'y': self.joystick.get_button(self.Y_BUTTON) > 0,
                'b': self.joystick.get_button(self.B_BUTTON) > 0,
                'lb': self.joystick.get_button(self.LB_BUTTON) > 0,
                'rb': self.joystick.get_button(self.RB_BUTTON) > 0,
                'left_stick_press': self.joystick.get_button(self.LEFT_STICK_PRESS) > 0,
                'right_stick_press': self.joystick.get_button(self.RIGHT_STICK_PRESS) > 0,
                'dpad_up': self.joystick.get_hat(0)[1] > 0,
                'dpad_down': self.joystick.get_hat(0)[1] < 0,
                'dpad_left': self.joystick.get_hat(0)[0] < 0,
                'dpad_right': self.joystick.get_hat(0)[0] > 0,
                
                #10 is the xbox button
                #7 is the 3 horizontal lines button
                #6 is screen shot button

            }

        #Returns all of the tracked inputs from the Xbox controller in a dictionary format
        return self.raw_input
    
    def get_left_right(self) -> float:
        #Maps the inputs from the Xbox controller to a left/right command for the simulation
        return round((self.raw_input['left_stick_x'] + self.raw_input['right_stick_x']) / 2, 3)

    def get_forward_backward(self) -> float:
        #Maps the inputs from the Xbox controller to a forward/backward command for the simulation
        return round((self.raw_input['left_stick_y'] + self.raw_input['right_stick_y']) / 2, 3)

    def get_yaw(self) -> float:
        #Maps the inputs from the Xbox controller to a yaw command for the simulation
        return -round((self.raw_input['right_stick_y'] - self.raw_input['left_stick_y']) / 2, 3)

    def get_up_down(self) -> float:
            #Maps the inputs from the Xbox controller to an up/down command for the simulation
            return round(self.raw_input['left_stick_x'] - self.raw_input['right_stick_x'], 3)/2

    def get_reset(self) -> bool:
        #Maps the inputs from the Xbox controller to a reset command for the simulation
        return self.raw_input['a']

    def get_view_toggle(self) -> bool:
        #Maps the inputs from the Xbox controller to a view toggle command for the simulation
        return self.raw_input['y']

    def get_camera_pan(self) -> float:
        #Maps the inputs from the Xbox controller to a camera pan command for the simulation
        return round((self.raw_input['dpad_right'] - self.raw_input['dpad_left']) / 2, 3)

    def get_exit_sim(self) -> bool:
        #Maps the inputs from the Xbox controller to an exit command for the simulation
        return self.raw_input['lb'] and self.raw_input['rb'] and self.raw_input['x']

    def print_controls(self):
        """Print how to use the controls for the Xbox controller to the console."""

        print("""
        ======================= XBOX CONTROLLER CONTROLS ========================

        TRANSLATION
            Both sticks up .......... forward
            Both sticks down ........ backward
            Both sticks left ........ left
            Both sticks right ....... right

        YAW
            Right stick up  +  left stick down ...... yaw left
            Left stick up  +  right stick down ...... yaw right

        ALTITUDE
            Right trigger ........... up
            Left trigger ............ down

        SIM COMMANDS
            A ....................... reset
            LB  +  RB  +  X ......... exit simulation
            Y ....................... toggle view mode
            D-Pad Left/Right ........ camera pan left/right

        =========================================================================
        """)


