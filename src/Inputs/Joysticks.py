# Advanced Air Mobility Vehicle Simulation

'''
File originally created: 3/5/2024
Authors: Jimmy Bennink

File updated to match input architecture: 9/9/2026
Authors: Mark Yazemboski


This file contains the Joysticks class for the simulation, an
InputDevice subclass for reading commands from joysticks, and 
mapping them to the same semantic actions as the other input devices.

'''

import pywinusb.hid as hid  # For reading joystick data
from time import sleep      # For controlling the rate that the sticks are read
import logging              # For logging relevant data
import threading            # For running different processes in separate threads
from src.Utilities import scale_float  # For scaling the raw input from the joysticks to a -1 to 1 range

from src.InputDevice import InputDevice

class Joysticks(InputDevice):

    def __init__(self):
        super().__init__()

        # Raw control inputs from the joysticks
        self.raw_input = {
                    'left_stick_x': 0.0,
                    'left_stick_y': 0.0,
                    'left_stick_turn': 0.0,
                    'right_stick_x': 0.0,
                    'right_stick_y': 0.0,
                    'right_stick_turn': 0.0,
                    'left_trigger': 0.0,
                    'right_trigger': 0.0,
                }



        # Attributes for indicating trigger pulls to determine left v right
        self.device0_trigger = 0
        self.device1_trigger = 0

        logging.debug("Beginning initialization of the joysticks")

        # Run function to determine which stick is the left and which is the right.
        self.Sticks = self.link_sticks()

        logging.debug("Real sticks initialized")

        # Start the joystick thread
        self.joystick_thread =  threading.Thread(target=self.run)
        self.joystick_thread.daemon = True # thread terminates when python terminates
        self.joystick_thread.start()


    """The following methods are the abstract methods from the InputDevice class that are implemented for the joysticks input device.
        Each method maps the raw input from the joysticks to the corresponding semantic action for the simulation.
        They are designed to be easily understood and modified if needed"""

    def get_raw_input(self):
        #Returns all of the tracked inputs from the joysticks in a dictionary format
        return self.raw_input

    def get_left_right(self) -> float:
        #Maps the inputs from the joysticks to a left/right command for the simulation
        return round((self.raw_input['left_stick_x'] + self.raw_input['right_stick_x']) / 2, 3)

    def get_forward_backward(self) -> float:
        #Maps the inputs from the joysticks to a forward/backward command for the simulation
        return round((self.raw_input['left_stick_y'] + self.raw_input['right_stick_y']) / 2, 3)

    def get_up_down(self) -> float:
        #Maps the inputs from the joysticks to an up/down command for the simulation
        return round(self.raw_input['left_stick_x'] - self.raw_input['right_stick_x'], 3)/2

    

    def get_yaw(self) -> float:
        #Maps the inputs from the joysticks to a yaw command for the simulation
        return round((self.raw_input['right_stick_y'] - self.raw_input['left_stick_y']) / 2, 3)

    def get_reset(self) -> bool:
        #Maps the inputs from the joysticks to a reset command for the simulation
        return False

    def get_exit_sim(self) -> bool:
        #Maps the inputs from the joysticks to an exit command for the simulation
        return False

    def get_view_toggle(self) -> bool:
        #Maps the inputs from the joysticks to a view toggle command for the simulation
        return False

    def get_camera_pan(self) -> float:
        #Maps the inputs from the joysticks to a camera pan command for the simulation
        return 0.0


    def print_controls(self):
        """Print how to use the controls for the joysticks to the console."""

        print("""
        ========================= TWIN JOYSTICK CONTROLS ========================

        SETUP
            Pull the trigger on the RIGHT stick when prompted at startup.

        TRANSLATION
            Both sticks forward ..... forward
            Both sticks back ........ backward
            Both sticks left ........ left
            Both sticks right ....... right

        YAW
            Right stick forward  +  left stick back ..... yaw left
            Left stick forward  +  right stick back ..... yaw right

        ALTITUDE
            Right stick trigger ..... up
            Left stick trigger ...... down

        SIM COMMANDS
            Reset ................... not mapped
            Exit .................... not mapped
            View Toggle ............. not mapped
            Camera Pan .............. not mapped

        =========================================================================
        """)





    def link_sticks(self) -> list:
        """ Function to link the left and right hand sticks. This will output a 
        list of the stick devices with the right stick being listed first. """ 

        # Detect the controllers that are plugged in to PC
        devices = hid.HidDeviceFilter(product_name='T.16000M').get_devices()

        # Read data from the sticks
        devices[0].open()
        devices[1].open()
        devices[0].set_raw_data_handler(self.device0_handler)
        devices[1].set_raw_data_handler(self.device1_handler)

        logging.debug("Devices: %s", devices)

        # Determine left v right stick via trigger pull
        print('Press the trigger on the right stick\n')
        while(True):
            if(self.device0_trigger): 
                right = 0
                left = 1
                break
            elif(self.device1_trigger):
                right = 1
                left = 0
                break 
        print('Sticks have been found\n')
        
        # Populate the sticks list with the right stick first
        sticks = []
        sticks.append(devices[right])
        sticks.append(devices[left])

        logging.debug("Right stick is device: %s", str(right))
        logging.debug("Left stick is device: %s", str(left))

        # Clean up the temporary device list
        devices[0].close()
        devices[1].close()

        # First in the list is the right stick, second is the left stick
        return sticks     

    def right_stick_handler(self, data):
        """Function to handle the raw data input from the right stick.""" 

        self.raw_input['right_stick_x'] = round(scale_float(0, 63, -1, 1, data[5]), 2)# roll
        self.raw_input['right_stick_y'] = -round(scale_float(0, 63, -1, 1, data[7]), 2) # pitch
        self.raw_input['right_stick_turn'] = -round(scale_float(0, 255, -1, 1, data[8]), 2) # yaw rate
        self.raw_input['right_trigger'] = data[1] > 0 # right stick trigger

        if self.raw_input['right_stick_x'] < 0.03 and self.raw_input['right_stick_x'] > -0.03:
            self.raw_input['right_stick_x'] = 0.0
        if self.raw_input['right_stick_y'] < 0.03 and self.raw_input['right_stick_y'] > -0.03:
            self.raw_input['right_stick_y'] = 0.0
        if self.raw_input['right_stick_turn'] < 0.03 and self.raw_input['right_stick_turn'] > -0.03:
            self.raw_input['right_stick_turn'] = 0.0


    def left_stick_handler(self, data):
        """Function to handle the raw data input from the left stick.""" 

        self.raw_input['left_stick_x'] = round(scale_float(0, 63, -1, 1, data[5]), 2) # roll
        self.raw_input['left_stick_y'] = -round(scale_float(0, 63, -1, 1, data[7]), 2) # pitch
        self.raw_input['left_stick_turn'] = -round(scale_float(0, 255, -1, 1, data[8]), 2) # yaw rate
        self.raw_input['left_trigger'] = data[1] > 0 # left stick trigger

        if self.raw_input['left_stick_x'] < 0.03 and self.raw_input['left_stick_x'] > -0.03:
            self.raw_input['left_stick_x'] = 0.0
        if self.raw_input['left_stick_y'] < 0.03 and self.raw_input['left_stick_y'] > -0.03:
            self.raw_input['left_stick_y'] = 0.0
        if self.raw_input['left_stick_turn'] < 0.03 and self.raw_input['left_stick_turn'] > -0.03:
            self.raw_input['left_stick_turn'] = 0.0

    def run(self):
        """Function to read data from the joysticks. Should be ran in its own 
        thread.""" 

        # Open the threads to read each stick input
        self.Sticks[0].open()
        self.Sticks[1].open()
        self.Sticks[0].set_raw_data_handler(self.right_stick_handler)
        self.Sticks[1].set_raw_data_handler(self.left_stick_handler)

        logging.debug("Joystick thread started")

        # Keep listening for data from the joysticks
        while(True):
            sleep(0.5)

    def close_sticks(self):
        """Function to close the communication link with the joysticks."""

        self.Sticks[0].close()
        self.Sticks[1].close()

        logging.debug('Joysticks.close_sticks() ran successfully')
           

    # Support functions only used when identifying sticks (see link_sticks())
    def device0_handler(self, data):
        """Function to test if the trigger has been pushed on device 0.""" 
        if(data[1] == 1): 
            self.device0_trigger = 1

    def device1_handler(self, data):
        """Function to test if the trigger has been pushed on device 1.""" 
        if(data[1] == 1): 
            self.device1_trigger = 1
