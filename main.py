# Advanced Air Mobility Vehicle Simulation

'''
File originally created: 2/4/2024
Authors: Jimmy Bennink

This file serves as the main script for the vehicle simulation and the only 
script that needs to be ran to run the simulation.
'''

from src.Vehicle import Vehicle
from src.Controller import Controller
from src.Environment import Environment

import time as tm # For reading real-world time
import numpy as np # For data handling
import logging  # For logging throughout the code
import subprocess # For closing airsim when program is killed
import csv

from src.Inputs.Joysticks import Joysticks
from src.Inputs.Keyboard import Keyboard
from src.Inputs.Xbox_Controller import XboxController
from src.Inputs.PS5_Controller import PS5Controller
from src.Inputs.XboxControllerStandard import XboxControllerStandard
from src.Inputs.XboxControllerTriggerUp import XboxControllerTriggerUp

from src.Utilities import rk4 # For integrating the state forward in time



class StopSimulation(Exception):
    """ 
        Exception class only raised to indicate when the user ends the sim with 
        the key command (pressing both triggers)
    """ 
    pass

def start_logging(type : str):
    '''File for setting up how the logs are being saved.'''

    # Format logs based on type of runs being done
    match type:
        case 'debug': 
            file_name = 'Logs/debug.log' # will overwrite last debug log
            log_level = logging.DEBUG
        
        case 'default': 
            file_name = 'Logs/default_' + tm.strftime("%Y-%m-%d--%H-%M-%S") + '.log'
            log_level = logging.INFO
        
        case _:
            print('ERROR: unknown logging method')
            exit()

    # Configure the logging behavior
    logging.basicConfig(
            level=log_level,
            format="%(asctime)-22s %(levelname)-9s %(message)s",
            filemode='w',                
            datefmt="%Y-%m-%d %H:%M:%S",
            filename=file_name)
    
    # Print initial line to the log file
    logging.info("Logging initialized")

def kill_sim(env : Environment):
    '''Terminate the threads, delete the pointers, and kill python'''

    logging.warning("Simulation.kill() function executed")

    # Kill AirSim and the Unreal processes it spawned
    env.close()

    # Kill python and therefore kill the joystick thread (bc it's a daemon)
    print("\n")
    exit()

def reset_sim(env : Environment, vehicle : Vehicle, controller : Controller):
    '''Reset the simulation to the initial state'''

    logging.warning("Simulation.reset() function executed")

    #Reset the vehicle state
    vehicle.reset_vehicle()

    #Reset the environment state
    env.reset()

    #Resets variables in the controller like integral gains
    controller.initilize_contorller_variables()

    start_time = tm.time()
    time = np.arange(0, time_f + sim_dt, sim_dt)
    curr_time = 0
    i = 0
    last_view_toggle_time = 0
    view_state_index = 0

    return start_time, time, curr_time, i, last_view_toggle_time, view_state_index

if __name__ == "__main__":

    # ========================================================================
    #   THIS IS THE ONLY DATA THAT NEEDS TO BE SET TO RUN THE SIMULATION
    # ========================================================================

    INPUT_TYPE = "xbox" #"keyboard", "joysticks", "xbox", or "ps5", "xbox_standard", "xbox_trigger_up"
    CONTROL_TYPE = "turn_cordination_nmpc"   #"rate, angle, velocity, position, turn_cordination_nmpc"

    gains_file = 'Small_vehicle_gains_Fixed.txt'  # path relative to git repository
    froude_scale = (14.74 / 4.2)**(1/3)       #None for no scaling




    time_f = 30000  # sim duration [seconds]
    logging_type = 'debug'  # 'debug'  or  'default'
    input_classes = {
        "keyboard": Keyboard,
        "joysticks": Joysticks,
        "xbox": XboxController,
        "xbox_standard": XboxControllerStandard,
        "ps5" : PS5Controller,
        "xbox_trigger_up": XboxControllerTriggerUp,
        }

    # ========================================================================

    # Start logging data with specified logging method (debug or default)
    start_logging(logging_type)

    # Set the simulation time parameters
    sim_rate = 30 # refresh rate [Hz]
    sim_dt = 1/sim_rate
    time = np.arange(0, time_f + sim_dt, sim_dt)
    logging.info("Sim duration: %s [s]", str(time_f))
    logging.info("Sim rate: %s [Hz]", str(sim_rate))

    # Create an instance of the simulation objects
    vehicle = Vehicle('Junebug')
    controller = Controller(gains_file, sim_dt, CONTROL_TYPE, vehicle, froude_scale)
    environment = Environment(sim_dt)

    #Sets up the input device based on the user selection
    try:
        input_device = input_classes[INPUT_TYPE]()
    except KeyError:
        raise ValueError(f"Unknown input type: {INPUT_TYPE}")

    
    input_device.print_controls() # Print the controls for the input device to the console

    # Initialize sim variables
    start_time = tm.time()
    curr_time = 0
    i = 0

    was_collided = False # Flag to track if the vehicle has collided in the previous iteration
    cooldown_reset_warning = False # Flag to track if the reset cooldown warning has been printed
    freecam_active = False # Flag to track if the freecam is on
    was_freecam_toggle = False # Flag to track if the freecam toggle was held in the previous iteration

    # View cycling state machine: Free_Cam_View -> Follow_View -> First_Person_View -> ...
    VIEW_STATES = ["Pan_Cam_View", "Follow_View", "First_Person_View"]
    view_state_index = 0
    view_state = VIEW_STATES[view_state_index]
    last_view_toggle_time = 0.0 # Real time of the last accepted view toggle, used for the 1 second debounce


    # Run the loop no faster than real time
    # The whole loop lives inside this try so that StopSimulation is actually
    # caught, and so the finally block always closes AirSim on the way out.
    try:
        while(curr_time < start_time + time_f and i < len(time)):

            #Update the input device to read the latest inputs from the user
            #and map them to the semantic actions for the simulation
            input_device.update()

            

            # Real time
            curr_time = tm.time() - start_time

            # Slows down the loop to real time if its running faster
            if(curr_time + sim_dt > time[i]):

                #Checks if the input device has raised the exit_sim flag
                if input_device.exit_sim:
                    raise StopSimulation
    
                #Checks if the input device has raised the reset flag
                if input_device.reset:
                    if curr_time < 1.0 and  not cooldown_reset_warning:
                        print("Reset cooldown not finished")
                        cooldown_reset_warning = True
                    elif curr_time > 1.0:
                        print("Resetting simulation, current time: ", curr_time)
                        cooldown_reset_warning = False
                        
                        start_time, time, curr_time, i, last_view_toggle_time, view_state_index= reset_sim(environment, vehicle, controller)

                logging.info("t= %s", str(time[i])) # log the time - essential for plotting

                # Perform logging
                logging.info("State_deriv: %s", str(vehicle.x_dot.tolist()))
                logging.info("State: %s", str(vehicle.x.tolist()))
                logging.debug("Raw_input: %s", str(input_device.raw_input))
                logging.debug("reset: %s", str(input_device.reset))
                logging.info("Controls_out: %s", str(controller.act_controls))
                speeds = []
                for rotor in vehicle.rotors:
                    speeds.append(rotor.omega)
                logging.info("Motor Speeds: %s", str(speeds))
                logging.debug("Rotor ThrustsX: %s", str(np.column_stack(vehicle.rotor_thrusts)[0].tolist()))
                logging.debug("Rotor ThrustsY: %s", str(np.column_stack(vehicle.rotor_thrusts)[1].tolist()))
                logging.debug("Rotor ThrustsZ: %s", str(np.column_stack(vehicle.rotor_thrusts)[2].tolist()))
                logging.debug("Rotor TorquesX: %s", str(vehicle.rotor_torques[:, 0].tolist()))
                logging.debug("Rotor TorquesY: %s", str(vehicle.rotor_torques[:, 1].tolist()))
                logging.debug("Rotor TorquesZ: %s", str(vehicle.rotor_torques[:, 2].tolist()))

                #consolidate the manual control values into a list for easier handling
                #List includes: [left_right, forward_backward, yaw, up_down] commands
                manual_control_values = [input_device.left_right, input_device.forward_backward, input_device.yaw, -input_device.up_down]
                logging.info("Controls_in: %s", 'left_right: ' + str(manual_control_values[0]) + ', forward_backward: ' + str(manual_control_values[1]) + ', yaw: ' + str(manual_control_values[2]) + ', up_down: ' + str(manual_control_values[3]))

                #runs the controller defined in CONTROL_TYPE
                controller.run_controller(manual_control_values, vehicle.x, vehicle.x_dot)


                # Perform motor mixing to update motor speeds
                vehicle.motor_mixing(controller.act_controls)

                # Integrate forward in time
                vehicle.x_dot = rk4(vehicle.x, time[i], sim_dt, vehicle.EOMs)
                vehicle.x = vehicle.x + sim_dt * vehicle.x_dot

                # Update pose in visual environment
                environment.update_pose(vehicle.x)

                #-------------------------------
                #VIEW MANAGER
                #-------------------------------
                # Cycles through the view states when the view toggle is pressed and the 1 second debounce has elapsed
                if input_device.view_toggle and (curr_time - last_view_toggle_time) >= 1.0:
                    view_state_index = (view_state_index + 1) % len(VIEW_STATES)
                    view_state = VIEW_STATES[view_state_index]
                    last_view_toggle_time = curr_time
                    logging.info("View state changed to: %s", view_state)
                
                environment.view_manager(view_state,vehicle.x,input_device.camera_pan)



                # Check for collision
                collision = environment.client.simGetCollisionInfo()


                #Only prints a collision message when the vehicle has just collided, not when it is still in contact with the object
                if collision.has_collided: 
                    if not was_collided:
                        print(f"Collision!")
                        was_collided = True
                else:
                    was_collided = False


                # Iterate counter
                i += 1

        logging.critical("Simulation ran full duration")

    except StopSimulation:
        logging.critical("Triggers pressed, StopSimulation flag raised")

    except Exception:
        logging.exception("Default simulation except statement executed")

    finally:
        # Runs on normal exit, StopSimulation, a crash, or Ctrl+C
        kill_sim(environment)
