# Advanced Air Mobility Vehicle Simulation

'''
File originally created: 3/21/2024
Authors: Michael Kramer and Jimmy Bennink

File completely restructured to be more modular and readable: 10/24/2026
Authors: Mark Yazemboski

This file contrains all of the cascade PID functions from rate, angle, acceleration, velocity, and position control.
It then contains the run functions for each control mode, handling the cascade control and all input and frame conversions 
for each control mode.
'''

import logging # For logging relevant data
import numpy as np # For interacting with arrays
from scipy.spatial.transform import Rotation as Rot # For quaternion conversions
from src.Utilities import constrain_array, constrain_float, scale_float, quaternion_to_rotation_matrix, rotation_matrix_to_euler 
from src.Froude_Scaling import *
from src.Turn_Cordination_NMPC import JunebugPointMassModel, NMPC # For the nonlinear MPC controller

CONST_PI = np.pi

class Controller():
    '''
        Base class for the cascade controllers for different flight modes.
    '''

    def __init__(self, gain_file : str, sim_dt : float, control_type : str, vehicle: object, froude_scale : float = None): 
        '''Initializes the controller class'''

        #Set discrete time step for each controller
        self.rate_dt = 1/100
        self.att_dt = 1/100
        self.vel_dt = 1/100

        self.ctrl_N = max(1, round(self.vel_dt / sim_dt))
        self.rate_dt = self.ctrl_N * sim_dt
        self.att_dt = self.ctrl_N * sim_dt
        self.vel_dt = self.ctrl_N * sim_dt
        
        self.accel_dt = self.vel_dt
        self.angle_dt = self.att_dt
        self.pos_dt = self.vel_dt

        #Sets the froude scale for the controller if None, its defaulted to 1.0 (no scaling)
        if froude_scale is not None and froude_scale <= 0:
            raise ValueError("Froude scale must be positive")
        elif froude_scale is None:
            self.froude_scale = 1.0
        else:
            print("A Froude scale is being set!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! Value:", froude_scale)
            self.froude_scale = froude_scale

        #Loads gains from gain file
        self.gain_values = {}
        self.gains_from_file(gain_file)

        #Stores the control type
        self.update_control_type(control_type)

        #Initilizes all of the variables that the controller will use
        self.initilize_contorller_variables()

        #Stores the vehicle object
        self.vehicle_object = vehicle
        self.gravity_vec = np.array(vehicle.gravity_vec)

        #The rate gains are PX4 normalized torque gains, but the mixer expects angular accelerations [rad/s^2]
        #normalized torque -> moment (times the torque authority) -> angular acceleration (times the inverse inertia)
        self.torque_to_ang_accel = np.linalg.inv(vehicle.moi_matrix) @ np.diag(vehicle.torque_authority)
        #Builds the nonlinear MPC used by the "nmpc" control type. Its prediction model takes the mass, wing,
        #fuselage drag and rotor limits from the vehicle, and models the angle and rate loops it commands from this
        #controller's own (Froude-scaled) P gains and rate limits, so it predicts how the vehicle actually responds
        #Inputs are limited to the angle and yaw rate limits from the gain file, and thrust to what the up / down
        #acceleration limits allow around hover. The soft speed limits sit 10% above the fastest speeds the sticks
        #can command so full-stick flight never rides on a limit
        nmpc_model = JunebugPointMassModel(vehicle,
                                           angle_P = self.angle_P_gains[0:2],
                                           rate_P = self.rate_P_gains,
                                           rate_max = np.minimum(self.rate_maxs_rad[0:2], self.rate_mins_rad[0:2]),
                                           tau_T = 0.05)
        speed_limit_margin = 1.1
        self.nmpc_v_xy_max = min(np.min(self.vel_maxs[0:2]), np.min(self.vel_mins[0:2]))
        self.g = np.linalg.norm(self.gravity_vec)
        thrust_min = max(nmpc_model.m * (self.g - self.accel_mins[2]), 0.0)
        thrust_max = min(nmpc_model.m * (self.g + self.accel_maxs[2]), nmpc_model.T_max)
        self.nmpc = NMPC(nmpc_model,
                         lb = np.array([-self.angle_mins_rad[0], -self.angle_mins_rad[1], -self.rate_mins_rad[2], thrust_min]),
                         ub = np.array([self.angle_maxs_rad[0], self.angle_maxs_rad[1], self.rate_maxs_rad[2], thrust_max]),
                         v_xy_max = speed_limit_margin * self.nmpc_v_xy_max,
                         vz_up = speed_limit_margin * self.vel_maxs[2], vz_dn = speed_limit_margin * self.vel_mins[2])
        self.nmpc_u_prev = np.array([0.0, 0.0, 0.0, nmpc_model.T_hover])

        #Coordinated-turn capability (used for the turn-rate cap in run_nmpc_controller). In a level coordinated turn
        #at bank phi: turn rate = g * tan(phi) / V and load factor n = 1 / cos(phi), so the tightest turn is set by
        #how much load the vehicle can carry:
        #  - rotors: the bank a multirotor-style turn uses, 80% of the tilt limit -> n_rotor = 1 / cos(0.8 * tilt)
        #  - wing: the extra lift it makes at the current speed, at 80% of the lift coefficient at the NMPC's
        #    angle-of-attack limit (3 deg below stall), so it grows with CL_a, CL_max, wing area and speed^2
        #The bank is opened past the gain file's tilt limit while turning, up to turn_bank_max (and the NMPC's
        #load-factor limit n_max); with no wing lift the cap is the same as the old multirotor-style cap
        self.nmpc_turn_margin = 0.8
        self.nmpc_turn_bank_max = np.radians(45)
        self.nmpc_turn_bank_rate = np.radians(15)      #how fast the commanded turn rolls in / out [rad/s of bank]
                                                        #(faster = snappier turn entry, but more altitude lost / gained)
        self.nmpc_n_rotor = 1 / np.cos(self.nmpc_turn_margin * np.min(self.angle_maxs_rad))
        self.nmpc_CL_turn = self.nmpc_turn_margin * float(nmpc_model.wing_coeffs(np.array(self.nmpc.a_max))[0])

        

    #Update the control type for the controller
    def update_control_type(self, control_type : str):
        self.control_type = control_type

    #Runs the appropriate controller based on the current control type
    def run_controller(self, user_input : list, vehicle_state : np.ndarray, vehicle_state_dot : np.ndarray):

        if self.control_type == "rate":
            des_moment, des_throttle = self.run_rate_controller(user_input, vehicle_state)
        elif self.control_type == "angle":
            des_moment, des_throttle = self.run_angle_controller(user_input, vehicle_state, vehicle_state_dot)
        elif self.control_type == "velocity":
            des_moment, des_throttle = self.run_velocity_controller(user_input, vehicle_state, vehicle_state_dot)
        elif self.control_type == "position":
            des_moment, des_throttle = self.run_position_hold_velocity_controller(user_input, vehicle_state, vehicle_state_dot)
        elif self.control_type == "turn_cordination_nmpc":
            des_moment, des_throttle = self.run_turn_cordination_nmpc_controller(user_input, vehicle_state, vehicle_state_dot)
        else:
            raise ValueError(f"Unknown control type: {self.control_type}")

        self.act_controls = [des_moment[0], des_moment[1], des_moment[2], des_throttle]

    #Initilizes all of the variables the contorller will use. Needs to be a separate function so we can reset the integral terms when resetting the sim
    def initilize_contorller_variables(self):

        #initializes actuator controls to zeros
        self.act_controls = [0,0,0,0]

        #Initialize integral terms
        self.rate_err_integral = np.array([0.0, 0.0, 0.0])
        self.angle_err_integral = np.array([0.0, 0.0, 0.0])
        self.accel_err_integral = np.array([0.0, 0.0, 0.0])
        self.vel_err_integral = np.array([0.0, 0.0, 0.0])
        self.pos_err_integral = np.array([0.0, 0.0, 0.0])

        #Initialize the desired global position and global velocity for the position hold controller
        self.des_global_pos = np.array([0.0, 0.0, 0.0])
        self.des_global_vel = np.array([0.0, 0.0, 0.0])
        self.des_ref_accel = np.array([0.0, 0.0, 0.0])

        #Initialize the coordinated turn terms
        self.des_course = 0.0
        self.des_turn_rate = 0.0

        #NMPC controller state: global position setpoint and the estimate of the acceleration the NMPC model is
        #missing (disturbance). The NMPC's own plan and warm start are cleared too (it doesn't exist yet on the
        #first call from __init__, it is built right after)
        self.nmpc_pos_sp = None
        self.nmpc_braking = np.array([False, False])    #[horizontal, vertical]: still slowing down after a stick release
        self.nmpc_psi_hold = None                       #heading the NMPC holds when the pilot isn't yawing or turning
        self.nmpc_yaw_settling = False                  #yaw stick was just released and the yaw rate is still dying out
        self.nmpc_d_hat = np.array([0.0, 0.0, 0.0])
        self.nmpc_roll_limit = None                     #roll limit last step (opened up in turns, closes gradually)
        self.nmpc_turn_rate_cmd = 0.0                   #turn rate commanded last step (ramped, see nmpc_turn_bank_rate)
        if hasattr(self, 'nmpc'):
            self.nmpc.reset()
            self.nmpc_u_prev = np.array([0.0, 0.0, 0.0, self.nmpc.model.T_hover])

        
    #Reades the controller gains from a file and sets them to their corrisponding arrays for the controller to use
    def gains_from_file(self, file_name : str):
        
        #Open the gain file and read each line to extract gain values
        with open(file_name, "r") as gain_file:
            for line in gain_file:
                parts = line.split()
                if len(parts) < 2:
                    continue

                try:
                    gain_value = float(parts[1])
                except ValueError:
                    continue

                self.set_gain(parts[0], gain_value)

        logging.info('Gains set successfully from file: %s', file_name)

        #Helper function to get gain values with a default of 0.0 if not found
        gain = lambda name: self.gain_values.get(name, 0.0)

        #----------- RATE GAINS SECTION -------------
        #Optains the P I and D gains for the rate controller for the ROLL PITCH AND YAW axes
        #Saves the P I and D gains in their respective arrays to be efficiently accessed during control calculations
        self.rate_P_gains = fruede_scaling_proportional_rate(np.array([gain(f'RATE_CONTROL_P_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)
        self.rate_I_gains = fruede_scaling_integral_rate(np.array([gain(f'RATE_CONTROL_I_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)
        self.rate_D_gains = fruede_scaling_derivative_rate(np.array([gain(f'RATE_CONTROL_D_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)

        #Sets the initgral limits, and the maximum and minimum allowable rates for each axis
        #Max means the highest positive rate allowed, Min means the highest negative rate allowed
        #The maxs and mins are setup in a way where you can individually control the positive and negative rate limits for each axis
        self.rate_int_lim =  fruede_scaling_integral_limit_rate(np.array([gain(f'MAX_RATE_INTEGRAL_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)
        self.rate_maxs_rad = fruede_scaling_rate_limit(np.deg2rad(np.array([gain(f'MAX_ROLL_RATE_CW'), gain(f'MAX_PITCH_RATE_UP'), gain(f'MAX_YAW_RATE_CW')])), self.froude_scale)
        self.rate_mins_rad = fruede_scaling_rate_limit(np.deg2rad(np.array([gain(f'MAX_ROLL_RATE_CCW'), gain(f'MAX_PITCH_RATE_DOWN'), gain(f'MAX_YAW_RATE_CCW')])), self.froude_scale)


        #----------- ANGLE GAINS SECTION -------------
        #Obtains the P I and D gains for the angle controller for the ROLL PITCH AND YAW axes
        #Saves the P I and D gains in their respective arrays to be efficiently accessed during control calculations
        self.angle_P_gains = fruede_scaling_proportional_angle(np.array([gain(f'ANGLE_CONTROL_P_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)
        self.angle_I_gains = fruede_scaling_integral_angle(np.array([gain(f'ANGLE_CONTROL_I_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)
        self.angle_D_gains = fruede_scaling_derivative_angle(np.array([gain(f'ANGLE_CONTROL_D_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)

        #Sets the integral limits, and the maximum and minimum allowable angles for each axis
        self.angle_int_lim = fruede_scaling_integral_limit_angle(np.array([gain(f'MAX_ANGLE_INTEGRAL_{axis}') for axis in ('ROLL', 'PITCH', 'YAW')]), self.froude_scale)
        self.angle_maxs_rad = fruede_scaling_angle_limit(np.deg2rad(np.array([gain('MAX_ROLL_TILT_CW'), gain('MAX_PITCH_TILT_UP')])), self.froude_scale)
        self.angle_mins_rad = fruede_scaling_angle_limit(np.deg2rad(np.array([gain('MAX_ROLL_TILT_CCW'), gain('MAX_PITCH_TILT_DOWN')])), self.froude_scale)


        #----------- ACCELERATION GAINS SECTION -------------
        #Obtains the P I and D gains for the acceleration controller for the FB LR and Z axes
        #Saves the P I and D gains in their respective arrays to be efficiently accessed during control calculations
        self.accel_P_gains = fruede_scaling_proportional_accel(np.array([gain(f'ACCEL_CONTROL_P_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.accel_I_gains = fruede_scaling_integral_accel(np.array([gain(f'ACCEL_CONTROL_I_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.accel_D_gains = fruede_scaling_derivative_accel(np.array([gain(f'ACCEL_CONTROL_D_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)

        #Sets the integral limits, and the maximum and minimum allowable accelerations for each axis
        self.accel_int_lim = fruede_scaling_integral_limit_accel(np.array([gain(f'MAX_ACCEL_INTEGRAL_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.accel_maxs = fruede_scaling_accel_limit(np.array([gain("MAX_RIGHT_ACCEL"),gain("MAX_FORWARD_ACCEL"), gain("MAX_UP_ACCEL")]), self.froude_scale)
        self.accel_mins = fruede_scaling_accel_limit(np.array([gain("MAX_LEFT_ACCEL"),gain("MAX_BACKWARD_ACCEL"), gain("MAX_DOWN_ACCEL")]), self.froude_scale)


        #----------- VELOCITY GAINS SECTION -------------
        #Obtains the P I and D gains for the velocity controller for the FB LR and Z axes
        #Saves the P I and D gains in their respective arrays to be efficiently accessed during control calculations
        self.vel_P_gains = fruede_scaling_proportional_vel(np.array([gain(f'VELOCITY_CONTROL_P_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.vel_I_gains = fruede_scaling_integral_vel(np.array([gain(f'VELOCITY_CONTROL_I_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.vel_D_gains = fruede_scaling_derivative_vel(np.array([gain(f'VELOCITY_CONTROL_D_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)

        #Sets the integral limits, and the maximum and minimum allowable velocities for each axis
        self.vel_int_lim = fruede_scaling_integral_limit_vel(np.array([gain(f'MAX_VELOCITY_INTEGRAL_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.vel_maxs = fruede_scaling_vel_limit(np.array([gain("MAX_RIGHT_VELOCITY"),gain("MAX_FORWARD_VELOCITY"), gain("MAX_UP_VELOCITY")]), self.froude_scale)
        self.vel_mins = fruede_scaling_vel_limit(np.array([gain("MAX_LEFT_VELOCITY"),gain("MAX_BACKWARD_VELOCITY"), gain("MAX_DOWN_VELOCITY")]), self.froude_scale)


        #----------- POSITION GAINS SECTION -------------
        #Obtains the P I and D gains for the position controller for the FB LR and Z axes
        #Saves the P I and D gains in their respective arrays to be efficiently accessed during control calculations
        self.pos_P_gains = fruede_scaling_proportional_pos(np.array([gain(f'POSITION_CONTROL_P_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.pos_I_gains = fruede_scaling_integral_pos(np.array([gain(f'POSITION_CONTROL_I_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)
        self.pos_D_gains = fruede_scaling_derivative_pos(np.array([gain(f'POSITION_CONTROL_D_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)

        #Sets the integral limits for the position controller
        self.pos_int_lim = fruede_scaling_integral_limit_pos(np.array([gain(f'MAX_POS_INTEGRAL_{axis}') for axis in ('FB', 'LR', 'Z')]), self.froude_scale)

        #----------- CURVATURE GAINS SECTION -------------
        #Obtains the P I and D gains for the position controller for the FB LR and Z axes
        #Saves the P I and D gains in their respective arrays to be efficiently accessed during control calculations
        self.curv_P_gains = fruede_scaling_proportional_curv(np.array([gain(f'CURVATURE_CONTROL_P')]), self.froude_scale)
        self.curv_I_gains = fruede_scaling_integral_curv(np.array([gain(f'CURVATURE_CONTROL_I')]), self.froude_scale)
        self.curv_D_gains = fruede_scaling_derivative_curv(np.array([gain(f'CURVATURE_CONTROL_D')]), self.froude_scale)

        #Sets the integral limits for the curvature controller
        self.curv_int_lim = fruede_scaling_integral_limit_curv(np.array([gain(f'MAX_CURVATURE_INTEGRAL')]), self.froude_scale)
        self.curv_max = fruede_scaling_curvature_limit(np.array(gain('MAX_CURVATURE')), self.froude_scale)

        #Turn cordination gains and limits
        self.turn_coord_speed = np.array(gain('TURN_COORD_SPEED'))
        self.max_turn_bank = np.array(gain('MAX_TURN_BANK'))
        self.turn_coord_yaw_p = np.array(gain('TURN_COORD_YAW_P'))
        self.turn_coord_beta_p = np.array(gain('TURN_COORD_BETA_P'))



        if self.froude_scale != 1.0:
            print("Froude scaled gains")

            print("Rate proportional gains: ", self.rate_P_gains)
            print("Rate integral gains: ", self.rate_I_gains)
            print("Rate derivative gains: ", self.rate_D_gains)
            print("Rate integral limits: ", self.rate_int_lim)
            print("Rate limits: ", np.rad2deg(self.rate_mins_rad), np.rad2deg(self.rate_maxs_rad))

            print("Angle proportional gains: ", self.angle_P_gains)
            print("Angle integral gains: ", self.angle_I_gains)
            print("Angle derivative gains: ", self.angle_D_gains)
            print("Angle integral limits: ", self.angle_int_lim)
            print("Angle limits: ", np.rad2deg(self.angle_mins_rad), np.rad2deg(self.angle_maxs_rad))


        
    #Stores the gain value in the gain_values dictionary and sets it as an attribute of the class instance
    def set_gain(self, name : str, value : float):      
        self.gain_values[name] = value
        setattr(self, name, value)

    #This will take in the user commands which at (-1 to 1) and scale them to the appropriate range based on the Min_array and Max_array
    #the user array is typically 4 values, a left/right, forward/backward, yaw, and throttle command, the Min_array and Max_array 
    #define the corresponding scaling limits for each command.
    def convert_user_input_to_scaled_commands(self, user_input : np.array, Min_array : np.array, Max_array : np.array):
        scaled_commands = np.zeros_like(user_input)
        for i in range(len(user_input)):
            if user_input[i] > 0:
                scaled_commands[i] = scale_float(0, 1, 0, Max_array[i],user_input[i])
            else:
                scaled_commands[i] = scale_float(-1, 0, -Min_array[i], 0, user_input[i])
        return scaled_commands



    # --------------------PID FUNCTIONS --------------------


    #Runs the PID controller for the angular rates (roll, pitch, yaw)
    #Outputs the desired moments (roll, pitch, yaw)
    def rate_PID(self, rate_sp : np.array, ang_rate : np.array):

        #Constrain the rate setpoint within the allowed limits
        rate_sp = constrain_array(rate_sp, self.rate_mins_rad, self.rate_maxs_rad)

        #calculate the error between the rate setpoint and the actual angular rate
        err = rate_sp - ang_rate

        #Adds the current error multiplied by the time step to the integral of the error
        self.rate_err_integral = self.rate_err_integral + np.multiply(err, self.rate_dt)

        #Constrains the integral terms to the specified limits
        for i, val in enumerate(self.rate_err_integral):
            self.rate_err_integral[i] = constrain_float(val, -self.rate_int_lim[i], self.rate_int_lim[i])

        #Runs a PI controller for the roll, pitch, and yaw rates, outputs the desired moments
        _des_moment = np.multiply(err, self.rate_P_gains) + np.multiply(self.rate_err_integral, self.rate_I_gains)

        #The PID output is a normalized torque, so convert it to the angular acceleration the mixer expects
        _des_moment = self.torque_to_ang_accel @ _des_moment

        #Returns the desired moments as a list (roll, pitch, yaw)
        return _des_moment.tolist()


    #Runs the PID controller for the angles (roll, pitch, yaw)
    #Outputs the desired angular rates (roll, pitch, yaw)
    def angle_PID(self, angle_sp : np.array, att : np.array, ang_rate : np.array, roll_limit : float = None):

        #Constrain the angle setpoint within the allowed limits (roll_limit, if given, widens the roll limit,
        #e.g. for a banked turn the NMPC has planned)
        angle_mins, angle_maxs = self.angle_mins_rad, self.angle_maxs_rad
        if roll_limit is not None:
            angle_mins = np.array([max(angle_mins[0], roll_limit), angle_mins[1]])
            angle_maxs = np.array([max(angle_maxs[0], roll_limit), angle_maxs[1]])
        angle_sp = constrain_array(angle_sp, angle_mins, angle_maxs)

        #Convert the quaternion attitude to a rotation matrix
        rotation_matrix = quaternion_to_rotation_matrix(att)

        #Convert the rotation matrix to Euler angles, and calculate the error with respect to the angle setpoint
        err = angle_sp - rotation_matrix_to_euler(rotation_matrix)

        #Adds the current error multiplied by the time step to the integral of the error
        self.angle_err_integral = self.angle_err_integral + np.multiply(err, self.angle_dt)

        #Constrains the integral terms to the specified limits
        for i, val in enumerate(self.angle_err_integral):
            self.angle_err_integral[i] = constrain_float(val, -self.angle_int_lim[i], self.angle_int_lim[i])

        #Runs a PID controller for the angles, outputs the desired angular rates (roll, pitch, yaw)
        _des_rate = np.multiply(err, self.angle_P_gains) + \
            np.multiply(self.angle_err_integral, self.angle_I_gains) - \
            np.multiply(ang_rate, self.angle_D_gains)

        #Returns the desired angular rates as a list (roll, pitch, yaw)
        return _des_rate.tolist()


    #Runs the PID controller for the accelerations (x, y, z)
    #Outputs the desired angles (-pitch, roll, yaw)
    def accel_PID(self, accel_sp : np.array, accel : np.array):

        #Constrain the acceleration setpoint within the allowed limits
        accel_sp = constrain_array(accel_sp, self.accel_mins, self.accel_maxs)

        #Calculate the error between the acceleration setpoint and the current acceleration
        err = accel_sp - accel

        #Adds the current error multiplied by the time step to the integral of the error
        self.accel_err_integral = self.accel_err_integral + np.multiply(err, self.accel_dt)

        #Constrains the integral terms to the specified limits
        for i, val in enumerate(self.accel_err_integral):
            self.accel_err_integral[i] = constrain_float(val, -self.accel_int_lim[i], self.accel_int_lim[i])

        #Runs a PI controller for the accelerations, outputs the desired angles  
        #REMEMBER OUTPUT WILL BE: (-pitch, roll, yaw) because of how these angles effect the xyz accelerations
        _des_angle = np.multiply(err, self.accel_P_gains) + \
            np.multiply(self.accel_err_integral, self.accel_I_gains)

        #Returns the desired angles as a list (-pitch, roll, yaw)
        return _des_angle.tolist()

    def accel_to_angle_conversion(self, accel_sp : np.array, gravity_vec : np.array):
    
            #Constrain the acceleration setpoint within the allowed limits
            accel_sp = constrain_array(accel_sp, self.accel_mins, self.accel_maxs)

            gravity = np.linalg.norm(gravity_vec)

            #Calculate roll and pitch angles from the acceleration setpoint
            roll = np.arctan2(accel_sp[1], gravity)
            pitch = np.arctan2(accel_sp[0], gravity)

            _des_angle = np.array([pitch, roll, 0.0])
    
            #Returns the desired angles as a list (-pitch, roll)
            return _des_angle.tolist()


    #Runs the PID controller for the velocities (x, y, z)
    #Outputs the desired accelerations (x, y, z)
    def velocity_PID(self, vel_sp : np.array, vel : np.array, accel : np.array):

        #Constrain the velocity setpoint within the allowed limits
        vel_sp = constrain_array(vel_sp, self.vel_mins, self.vel_maxs)

        #Calculate the error between the velocity setpoint and the current velocity
        err = vel_sp - vel

        #Adds the current error multiplied by the time step to the integral of the error
        self.vel_err_integral = self.vel_err_integral + np.multiply(err, self.vel_dt)

        #Constrains the integral terms to the specified limits
        for i, val in enumerate(self.vel_err_integral):
            self.vel_err_integral[i] = constrain_float(val, -self.vel_int_lim[i], self.vel_int_lim[i])

        #Runs a PID controller for the velocities, outputs the desired accelerations (x, y, z)
        _des_accel = np.multiply(err, self.vel_P_gains) + \
            np.multiply(self.vel_err_integral, self.vel_I_gains) - \
            np.multiply(accel, self.vel_D_gains)

        #Returns the desired accelerations as a list (x, y, z)
        return _des_accel.tolist()


    #Runs the PID controller for the positions (x, y, z)
    #Outputs the desired velocities (x, y, z)
    def position_PID(self, pos_sp : np.array, pos : np.array, vel : np.array):

        #Calculate the position error
        err = pos_sp - pos

        #Update the integral of the position error
        self.pos_err_integral = self.pos_err_integral + np.multiply(err, self.pos_dt)

        #Constrain the integral terms to the specified limits
        for i, val in enumerate(self.pos_err_integral):
            self.pos_err_integral[i] = constrain_float(val, -self.pos_int_lim[i], self.pos_int_lim[i])

        #Runs a PID controller for the positions, outputs the desired velocities (x, y, z)
        _des_vel = np.multiply(err, self.pos_P_gains) + \
            np.multiply(self.pos_err_integral, self.pos_I_gains) - \
            np.multiply(vel, self.pos_D_gains)

        #Returns the desired velocities as a list (x, y, z)
        return _des_vel.tolist()



    
    # --------------------CONTROLLER FUNCTIONS --------------------



    #This will actually run the rate controller, and do all of the user input conversions
    #PID output conversions, and any other necessary processing for the rate controller
    def run_rate_controller(self, user_input : list, vehicle_state : np.array):
        #User input : [roll_rate_cmd (-1 to 1), pitch_rate_cmd (-1 to 1), yaw_rate_cmd (-1 to 1), throttle_cmd (-1 to 1)]
        #vehicle_state : 13 elements
            #Position (0:3) NED
            #Quaternion (3:7)
            #Velocity (7:10) Body
            #Angular rates (10:13) Body

        #A rate controller will allow the user to controll the roll pitch and yaw rates directly
        #aswell was the body upward acceleration

        #Invert the forward/backward user input to match the expected control convention
        user_input[1] = -user_input[1]
        
        #Creates the Max and min arrays for the user input scaling
        #Min and max for: [Roll rate, Pitch rate, Yaw rate, up acceleration]
        Max_array = np.array([self.rate_maxs_rad[0], self.rate_maxs_rad[1], self.rate_maxs_rad[2], self.accel_mins[2]])
        Min_array = np.array([self.rate_mins_rad[0], self.rate_mins_rad[1], self.rate_mins_rad[2], self.accel_maxs[2]])
        
        #Convert the user input to scaled commands based on the min and max arrays
        #Output will be [roll_rate_cmd, pitch_rate_cmd, yaw_rate_cmd, up_accel_cmd]
        scaled_inputs = self.convert_user_input_to_scaled_commands(user_input, Min_array, Max_array)
        
        #Separates the scaled inputs into rate setpoints and desired vertical acceleration
        rate_sp = scaled_inputs[:3]
        des_z_accel = scaled_inputs[3]

        #Extract the current angular rates from the vehicle state for the rate controller calculations
        current_ang_rate = vehicle_state[10:13]


        #Runs the actual Rate PID controller to take the desired rate setpoints and compute the required moments
        des_moment = self.rate_PID(rate_sp, current_ang_rate)

        #Return the computed moments and desired upward acceleration
        return des_moment, des_z_accel


    

    #This will actually run the angle controller, and will do any of the necessary conversions from user input 
    #and cascade control from angles to rates and then to moments
    def run_angle_controller(self, user_input : list, vehicle_state : np.array, vehicle_state_dot : np.array):
        #User input : [roll_cmd (-1 to 1), pitch_cmd (-1 to 1), yaw_rate_cmd (-1 to 1), des_vert_vel_cmd (-1 to 1)]
        #vehicle_state : 13 elements
                    #Position (0:3) NED
                    #Quaternion (3:7)
                    #Velocity (7:10) Body
                    #Angular rates (10:13) Body

        #An angle controller will allow the user to command a desired roll and pitch angle. The user will also command a desired yaw rate
        #The user will also be able to command a desired GLOBAL vertical velocity (Meaning in the inertial frame, not body frame)

        #Invert the forward/backward user input to match the expected control convention
        user_input[1] = -user_input[1]

        #Create the min and max arrays for scaling the user input to desired commands
        #The order is  [roll_angle, pitch_angle, yaw_rate, vertical_velocity]
        Max_array = np.array([self.angle_maxs_rad[0], self.angle_maxs_rad[1], self.rate_maxs_rad[2], self.vel_mins[2]])
        Min_array = np.array([self.angle_mins_rad[0], self.angle_mins_rad[1], self.rate_mins_rad[2], self.vel_maxs[2]])


        #Convert the user input to scaled commands based on the min and max arrays
        scaled_inputs = self.convert_user_input_to_scaled_commands(user_input, Min_array, Max_array)

        #Separates out the scaled inputs into angle setpoints, yaw rate setpoint, and vertical velocity setpoint
        angle_sp = scaled_inputs[:2]
        yaw_rate_sp = scaled_inputs[2]
        vert_vel_sp = scaled_inputs[3]


        #Extract the current body and global states for control calculations
        current_body_vel = vehicle_state[7:10]
        current_quaternion = vehicle_state[3:7]
        current_ang_rate = vehicle_state[10:13]
        #Compute the current body acceleration by adding the Coriolis term to the derivative of the body velocity
        current_body_accel = (
                    vehicle_state_dot[7:10]
                    + np.cross(current_ang_rate, current_body_vel)
                )

        #Creates the body to global rotation matrix from the current quaternion
        rotation_matrix_body_to_global = Rot.from_quat(current_quaternion).as_matrix()

        #Converts the current body velocity and acceleration to the global frame
        current_global_vel = (rotation_matrix_body_to_global @ current_body_vel)
        current_global_accel = (rotation_matrix_body_to_global @ current_body_accel)


        #Runs the angle PID controller to get the desired angular rates for roll and pitch based on the angle setpoints and current state
        des_rates = self.angle_PID(np.array([angle_sp[0], angle_sp[1], 0]), current_quaternion, current_ang_rate)

        #The desired rates are then combined with the desired yaw rate to form the full desired angular rate vector
        des_rates = np.array([des_rates[0], des_rates[1], yaw_rate_sp])

        #Runs the rate PID controller to get the desired moments based on the desired and current angular rates
        des_moment = self.rate_PID(des_rates, current_ang_rate)


        #Runs the velocitty PID with only the vertical velocity as a setpoint, outputs the desired global acceleration in the z direction
        des_global_accel = self.velocity_PID(np.array([0,0,vert_vel_sp]), current_global_vel, current_global_accel)
        des_z_global_accel = des_global_accel[2]

        #Converts the desired global z acceleration to the body frame and extracts the z component
        des_z_body_accel = (rotation_matrix_body_to_global.T @ np.array([0, 0, des_z_global_accel]))[2]


        #Return the computed moments and desired upward acceleration
        return des_moment, des_z_body_accel


    #This will run the velocity controller, and will deal with converting user inputs to scaled commands 
    #and performing any cascade of control necessary to convert user inputs to desired moments and accelerations
    def run_velocity_controller(self, user_input : list, vehicle_state : np.array, vehicle_state_dot : np.array):
        #User input : [forward_vel_cmd (-1 to 1), sideway_vel_cmd (-1 to 1), yaw_rate_cmd (-1 to 1), des_vert_vel_cmd (-1 to 1)]
        #vehicle_state : 13 elements
                    #Position (0:3) NED
                    #Quaternion (3:7)
                    #Velocity (7:10) Body
                    #Angular rates (10:13) Body

        #A velocity controller will allow the user to give a desired body frame left right and forward backward velocity, 
        #The user will also command a desired yaw rate, and a desired global vertical velocity


        #Create the min and max arrays for scaling the user input to desired commands
        #The order is  [left_right_vel, forward_backward_vel, yaw_rate, vertical_velocity]
        Max_array = np.array([self.vel_maxs[0], self.vel_maxs[1], self.rate_maxs_rad[2], self.vel_mins[2]])
        Min_array = np.array([self.vel_mins[0], self.vel_mins[1], self.rate_mins_rad[2], self.vel_maxs[2]])

        #Convert the user input to scaled commands within the specified min and max ranges
        scaled_inputs = self.convert_user_input_to_scaled_commands(user_input, Min_array, Max_array)

        #Extracts the scaled velocity commands and Rearanges the inputs to be forward backwards then right left in the body frame
        vel_sp = np.array([scaled_inputs[1], scaled_inputs[0]])

        #Extract the desired yaw rate and vertical velocity commands from the scaled inputs
        yaw_rate_sp = scaled_inputs[2]
        vert_vel_sp = scaled_inputs[3]

        #Extract the current body velocity, quaternion, and angular rates from the vehicle state
        current_body_vel = vehicle_state[7:10]
        current_quaternion = vehicle_state[3:7]
        current_ang_rate = vehicle_state[10:13]
        #Compute the current body acceleration by adding the Coriolis term to the derivative of the body velocity
        current_body_accel = (
            vehicle_state_dot[7:10]
            + np.cross(current_ang_rate, current_body_vel)
        )

        #Compute the rotation matrix from body frame to global frame using the current quaternion
        rotation_matrix_body_to_global = Rot.from_quat(current_quaternion).as_matrix()

        #Transform the current body velocity and acceleration to the global frame
        current_global_vel = (rotation_matrix_body_to_global @ current_body_vel)
        current_global_accel = (rotation_matrix_body_to_global @ current_body_accel)

        #Extract the yaw angle from the current quaternion and 
        #compute the corresponding 2D rotation matrix in the horizontal plane
        yaw = Rot.from_quat(current_quaternion).as_euler('xyz')[2]
        yaw_rotation_matrix_body_to_global = np.array([
            [np.cos(yaw), -np.sin(yaw)],
            [np.sin(yaw), np.cos(yaw)]
        ])

        #Compute the desired global velocity in the horizontal plane using the yaw rotation matrix
        #This ensures that the desired global velocity is aligned with the current yaw orientation of the vehicle
        #And none of the desired horizontal velocity is affected by the current roll and pitch of the vehicle
        des_global_vel_x_y = yaw_rotation_matrix_body_to_global @ np.array([vel_sp[0], vel_sp[1]])

        #Creates the desired velocity vector in the global frame
        des_vel = np.array([des_global_vel_x_y[0], des_global_vel_x_y[1], vert_vel_sp])

        #Compute the desired global acceleration using the velocity PID controller
        des_global_accel = self.velocity_PID(des_vel, current_global_vel, current_global_accel)

        #Transform the desired global acceleration to the body frame 
        #and extract the desired vertical acceleration component
        des_body_accel = rotation_matrix_body_to_global.T @ des_global_accel
        des_z_body_accel = des_body_accel[2]


        #Compute the desired roll and pitch angles using the acceleration PID controller
        des_angle = self.accel_to_angle_conversion(np.array([des_body_accel[0], des_body_accel[1],0]), self.gravity_vec)
        #Extract the desired roll and pitch angles from the computed desired angles
        #Pitch effects the forward/backward tilt of the vehicle
        #Roll effects the side-to-side tilt of the vehicle
        des_roll = des_angle[1]
        des_pitch = -des_angle[0]

        #Compute the desired angular rates using the angle PID controller
        des_rates = self.angle_PID(np.array([des_roll, des_pitch, 0]), current_quaternion, current_ang_rate)

        #Compute the desired moments using the rate PID controller
        des_moment = self.rate_PID(np.array([des_rates[0], des_rates[1], yaw_rate_sp]), current_ang_rate)


        #Return the computed desired moments and desired vertical body acceleration
        return des_moment, des_z_body_accel

    def run_position_hold_velocity_controller(self, user_input : list, vehicle_state : np.array, vehicle_state_dot : np.array):

        #User input : [forward_vel_cmd (-1 to 1), sideway_vel_cmd (-1 to 1), yaw_rate_cmd (-1 to 1), des_vert_vel_cmd (-1 to 1)]
        #vehicle_state : 13 elements
                    #Position (0:3) NED
                    #Quaternion (3:7)
                    #Velocity (7:10) Body
                    #Angular rates (10:13) Body


        #The "position controller" is really just a veloicty controller where the controller keeps track of where you are, and will hold your
        #position when the velocity commands are zero.
        #The user provides desired body left-right and forward-backward velocities, as well as desired yaw rate and global vertical velocity

        #Convert user input to scaled commands based on min and max limits
        #The order is  [left_right_vel, forward_backward_vel, yaw_rate, vertical_velocity]
        Max_array = np.array([self.vel_maxs[0], self.vel_maxs[1], self.rate_maxs_rad[2], self.vel_mins[2]])
        Min_array = np.array([self.vel_mins[0], self.vel_mins[1], self.rate_mins_rad[2], self.vel_maxs[2]])

        #Convert the user input to scaled commands within the specified min and max limits
        scaled_inputs = self.convert_user_input_to_scaled_commands(user_input, Min_array, Max_array)


        #Extracts the scaled velocity commands and Rearanges the inputs to be forward backwards then right left in the body frame
        vel_sp = np.array([scaled_inputs[1], scaled_inputs[0]])

        #Extract the desired yaw rate and vertical velocity commands from the scaled inputs
        yaw_rate_sp = scaled_inputs[2]
        vert_vel_sp = scaled_inputs[3]

        #Extracts the current position, body velocity, quaternion, and angular rates from the vehicle state
        current_global_pos = vehicle_state[0:3]
        current_body_vel = vehicle_state[7:10]
        current_quaternion = vehicle_state[3:7]
        current_ang_rate = vehicle_state[10:13]
        #Compute the current body acceleration by adding the Coriolis term to the derivative of the body velocity
        current_body_accel = (
            vehicle_state_dot[7:10]
            + np.cross(current_ang_rate, current_body_vel)
        )

        #Compute the rotation matrix from body frame to global frame using the current quaternion
        rotation_matrix_body_to_global = Rot.from_quat(current_quaternion).as_matrix()

        #Transform the current body velocity and acceleration to the global frame
        current_global_vel = (rotation_matrix_body_to_global @ current_body_vel)
        current_global_accel = (rotation_matrix_body_to_global @ current_body_accel)


        #Extract the yaw angle from the current quaternion and 
        #compute the corresponding 2D rotation matrix in the horizontal plane
        yaw = Rot.from_quat(current_quaternion).as_euler('xyz')[2]
        yaw_rotation_matrix_body_to_global = np.array([
            [np.cos(yaw), -np.sin(yaw)],
            [np.sin(yaw), np.cos(yaw)]
        ])

        #Compute the desired global velocity in the horizontal plane using the yaw rotation matrix
        #This ensures that the desired global velocity is aligned with the current yaw orientation of the vehicle
        #And none of the desired horizontal velocity is affected by the current roll and pitch of the vehicle
#        des_global_vel_x_y = yaw_rotation_matrix_body_to_global @ np.array([vel_sp[0], vel_sp[1]])

        #Horizontal speed of the reference velocity
        ref_speed = np.linalg.norm(self.des_global_vel[0:2])

        #Forward speed of the reference velocity along the desired course (equal to the current yaw outside the coordinated turn)
        ref_fwd_speed = np.cos(self.des_course) * self.des_global_vel[0] + np.sin(self.des_course) * self.des_global_vel[1]

        if ref_fwd_speed > self.turn_coord_speed:
            #Coordinated turn: the yaw stick commands the turn rate of the flight path, limited by the max bank angle
            max_turn_rate = self.g * np.tan(np.deg2rad(self.max_turn_bank)) / ref_speed
            turn_rate_cmd = constrain_float(yaw_rate_sp, -max_turn_rate, max_turn_rate)

            #Limits how fast the turn rate can change so the bank rolls in smoothly (same jerk limit)
            max_turn_rate_change = self.MAX_REF_JERK / ref_speed * self.pos_dt
            self.des_turn_rate = self.des_turn_rate + constrain_float(turn_rate_cmd - self.des_turn_rate, -max_turn_rate_change, max_turn_rate_change)

            #Moves the desired course by integrating the turn rate
            self.des_course = self.des_course + self.des_turn_rate * self.pos_dt

            #Yaw follows the desired course so the nose points along the flight path
#            course_err = np.arctan2(np.sin(self.des_course - yaw), np.cos(self.des_course - yaw))
#            yaw_rate_sp = self.des_turn_rate + self.turn_coord_yaw_p * course_err
            #Yaw follows the desired course so the nose points along the flight path
            course_err = np.arctan2(np.sin(self.des_course - yaw), np.cos(self.des_course - yaw))

            #Sideslip from the current horizontal velocity in the heading frame (angle between the nose and the flight path)
            heading_vel = yaw_rotation_matrix_body_to_global.T @ current_global_vel[0:2]
            beta = np.arctan2(heading_vel[1], heading_vel[0])

            #Yaw follows the desired course and turns the nose into the flight path to cancel sideslip
            yaw_rate_sp = self.des_turn_rate + self.turn_coord_yaw_p * course_err + self.turn_coord_beta_p * beta
        else:
            #Below the coordinated turn speed the desired course follows the current yaw
            self.des_course = yaw
            self.des_turn_rate = 0.0

        #Rotates the stick velocity command by the desired course (equal to the current yaw below the coordinated turn speed)
        course_rotation_matrix = np.array([
            [np.cos(self.des_course), -np.sin(self.des_course)],
            [np.sin(self.des_course), np.cos(self.des_course)]
        ])
        des_global_vel_x_y = course_rotation_matrix @ np.array([vel_sp[0], vel_sp[1]])

        #Combines the x,y,z components of the desired global velocity into a single vector
        des_global_vel = np.array([des_global_vel_x_y[0], des_global_vel_x_y[1], vert_vel_sp])

        #Desired reference acceleration, pushes the desired global velocity toward the stick command, limited by the max reference acceleration
        accel_target = (des_global_vel - self.des_global_vel) * self.MAX_REF_JERK / self.MAX_REF_ACCEL
        if np.linalg.norm(accel_target) > self.MAX_REF_ACCEL:
            accel_target = accel_target * self.MAX_REF_ACCEL / np.linalg.norm(accel_target)

        #Limits how fast the reference acceleration can change (jerk limit) so the tilt changes smoothly
        accel_change = accel_target - self.des_ref_accel
        max_accel_change = self.MAX_REF_JERK * self.pos_dt
        if np.linalg.norm(accel_change) > max_accel_change:
            accel_change = accel_change * max_accel_change / np.linalg.norm(accel_change)
        self.des_ref_accel = self.des_ref_accel + accel_change

        #Moves the desired global velocity by integrating the reference acceleration
        self.des_global_vel = self.des_global_vel + self.des_ref_accel * self.pos_dt

        #Turns the desired global velocity with the turn rate
        turn_angle = self.des_turn_rate * self.pos_dt
        turn_rotation_matrix = np.array([
            [np.cos(turn_angle), -np.sin(turn_angle)],
            [np.sin(turn_angle), np.cos(turn_angle)]
        ])
        self.des_global_vel[0:2] = turn_rotation_matrix @ self.des_global_vel[0:2]

        #Acceleration of the desired global velocity, used as a feedforward in the velocity controller
#        des_ref_accel = self.des_ref_accel

        #Acceleration of the desired global velocity (speed change plus centripetal from turning), used as a feedforward in the velocity controller
        des_ref_accel = self.des_ref_accel + self.des_turn_rate * np.array([-self.des_global_vel[1], self.des_global_vel[0], 0.0])

        #Moves the desired global position by integrating the desired global velocity
        self.des_global_pos = self.des_global_pos + self.des_global_vel * self.pos_dt

        #Compute the desired global velocity using the position PID controller, with the desired global velocity as a feedforward
        des_global_vel = self.des_global_vel + np.array(self.position_PID(self.des_global_pos, current_global_pos, current_global_vel))

        #Compute the desired global acceleration using the velocity PID controller, with the reference acceleration as a feedforward
        des_global_accel = des_ref_accel + np.array(self.velocity_PID(des_global_vel, current_global_vel, current_global_accel))


        #Transform the desired global acceleration to the body frame and extract the z-component
        des_body_accel = rotation_matrix_body_to_global.T @ des_global_accel
        des_z_body_accel = des_body_accel[2]

        #Rotate the desired global horizontal acceleration into the heading frame (yaw only)
        des_heading_accel = yaw_rotation_matrix_body_to_global.T @ des_global_accel[0:2]

        #Compute the desired roll and pitch angles using the acceleration PID controller
        des_angle = self.accel_to_angle_conversion(np.array([des_heading_accel[0], des_heading_accel[1],0]), self.gravity_vec)
        #Extract the desired roll and pitch angles from the computed desired angles
        #Pitch effects the forward/backward tilt of the vehicle
        #Roll effects the side-to-side tilt of the vehicle
        des_roll = des_angle[1]
        des_pitch = -des_angle[0]

        #Compute the desired angular rates using the angle PID controller
        des_rates = self.angle_PID(np.array([des_roll, des_pitch, 0]), current_quaternion, current_ang_rate)

        #Compute the desired moments using the rate PID controller
        des_moment = self.rate_PID(np.array([des_rates[0], des_rates[1], yaw_rate_sp]), current_ang_rate)


        #Return the computed desired moments and the desired z-component of the body acceleration
        return des_moment, des_z_body_accel

    


    #This will run the nonlinear MPC (NMPC) controller. The user commands body velocities, yaw rate and vertical velocity
    #the same way as the position controller. The NMPC tracks the commanded velocity while the sticks are active and holds
    #position once they are released and the vehicle has stopped. Unlike the other modes it plans the roll and pitch
    #setpoints, yaw rate and thrust directly over a 2 second horizon with a model that includes the wing, so it can trade
    #thrust direction against wing lift, keep the wing below stall, and fly coordinated turns at speed (the yaw stick is
    #followed in hover; at speed a sideslip penalty keeps the nose pointed along the velocity).
    def run_turn_cordination_nmpc_controller(self, user_input : list, vehicle_state : np.array, vehicle_state_dot : np.array):

        #User input : [left_right_vel_cmd (-1 to 1), forward_backward_vel_cmd (-1 to 1), yaw_rate_cmd (-1 to 1), des_vert_vel_cmd (-1 to 1)]
        #vehicle_state : 13 elements
                    #Position (0:3) NED
                    #Quaternion (3:7)
                    #Velocity (7:10) Body
                    #Angular rates (10:13) Body

        g = np.linalg.norm(self.gravity_vec)
        nmpc_model = self.nmpc.model

        #Scales the user input the same way as the position controller
        #The order is  [left_right_vel, forward_backward_vel, yaw_rate, vertical_velocity]
        Max_array = np.array([self.vel_maxs[0], self.vel_maxs[1], self.rate_maxs_rad[2], self.vel_mins[2]])
        Min_array = np.array([self.vel_mins[0], self.vel_mins[1], self.rate_mins_rad[2], self.vel_maxs[2]])
        scaled_inputs = self.convert_user_input_to_scaled_commands(user_input, Min_array, Max_array)

        #Extracts the body velocity commands (forward, right), yaw rate and vertical velocity commands
        vel_sp = np.array([scaled_inputs[1], scaled_inputs[0]])
        yaw_rate_sp = scaled_inputs[2]
        vert_vel_sp = scaled_inputs[3]

        #Extracts the current position, body velocity, quaternion, and angular rates from the vehicle state
        current_global_pos = vehicle_state[0:3]
        current_body_vel = vehicle_state[7:10]
        current_quaternion = vehicle_state[3:7]
        current_ang_rate = vehicle_state[10:13]
        #Compute the current body acceleration by adding the Coriolis term to the derivative of the body velocity
        current_body_accel = (
            vehicle_state_dot[7:10]
            + np.cross(current_ang_rate, current_body_vel)
        )

        #Transform the current body velocity and acceleration to the global frame
        rotation_matrix_body_to_global = Rot.from_quat(current_quaternion).as_matrix()
        current_global_vel = rotation_matrix_body_to_global @ current_body_vel
        current_global_accel = rotation_matrix_body_to_global @ current_body_accel

        #Roll, pitch, yaw (3-2-1), the same convention as the NMPC model, and their rates from the body rates
        roll, pitch, yaw = Rot.from_quat(current_quaternion).as_euler('xyz')
        p_rate, q_rate, r_rate = current_ang_rate
        roll_dot = p_rate + (q_rate * np.sin(roll) + r_rate * np.cos(roll)) * np.tan(pitch)
        pitch_dot = q_rate * np.cos(roll) - r_rate * np.sin(roll)
        yaw_dot = (q_rate * np.sin(roll) + r_rate * np.cos(roll)) / np.cos(pitch)

        #Current total rotor thrust along the body -z axis (the rotor speeds set by the last motor mixing)
        current_thrust = -np.sum(self.vehicle_object.rotor_thrusts, axis=0)[2]

        #NMPC state: [position (NED), velocity (NED), roll, pitch, yaw, thrust, roll rate, pitch rate, yaw rate]
        current_nmpc_state = np.concatenate([current_global_pos, current_global_vel,
                                             [roll, pitch, yaw, current_thrust, roll_dot, pitch_dot, yaw_dot]])

        #Lateral stick blends from "slide sideways" in hover to "turn" at speed, with the same speed gate the NMPC uses
        #for its sideslip penalty. At speed the nose follows the velocity (coordinated flight), so a sideways velocity
        #relative to the nose would just keep moving away as the vehicle yaws; a turn rate gives the NMPC a reference
        #it can see coming over its horizon. The turn rate is limited by the yaw rate limit and by the load the rotors
        #and the wing can carry at the current speed (see __init__): available load factor -> bank -> g * tan(bank) / V
        current_horizontal_speed = np.linalg.norm(current_global_vel[0:2])
        turn_blend = current_horizontal_speed**2 / (current_horizontal_speed**2 + self.nmpc.V_beta**2)
        wing_lift_max = 0.5 * nmpc_model.rho * current_horizontal_speed**2 * nmpc_model.S * self.nmpc_CL_turn
        n_available = min(self.nmpc_n_rotor + wing_lift_max / (nmpc_model.m * g), self.nmpc.n_max)
        turn_bank = min(np.arccos(1 / n_available), self.nmpc_turn_margin * self.nmpc_turn_bank_max)
        max_turn_rate = min(self.rate_maxs_rad[2], self.rate_mins_rad[2],
                            g * np.tan(turn_bank) / max(current_horizontal_speed, 1.0))
        des_turn_rate = turn_blend * np.clip(user_input[0], -1.0, 1.0) * max_turn_rate
        vel_sp = np.array([vel_sp[0], (1 - turn_blend) * vel_sp[1]])

        #Rolls into and out of the turn gradually: the bank the commanded turn rate needs (atan(V * turn rate / g))
        #changes by at most nmpc_turn_bank_rate per second. Stepping straight to a steep bank (or back to level)
        #changes the thrust needed faster than the NMPC's one-iteration-per-step solve keeps up with, and the
        #vehicle loses or gains a few meters of altitude.
        #When all horizontal sticks are released the vehicle is stopping, not flying on, so the turn ends at once
        #(as before); ramping it out there would keep the vehicle turning, i.e. yawing, while it brakes
        horizontal_sticks_released = abs(user_input[0]) < 1e-3 and abs(user_input[1]) < 1e-3
        if not horizontal_sticks_released:
            V_turn = max(current_horizontal_speed, 1.0)
            bank_cmd = np.arctan(V_turn * des_turn_rate / g)
            bank_prev = np.arctan(V_turn * self.nmpc_turn_rate_cmd / g)
            max_bank_step = self.nmpc_turn_bank_rate * self.pos_dt
            bank_cmd = bank_prev + np.clip(bank_cmd - bank_prev, -max_bank_step, max_bank_step)
            des_turn_rate = g * np.tan(bank_cmd) / V_turn
        self.nmpc_turn_rate_cmd = des_turn_rate

        #Roll limit for this step: the bank the commanded turn needs, plus the same 20% margin, never below the
        #gain file's roll limit or above turn_bank_max. It opens immediately, but closes no faster than the vehicle
        #can roll out (and never below its current bank), so releasing the stick doesn't snap the limit under the
        #bank the NMPC is flying and throw away its plan
        des_turn_bank = np.arctan(current_horizontal_speed * abs(des_turn_rate) / g)
        roll_limit_target = float(np.clip(des_turn_bank / self.nmpc_turn_margin,
                                          min(self.angle_maxs_rad[0], self.angle_mins_rad[0]), self.nmpc_turn_bank_max))
        if self.nmpc_roll_limit is not None and roll_limit_target < self.nmpc_roll_limit:
            roll_out_rate = 0.5 * min(self.rate_maxs_rad[0], self.rate_mins_rad[0])
            roll_limit_target = max(roll_limit_target, self.nmpc_roll_limit - roll_out_rate * self.pos_dt,
                                    min(abs(roll), self.nmpc_turn_bank_max))
        self.nmpc_roll_limit = roll_limit_target
        nmpc_roll_limit = roll_limit_target

        #Rotates the commanded body velocity into the global frame using only the yaw angle, and caps the horizontal
        #speed command so a diagonal stick doesn't ask for ~1.4x the speed limit
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        des_global_vel_x_y = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]]) @ vel_sp
        horizontal_speed_cmd = np.linalg.norm(des_global_vel_x_y)
        if horizontal_speed_cmd > self.nmpc_v_xy_max:
            des_global_vel_x_y = des_global_vel_x_y * self.nmpc_v_xy_max / horizontal_speed_cmd
        des_global_vel = np.array([des_global_vel_x_y[0], des_global_vel_x_y[1], vert_vel_sp])

        #Position setpoint logic, done separately for the horizontal plane and the vertical axis:
        #  - While the user commands a velocity, and while the vehicle brakes after the stick is released, the setpoint
        #    follows the vehicle, so the NMPC tracks the commanded velocity instead of chasing a point that ran ahead
        #  - Once braking is done (speed below 0.3 m/s) the setpoint locks and the NMPC holds it. It stays locked if the
        #    vehicle is pushed off it (e.g. it sinks while pitching forward), so the NMPC brings it back
        if self.nmpc_pos_sp is None:
            self.nmpc_pos_sp = np.array(current_global_pos, dtype=float)
        stick_active = np.array([np.linalg.norm(des_global_vel[0:2]) > 1e-3, abs(des_global_vel[2]) > 1e-3])
        speed = np.array([np.linalg.norm(current_global_vel[0:2]), abs(current_global_vel[2])])
        self.nmpc_braking = (self.nmpc_braking | stick_active) & (stick_active | (speed > 0.3))
        follow = stick_active | self.nmpc_braking
        if follow[0]:
            self.nmpc_pos_sp[0:2] = current_global_pos[0:2]
        if follow[1]:
            self.nmpc_pos_sp[2] = current_global_pos[2]

        #Reference over the NMPC horizon: the setpoint moving at the commanded velocity, with the horizontal velocity
        #rotating at the commanded turn rate (positions are the integral of the rotating velocity)
        horizon_times = np.arange(self.nmpc.N + 1) * self.nmpc.dt
        turn_angles = des_turn_rate * horizon_times
        ref_vel = np.vstack([np.cos(turn_angles) * des_global_vel[0] - np.sin(turn_angles) * des_global_vel[1],
                             np.sin(turn_angles) * des_global_vel[0] + np.cos(turn_angles) * des_global_vel[1],
                             np.full(self.nmpc.N + 1, des_global_vel[2])])
        ref_pos = self.nmpc_pos_sp[:, None] + np.hstack([np.zeros((3, 1)),
                                                         np.cumsum(0.5 * (ref_vel[:, 1:] + ref_vel[:, :-1]) * self.nmpc.dt, axis=1)])
        reference = np.vstack([ref_pos, ref_vel])

        #Disturbance estimate (offset-free MPC): measured acceleration minus what the NMPC model predicts for the
        #current state, low-pass filtered with a 0.5 second time constant. This is the acceleration the model is missing
        model_accel = nmpc_model.f(current_nmpc_state[:, None], self.nmpc_u_prev[:, None], np.zeros(3))[0][3:6, 0]
        self.nmpc_d_hat = self.nmpc_d_hat + (self.pos_dt / 0.5) * (current_global_accel - model_accel - self.nmpc_d_hat)

        #Moves the last plan forward by one control step (warm start), then solves the NMPC
        self.nmpc.shift(self.pos_dt)
        #Coordinated flight (nose following the velocity) is only wanted while the pilot is flying forward, so the
        #NMPC's sideslip penalty fades with the COMMANDED horizontal speed. When the sticks are released the vehicle
        #brakes with its heading held instead of swinging the nose after a velocity that wanders as it slows down
        commanded_speed = np.linalg.norm(des_global_vel[0:2])
        beta_scale = commanded_speed**2 / (commanded_speed**2 + self.nmpc.V_beta**2)

        #Heading hold: when the pilot isn't yawing or turning, the NMPC holds the heading (weighted more as coordinated
        #flight fades out). Without it the NMPC turns the vehicle broadside while stopping, because the fuselage's
        #side drag makes a good airbrake. While the yaw stick is held the heading follows the vehicle; after it is
        #released it keeps following until the yaw rate has died out, so the vehicle doesn't snap back
        yaw_active = abs(yaw_rate_sp) > 1e-3
        turning = abs(des_turn_rate) > 1e-3
        if self.nmpc_psi_hold is None or yaw_active or turning:
            self.nmpc_psi_hold = yaw
            self.nmpc_yaw_settling = yaw_active
        elif self.nmpc_yaw_settling and abs(yaw_dot) > np.radians(3):
            self.nmpc_psi_hold = yaw
        else:
            self.nmpc_yaw_settling = False

        #The yaw rate the pilot asks for is the yaw stick plus the commanded turn rate
        nmpc_input = self.nmpc.solve(current_nmpc_state, reference, self.nmpc_u_prev, yaw_rate_sp + des_turn_rate,
                                     self.nmpc_d_hat, beta_scale, self.nmpc_psi_hold, nmpc_roll_limit)
        self.nmpc_u_prev = nmpc_input
        des_roll, des_pitch, des_yaw_rate, des_thrust = nmpc_input

        #The thrust command sets the body z acceleration relative to hover (+down), which is what the mixer expects
        des_z_body_accel = g - des_thrust / nmpc_model.m

        logging.debug('nmpc_controller pos_sp: %s input: %s d_hat: %s status: %s iters: %s',
                      str(self.nmpc_pos_sp.tolist()), str(nmpc_input.tolist()), str(self.nmpc_d_hat.tolist()),
                      self.nmpc.status, str(self.nmpc.iters))

        #Compute the desired angular rates using the angle PID controller (with the turn's roll limit)
        des_rates = self.angle_PID(np.array([des_roll, des_pitch, 0]), current_quaternion, current_ang_rate, nmpc_roll_limit)

        #Compute the desired moments using the rate PID controller, with the NMPC's yaw rate
        des_moment = self.rate_PID(np.array([des_rates[0], des_rates[1], des_yaw_rate]), current_ang_rate)

        #Return the computed desired moments and the desired z-component of the body acceleration
        return des_moment, des_z_body_accel

        

