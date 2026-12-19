# Advanced Air Mobility Vehicle Simulation
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
'''
File originally created: 4/10/2024
Authors: Jimmy Bennink

This file is used to test the bug seen by tilting or canting the rotors, 
resulting in reverse yaw reactions and uncontrollable spinning.
'''

'''NOTE: THE MIXER_MATRIX AND THE ROTOR_TO_BODY_DCMS FUNC IN THE VEHICLE CLASS 
ARE CHANGED FROM A CACHED_PROPERTY TO A PROPERTY SO THAT THEY CAN CHANGE WITH 
CHANGING CANT AND TILT ANGLES AFTER THE CLASS IS CREATED.'''

from src.Vehicle import Vehicle
import numpy as np

def linearize(vehicle : Vehicle, d_u : float) -> np.array:
    '''Function to calculate the linear B matrix from the vehicle EOMs about the 
    hover condition'''

    # Set magnitudes of deltas for each motor speed for linearization
    delta_u = np.ones(8) * d_u

    # Initialize linear B matrix
    B_lin = np.zeros([4, 8])

    # Initialize state (all zeros, except the scalar term in the quaternion = 1)
    x0 = vehicle.x

    # Initial motor speeds
    for i, rotor in enumerate(vehicle.rotors):
        vehicle.rotors[i].omega = vehicle.omega_hover

    # Populate linear B matrix using central differencing 
    for k in range(8):

        # Forward step
        for i, rotor in enumerate(vehicle.rotors):
            vehicle.rotors[i].omega = vehicle.omega_hover
        vehicle.rotors[k].omega = vehicle.omega_hover + delta_u[k]
        xdot_p1 = vehicle.EOMs(x0, 0)

        # Backward step
        vehicle.rotors[k].omega = vehicle.omega_hover -2 * delta_u[k]
        xdot_p2= vehicle.EOMs(x0, 0)

        # Limit to only W_dot, P_dot, Q_dot, R_dot
        xdot_p1 = np.array([xdot_p1[9], xdot_p1[10], xdot_p1[11], xdot_p1[12]])
        xdot_p2 = np.array([xdot_p2[9], xdot_p2[10], xdot_p2[11], xdot_p2[12]])
        
        # Populate linear matrix
        B_lin[:, k] = (xdot_p1 - xdot_p2) / (2*delta_u[k])

    # Reorder the linear matrix to match the mixer matrix
    return np.array([B_lin[1, :], B_lin[2, :], B_lin[3, :], B_lin[0, :]])

vehicle = Vehicle('junebug')

# Setting used to print numpy arrays with limited decimal places
np.set_printoptions(formatter={'float': lambda x: "{0:0.4f}".format(x)})

# ==============================================================================
#   Test mixer matrix with 15 deg tilt and 0 deg cant
# ==============================================================================
print('\n\n15 deg tilt and 0 deg cant:\n')

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 0.0
    vehicle.rotors[i].tilt_ang = 15.0

print(vehicle.mixer_matrix)
print()
print(linearize(vehicle, 68.0))

# ==============================================================================
#   Test mixer matrix with 0 deg tilt and 15 deg cant
# ==============================================================================
print('\n\n0 deg tilt and 15 deg cant:\n')

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 15.0
    vehicle.rotors[i].tilt_ang = 0.0

print(vehicle.mixer_matrix)
print()
print(linearize(vehicle, 68.0))

# ==============================================================================
#   Test mixer matrix with 15 deg tilt and 15 deg cant
# ==============================================================================
print('\n\n15 deg tilt and 15 deg cant:\n')

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 15.0
    vehicle.rotors[i].tilt_ang = 15.0

print(vehicle.mixer_matrix)
print()
print(linearize(vehicle, 68.0))
