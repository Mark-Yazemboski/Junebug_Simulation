# Advanced Air Mobility Vehicle Simulation
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
'''
File originally created: 4/8/2024
Authors: Jimmy Bennink

This file is used to test the rotor DCMs in the vehicle class. They are supposed 
to map each thrust to the body frame from their respective directions based on 
tilt and cant angles.
'''

'''NOTE: THE ROTOR_TO_BODY_DCMS FUNC IN THE VEHICLE CLASS IS CHANGED FROM A 
CACHED_PROPERTY TO A PROPERTY SO THAT IT CAN CHANGE WITH CHANGING CANT AND TILT
ANGLES AFTER THE CLASS IS CREATED.'''

from src.Vehicle import Vehicle
import numpy as np

vehicle = Vehicle('junebug')

# Setting used to print numpy arrays with limited decimal places
np.set_printoptions(formatter={'float': lambda x: "{0:0.4f}".format(x)})

# ==============================================================================
#   Test DCMs with no cant or tilt
# ==============================================================================
print('\nLevel rotor planes (should be 8 identity matrices):\n')

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 0.0
    vehicle.rotors[i].tilt_ang = 0.0

print(vehicle.rotor_to_body_DCMs)


# ==============================================================================
#   Test DCMs with 10 deg tilt
# ==============================================================================
print('\n\n10 deg tilt:\n')

'''This should be a rotation about the y axis for each rotor. The convention 
used in the vehicle class results in positive tilt and cant angles tilting each 
rotor away from the body.'''

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 0.0
    vehicle.rotors[i].tilt_ang = 10.0

print(vehicle.rotor_to_body_DCMs)
print('\nMixer matrix:')
print(vehicle.mixer_matrix)

# ==============================================================================
#   Test DCMs with 10 deg cant
# ==============================================================================
print('\n\n10 deg cant:\n')

'''This should be a rotation about the x axis for each rotor. The convention 
used in the vehicle class results in positive tilt and cant angles tilting each 
rotor away from the body.'''

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 10.0
    vehicle.rotors[i].tilt_ang = 0.0

print(vehicle.rotor_to_body_DCMs)
print('\nMixer matrix:')
print(vehicle.mixer_matrix)

# ==============================================================================
#   Test DCMs with 10 deg tilt and 10 deg cant
# ==============================================================================
print('\n\n10 deg tilt and 10 deg cant:\n')

# Set cant and tilt angles for each rotor
for i in range(vehicle.num_rotors):
    vehicle.rotors[i].cant_ang = 10.0
    vehicle.rotors[i].tilt_ang = 10.0

print(vehicle.rotor_to_body_DCMs)
print('\nMixer matrix:')
print(vehicle.mixer_matrix)

# # ==============================================================================
# #   Test rotor_thrusts func from Vehicle class
# # ==============================================================================


# print('\nX and Y thrusts should balance:\n')
# print(vehicle.rotor_thrusts)


# # ==============================================================================
# #   Test DCMs with 45 deg tilt and 45 deg cant
# # ==============================================================================
# print('\n\n45 deg tilt and 45 deg cant:\n')

# # Set cant and tilt angles for each rotor
# for i in range(vehicle.num_rotors):
#     vehicle.rotors[i].cant_ang = 45.0
#     vehicle.rotors[i].tilt_ang = 45.0

# print(vehicle.rotor_to_body_DCMs)



