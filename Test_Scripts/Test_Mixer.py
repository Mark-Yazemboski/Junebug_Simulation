# Advanced Air Mobility Vehicle Simulation
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
'''
File originally created: 4/5/2024
Authors: Jimmy Bennink

This file is used to test the mixer matrix implementation after changes made to 
the mixing functions. This is used to confirm that the vehicle shooting upwards 
with a yaw command is not the result of a bug.
'''

from src.Vehicle import Vehicle

import numpy as np
import scipy.linalg as spla  # used in motor mixing
from matplotlib.pyplot import subplots, plot, show, title, ylabel, xlabel, figure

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

def plot_conv(x : np.array, p:np.array, q:np.array, r:np.array, w:np.array, total:np.array):
    '''Plot the error vs step size for the convergence study'''

    # Create subplots (2 rows, 2 columns)
    fig, ax = subplots(2,2)
    
    ax[0,0].plot(x, p)
    ax[0,0].set_ylabel('P_dot Error')
    ax[0,0].set_xlabel('Step Size')

    ax[0,1].plot(x, q)
    ax[0,1].set_ylabel('Q_dot Error')
    ax[0,1].set_xlabel('Step Size')

    ax[1,0].plot(x, r)
    ax[1,0].set_ylabel('R_dot Error')
    ax[1,0].set_xlabel('Step Size')

    ax[1,1].plot(x, w)
    ax[1,1].set_ylabel('W_dot Error')
    ax[1,1].set_xlabel('Step Size')

    # Labels
    fig.suptitle('Convergence Study')
    
    # Add errors together
    figure()
    plot(x, total)
    title('Convergence Study')
    ylabel('Summed Errors')
    xlabel('Step Size')


vehicle = Vehicle('junebug')

# Setting used to print numpy arrays with limited decimal places
np.set_printoptions(formatter={'float': lambda x: "{0:0.4f}".format(x)})

# ==============================================================================
#   Convergence study for d_u magnitude for linearization
# ==============================================================================
print('\n\nConvergence study:\n')

# Get the magnitudes of the B matrix from the mixer
B_mix = vehicle.mixer_matrix
p_dot_mag = B_mix[0,0]
q_dot_mag = B_mix[1,0]
r_dot_mag = B_mix[2,0]
w_dot_mag = B_mix[3,0]

# Set the range of delta omegas to sweep
du_range = np.arange(1, 150, 1)

# Calculate the error of each of the 4 rows for each du
# (Each value across the rows is the same magnitude during linearization)
w_dot_err = []
p_dot_err = []
q_dot_err = []
r_dot_err = []
for du in du_range:
    B = linearize(vehicle, du)
    p_dot_err.append(abs(B[0,0] - p_dot_mag))
    q_dot_err.append(abs(B[1,0] - q_dot_mag))
    r_dot_err.append(abs(B[2,0] - r_dot_mag))
    w_dot_err.append(abs(B[3,0] - w_dot_mag))

# Add up all the errors
total_err = np.add(p_dot_err,q_dot_err)
total_err = np.add(total_err, r_dot_err)
total_err = np.add(total_err, w_dot_err)

# Plot each error vs du size
plot_conv(du_range, p_dot_err, q_dot_err, r_dot_err, w_dot_err, total_err)

# Calculate the optimal step size:
ind = np.argmin(total_err)
optimal = du_range[ind]
print('Optimal step size:')
print(optimal)

# ==============================================================================
#   Test whether B matrices match in EOMs and in motor mixing
# ==============================================================================
print('\n\nMatching B matrices:\n')

# Get mixer B matrix
B_mix = vehicle.mixer_matrix

# Linearize EOMs about hover using the optimal step size via convergence study
B_EOMS = linearize(vehicle, optimal) 

print(B_mix)
print()
print(B_EOMS)
show()