import numpy as np

# Scaling controller gains based on the Froude number


#Rate controller gains  
def fruede_scaling_proportional_rate(proportional_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the proportional gains based on the Froude number'''
    return proportional_gains * froude_number**0.5

def fruede_scaling_integral_rate(integral_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the integral gains based on the Froude number'''
    return integral_gains * 1

def fruede_scaling_derivative_rate(derivative_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the derivative gains based on the Froude number'''
    return derivative_gains * froude_number


#Angle controller gains
def fruede_scaling_proportional_angle(proportional_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the proportional gains based on the Froude number'''
    return proportional_gains / froude_number**0.5

def fruede_scaling_integral_angle(integral_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the integral gains based on the Froude number'''
    return integral_gains / froude_number

def fruede_scaling_derivative_angle(derivative_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the derivative gains based on the Froude number'''
    return derivative_gains * 1


#Acceleration controller gains
def fruede_scaling_proportional_accel(proportional_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the proportional gains based on the Froude number'''
    return proportional_gains * 1

def fruede_scaling_integral_accel(integral_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the integral gains based on the Froude number'''
    return integral_gains  * 1

def fruede_scaling_derivative_accel(derivative_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the derivative gains based on the Froude number'''
    return derivative_gains * 1


#Velocity controller gains
def fruede_scaling_proportional_vel(proportional_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the proportional gains based on the Froude number'''
    return proportional_gains / froude_number**0.5

def fruede_scaling_integral_vel(integral_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the integral gains based on the Froude number'''
    return integral_gains / froude_number

def fruede_scaling_derivative_vel(derivative_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the derivative gains based on the Froude number'''
    return derivative_gains * 1


#Position controller gains
def fruede_scaling_proportional_pos(proportional_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the proportional gains based on the Froude number'''
    return proportional_gains / froude_number**0.5

def fruede_scaling_integral_pos(integral_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the integral gains based on the Froude number'''
    return integral_gains / froude_number

def fruede_scaling_derivative_pos(derivative_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the derivative gains based on the Froude number'''
    return derivative_gains * 1


#Curvature controller gains
def fruede_scaling_proportional_curv(proportional_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the proportional gains based on the Froude number'''
    return proportional_gains * 1

def fruede_scaling_integral_curv(integral_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the integral gains based on the Froude number'''
    return integral_gains  * 1

def fruede_scaling_derivative_curv(derivative_gains : np.ndarray, froude_number : float) -> np.ndarray:
    '''Scales the derivative gains based on the Froude number'''
    return derivative_gains * 1




#Scaling controller limits

def fruede_scaling_rate_limit(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''Max body rates [rad/s]: 1/s'''
    return limits / froude_number**0.5

def fruede_scaling_angle_limit(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''Max tilt angles [rad]: non-dimensional'''
    return limits * 1

def fruede_scaling_accel_limit(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''Max accels [ft/s^2]: unchanged under Froude scaling'''
    return limits * 1

def fruede_scaling_vel_limit(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''Max velocities [ft/s]: sqrt(N_F)'''
    return limits * froude_number**0.5

def fruede_scaling_jerk_limit(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''Max jerk [ft/s^3]: 1/sqrt(N_F)'''
    return limits / froude_number**0.5

def fruede_scaling_curvature_limit(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''Max curvature [1/ft]: 1/N_F'''
    return limits / froude_number


#Scaling integral limits

def fruede_scaling_integral_limit_rate(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''[rad/s * s] = [rad]'''
    return limits * 1

def fruede_scaling_integral_limit_angle(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''[rad * s]'''
    return limits * froude_number**0.5

def fruede_scaling_integral_limit_accel(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''[ft/s^2 * s] = [ft/s]'''
    return limits * froude_number**0.5

def fruede_scaling_integral_limit_vel(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''[ft/s * s] = [ft]'''
    return limits * froude_number

def fruede_scaling_integral_limit_pos(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''[ft * s]'''
    return limits * froude_number**1.5

def fruede_scaling_integral_limit_curv(limits : np.ndarray, froude_number : float) -> np.ndarray:
    '''[rad * s]'''
    return limits * froude_number**0.5