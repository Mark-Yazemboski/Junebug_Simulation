import numpy as np

"""File allows for the use of commonly used math and helper functions to be used 
throughout the codebase without needing to be copy and pasted everywhere"""

def rotation_matrix(q) -> np.array:
    '''Body to world rotation matrix from a quaternion'''
    x, y, z, w = q.x_val, q.y_val, q.z_val, q.w_val
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]])


def rk4(x : list, t : float, dt : float, func, *args) -> np.array:
    '''Function for 4th order runge-kutta integration method'''

    x_dot_1 = func(x, t, *args)
    x_dot_2 = func(x + x_dot_1 * (dt / 2), t + (dt / 2), *args)
    x_dot_3 = func(x + x_dot_2 * (dt / 2), t + (dt / 2), *args)
    x_dot_4 = func(x + x_dot_3 * dt, t + dt, *args)
    x_dot = (x_dot_1 + 2 * x_dot_2 + 2 * x_dot_3 + x_dot_4) / 6
    return x_dot


def scale_float(old_min : float, old_max : float, new_min : float, new_max : float, val : float) -> float:
    '''Function to rescale a float.'''

    return float(((new_max - new_min) / (old_max - old_min))*(val - old_min) + new_min)




def constrain_float(val : float, min : float, max : float):
    '''Saturates the input value with the min and max values'''

    if(val < min): return min
    if(val > max): return max
    return val

def constrain_array(val : np.array, min : np.array, max : np.array) -> np.array:
    '''Saturates the input array with the min and max arrays element-wise'''
    min = np.pad(np.asarray(min, dtype=float), (0, len(val) - len(min)), constant_values=np.inf)
    max = np.pad(np.asarray(max, dtype=float), (0, len(val) - len(max)), constant_values=np.inf)

    for i in range(len(val)):
        if val[i] >= 0:
            val[i] = np.minimum(val[i], max[i])
        else:
            val[i] = np.maximum(val[i], -min[i])
    return val

def gradual(value : float, xlow, xhigh, ylow, yhigh) -> float:
    '''Used in the throttle curve to rescale the hover thrust when it differs 
    from 0.5'''

    if(value < xlow):
        return ylow
    elif (value > xhigh):
        return yhigh
    else:
        # Linear funciton between the two points
        m = (yhigh - ylow) / (xhigh - xlow)
        b = ylow - m * xlow
        return m * value + b


def skew_quat(a : np.array) -> np.array:
    '''Skew symmetric matrix to multiply by a scalar last quaternion'''

    return np.array([[0, a[2], -a[1], a[0]],
                    [-a[2], 0, a[0], a[1]],
                    [a[1], -a[0], 0, a[2]],
                    [-a[0], -a[1], -a[2], 0]])

def quaternion_to_rotation_matrix(q) -> np.array:
    '''Body to world rotation matrix from a quaternion'''
    x, y, z, w = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]])

def rotation_matrix_to_euler(R : np.array) -> np.array:
    '''Converts a rotation matrix to Euler angles (roll, pitch, yaw)'''
    sy = np.sqrt(R[0,0] * R[0,0] + R[1,0] * R[1,0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2,1], R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else:
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0
    return np.array([x, y, z])