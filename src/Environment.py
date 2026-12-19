# Advanced Air Mobility Vehicle Simulation

'''
File originally created: 3/15/2024
Authors: Jimmy Bennink

This file holds the class for the visual environment (Airsim) functionality.
'''

import os   # For getting current working directory path
import subprocess # For terminating airsim when simulation is killed
import logging  # For logging throughout the code
import psutil # For checking if airsim is already running
import time # For pausing the script while airsim closes
import numpy as np # For handling the state vector

import sys

# # The AirSim repo clone in the project root shadows the actual python client,
# # which lives one level down in it. Point at the client before importing.
sys.path.append(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "airsim", "PythonClient"
))
import airsim # For communicating with airsim
from pynput.keyboard import Controller as KeyPresser # For switching the airsim view mode

from src.Utilities import rotation_matrix

class Environment():
    '''Main class for setting up and maintaining the communication with the
    visual environment. (using airsim for now)'''

    # Freecam settings
    FREECAM_CAMERA = "fpv"      # vehicle camera that airsim shows in FPV view mode
    FREECAM_DISTANCE = 20.0     # horizontal distance from the vehicle [m]
    FREECAM_HEIGHT = 5.0        # height above the vehicle [m]
    FREECAM_ORBIT_RATE = 90.0   # orbit speed when a key is held [deg/s]

    def __init__(self, sim_dt : float):
        self.sim_dt = sim_dt
        self.key_presser = KeyPresser()
        # Close airsim if its open
        if(r"PAVv2.exe" in (p.name() for p in psutil.process_iter())):
            subprocess.call(
                r"TASKKILL /F /IM PAVv2.exe",
                stdout=subprocess.DEVNULL)
            time.sleep(1.0) # Pause to let system close before opening again

        # Start the airsim thread (technically a process, not a thread)
        exe_path = os.path.join(os.getcwd(), r"PAVv2\WindowsNoEditor\PAVv2.exe")
        settings_path = os.path.join(os.getcwd(), r"settings.json")
        self.airsim_process = subprocess.Popen(
            [exe_path, f"-settings={settings_path}"])
        logging.debug("Airsim thread started")

        # Create communication link with airsim
        self.client = airsim.MultirotorClient()

        # Reset the environment to its initial state
        self.reset()

        # Template for pose and kinematics from AirSim
        self.uav_pose = self.client.simGetVehiclePose()
        self.old_uav_kinematics = self.client.simGetGroundTruthKinematics()
        self.new_uav_kinematics = self.old_uav_kinematics

        # Capture the fpv camera's true default pose exactly once, before any view ever repositions it
        self.default_camera_pose = self._get_camera_pose_relative_to_vehicle()


    def close(self):
        '''Close the AirSim process and any processes it spawned.'''
        if self.airsim_process.poll() is None:
            subprocess.run(
                ["TASKKILL", "/F", "/T", "/PID", str(self.airsim_process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False)
        subprocess.run(
            ["TASKKILL", "/F", "/T", "/IM", "PAVv2.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False)

    def reset(self):
        '''Reset the AirSim environment to the initial state.'''
        self.client.reset()
        if self.client.ping(): logging.debug("Airsim connected successfully")
        else: logging.Critical("Airsim did not connect to python")
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        self.client.takeoffAsync()
        self.view = "Follow_View"
        self.freecam_angle = 0.0 # heading of the freecam around the vehicle [rad]
        self._fpv_camera_shown = False # reset may put the director back in its default (non-FPV) display mode


    def update_pose(self, x : np.array):
        '''Function to update the state in airsim '''
        self.old_uav_kinematics.position = airsim.Vector3r(
            x_val=x[0], 
            y_val=x[1], 
            z_val=x[2])
        self.old_uav_kinematics.orientation = airsim.Quaternionr(
            w_val=x[6], 
            x_val=x[3], 
            y_val=x[4], 
            z_val=x[5])

        # Send state update to airsim
        self.client.simSetKinematics(
            state=self.old_uav_kinematics,
            ignore_collision=False)

    #Manages the view state machine for the camera views in AirSim
    def view_manager(self, view_state: str, vehicle_state: np.array = None, left_right: float = 0.0):

        # Ensure the FPV camera is visible before managing any view
        self._ensure_fpv_camera_shown()

        # Switch to the requested view
        # Certain views may require entering a specific mode or updating the camera position
        if view_state == "Pan_Cam_View":

            # Pen view is a camera mode where the camera is positioned
            # behind and slightly above the vehicle, allowing the user to pan around the vehicle
            if self.view != "Pan_Cam_View":
                self.enter_pan_cam()
                self.view = "Pan_Cam_View"
            else:
                # Has to update the pan camera's position and orientation every time 
                # since we are panning the camera around.
                self.update_pan_cam(vehicle_state, left_right)

        #follow view is a camera mode where the camera follows the vehicle from behind,
        # maintaining a consistent distance and angle.
        elif view_state == "Follow_View":

            if self.view != "Follow_View":
                self.enter_follow_cam()
                self.view = "Follow_View"

        # first person view is a camera mode where the camera is positioned
        # at the vehicle's cockpit, providing a pilot's perspective.
        elif view_state == "First_Person_View":

            if self.view != "First_Person_View":
                self.enter_first_person_view()
                self.view = "First_Person_View"

    
    # Ensures the camera is in the mode where we can move it freely
    def _ensure_fpv_camera_shown(self):
        if not self._fpv_camera_shown:
            self.key_presser.press('f')
            self.key_presser.release('f')
            self._fpv_camera_shown = True

    # Returns the current pose of the camera relative to the vehicle
    # This is used for the first person view, to position the camera correctly inside the cockpit.
    def _get_camera_pose_relative_to_vehicle(self):
        '''Return the fpv camera's current world pose expressed relative to the vehicle'''
        vehicle_pose = self.client.simGetVehiclePose()
        camera_pose = self.client.simGetCameraInfo(self.FREECAM_CAMERA).pose

        # Convert the camera's world pose into a pose relative to the vehicle
        offset = np.array([
            camera_pose.position.x_val - vehicle_pose.position.x_val,
            camera_pose.position.y_val - vehicle_pose.position.y_val,
            camera_pose.position.z_val - vehicle_pose.position.z_val])
        rel_pos = rotation_matrix(vehicle_pose.orientation).T @ offset
        return airsim.Pose(
            airsim.Vector3r(float(rel_pos[0]), float(rel_pos[1]), float(rel_pos[2])),
            airsim.Quaternionr(0.0, 0.0, 0.0, 1.0))

    # Enters the first person view by restoring the camera's default pose inside the cockpit.
    def enter_first_person_view(self):
        '''Restore the fpv camera's true default, non-repositioned pose'''
        if self.default_camera_pose is not None:
            self.client.simSetCameraPose(self.FREECAM_CAMERA, self.default_camera_pose)

    # Enters the pan camera mode, positioning the camera directly behind the vehicle.
    def enter_pan_cam(self):
        '''Start the pan camera directly behind the vehicle'''
        vehicle_pose = self.client.simGetVehiclePose()
        _, _, self.freecam_angle = airsim.to_eularian_angles(vehicle_pose.orientation)

    # Updates the pan camera's position and orientation based on user input and vehicle state.
    def update_pan_cam(self, x : np.array, left_right : float):

        # Positive left_right moves the camera to its right (decreasing heading)
        self.freecam_angle -= np.deg2rad(self.FREECAM_ORBIT_RATE) * left_right * self.sim_dt

        q = x[3:7] / np.linalg.norm(x[3:7])
        vehicle_q = airsim.Quaternionr(
            x_val=float(q[0]), y_val=float(q[1]), z_val=float(q[2]), w_val=float(q[3]))

        # Desired camera offset from the vehicle in the world (NED) frame
        offset = np.array([
            -self.FREECAM_DISTANCE * np.cos(self.freecam_angle),
            -self.FREECAM_DISTANCE * np.sin(self.freecam_angle),
            -self.FREECAM_HEIGHT])

        # Level camera looking back at the vehicle
        camera_q = airsim.to_quaternion(
            -np.arctan2(self.FREECAM_HEIGHT, self.FREECAM_DISTANCE), 0.0, self.freecam_angle)

        # Camera pose is set relative to the vehicle, so undo the vehicle's attitude
        rel_pos = rotation_matrix(vehicle_q).T @ offset
        self.client.simSetCameraPose(self.FREECAM_CAMERA, airsim.Pose(
            airsim.Vector3r(float(rel_pos[0]), float(rel_pos[1]), float(rel_pos[2])),
            vehicle_q.conjugate() * camera_q))


    # Places the camera behind and above the vehicle, fixed in the body frame.
    def enter_follow_cam(self):
        # Body-frame pose is independent of the vehicle's current attitude
        self.client.simSetCameraPose(self.FREECAM_CAMERA, airsim.Pose(
            airsim.Vector3r(-self.FREECAM_DISTANCE, 0.0, -self.FREECAM_HEIGHT),
            airsim.to_quaternion(-np.arctan2(self.FREECAM_HEIGHT, self.FREECAM_DISTANCE), 0.0, 0.0)))