# Advanced Air Mobility Vehicle Simulation

'''
File originally created: 2/4/2024
Authors: Jimmy Bennink

File updated to include a more robust representation of vehicle components and their mass properties. 11/3/26
Author: Mark Yazemboski

Main Vehicle class and its component classes.

Conventions
-----------
Body axes: x forward, y right, z down (FRD).
Every `pos` is measured from a fixed vehicle DATUM, not the c.g. The c.g. is
computed from the parts, and all inertias and moment arms are shifted to it.
Inertia tensors use the standard convention: off-diagonals are -sum(m*x*y).

Mass properties come from the mass buildup sheet (MASS_BUILDUP_CSV), one row
per part. Orientation angles follow Rotation.from_euler('zyx', [yaw, pitch, roll]).
'''

import csv
from dataclasses import dataclass, field
from functools import cached_property
import logging
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import scipy.linalg as spla
from scipy.optimize import linprog
from src.Utilities import skew_quat

MASS_BUILDUP_CSV = Path(__file__).with_name("Vehicle_Mass_Properties.csv")


# ---------------------------------------------------------------------------
# Mass elements
# ---------------------------------------------------------------------------

@dataclass
class Part:
    """Rigid mass element. J is about the part's own c.g., in body axes.
    R rotates the part's local axes into body axes."""
    name : str
    mass : float        # [kg]
    pos  : np.ndarray   # [m] c.g. from datum
    J    : np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # [kg*m^2]
    R    : np.ndarray = field(default_factory=lambda: np.eye(3))


def point(name, mass, pos) -> Part:
    return Part(name, mass, np.asarray(pos, float))


def cuboid(name, mass, pos, dims, R=np.eye(3)) -> Part:
    '''dims = [lx, ly, lz] along the part's local axes. R rotates local -> body.'''
    lx, ly, lz = dims
    J = mass / 12 * np.diag([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])
    return Part(name, mass, np.asarray(pos, float), R @ J @ R.T, R)


def cylinder(name, mass, pos, radius, height, R=np.eye(3)) -> Part:
    '''Solid cylinder, axis along local z. R rotates local -> body.'''
    J_rad = mass * (3 * radius**2 + height**2) / 12
    J = np.diag([J_rad, J_rad, mass * radius**2 / 2])
    return Part(name, mass, np.asarray(pos, float), R @ J @ R.T, R)


def mass_properties(parts):
    '''Total mass, c.g. (from datum), and inertia about the c.g.'''

    #Calcs the total mass and mass-weighted position sum for c.g. computation
    total_mass = 0
    mass_dist_sum = 0
    for part in parts:
        total_mass += part.mass
        mass_dist_sum = mass_dist_sum + part.mass * part.pos

    cg = mass_dist_sum / total_mass

    J = np.zeros((3, 3))

    #performs parallel axis theorem to shift each part's inertia to the total c.g.
    for p in parts:
        d = p.pos - cg
        J += p.J + p.mass * (d @ d * np.eye(3) - np.outer(d, d))

    return total_mass, cg, J


class VGear:
    """V-shaped gear: two identical rectangular legs from one attach point,
    splayed symmetrically left/right in the body y-z plane.

    half_angle : angle of each leg from vertical [deg]
    leg_width  : leg cross-section along body x [m]
    leg_thick  : leg cross-section across the leg in the y-z plane [m]
    """

    def __init__(self, name, mass, attach_pos, half_angle, leg_length, leg_width, leg_thick):
        self.name = name
        self.mass = mass
        self.attach_pos = np.asarray(attach_pos, float)
        self.half_angle = half_angle
        self.leg_length = leg_length
        self.leg_width = leg_width
        self.leg_thick = leg_thick

    @property
    def parts(self) -> list:
        legs = []
        for side, label in ((1, "right"), (-1, "left")):
            R = Rotation.from_euler('x', -side * self.half_angle, degrees=True).as_matrix()
            centroid = self.attach_pos + R @ np.array([0, 0, self.leg_length / 2])
            legs.append(cuboid(f"{self.name} {label}", self.mass / 2, centroid,
                               [self.leg_width, self.leg_thick, self.leg_length], R))
        return legs


class PartGroup:
    """Named group of parts from the sheet (structure, landing gear, ...)."""

    def __init__(self, name, parts):
        self.name = name
        self.parts = list(parts)

    @property
    def mass(self) -> float:
        return sum(p.mass for p in self.parts)


# ---------------------------------------------------------------------------
# Mass buildup sheet
# ---------------------------------------------------------------------------

INERTIA_COLS = ("Ixx_kgm2", "Iyy_kgm2", "Izz_kgm2", "Ixy_kgm2", "Ixz_kgm2", "Iyz_kgm2")


def _cell(row, key) -> str:
    '''Cell text; Excel's non-breaking-space "blanks" strip to "".'''
    return (row.get(key) or "").strip()


def _num(row, key) -> float:
    '''Cell as float; blank -> 0.'''
    cell = _cell(row, key)
    return float(cell) if cell else 0.0


def parts_from_row(row) -> list:
    '''Build the Part(s) described by one sheet row.'''
    name = _cell(row, "item")
    shape = _cell(row, "shape").lower()
    mass = _num(row, "mass_kg")
    pos = [_num(row, "x_m"), _num(row, "y_m"), _num(row, "z_m")]
    d1, d2, d3 = (_num(row, k) for k in ("dim1_m", "dim2_m", "dim3_m"))
    yaw, pitch, roll = (_num(row, k) for k in ("yaw_deg", "pitch_deg", "roll_deg"))
    R = Rotation.from_euler('zyx', [yaw, pitch, roll], degrees=True).as_matrix()

    if shape == "point":
        return [point(name, mass, pos)]
    if shape == "cuboid":
        return [cuboid(name, mass, pos, [d1, d2, d3], R)]
    if shape == "cylinder":
        return [cylinder(name, mass, pos, d1, d2, R)]   # dim1 = radius
    if shape == "vgear":
        return VGear(name, mass, pos, roll, d1, d2, d3).parts
    if shape == "given":
        Ixx, Iyy, Izz, Ixy, Ixz, Iyz = (_num(row, k) for k in INERTIA_COLS)
        J = np.array([[Ixx, Ixy, Ixz],
                      [Ixy, Iyy, Iyz],
                      [Ixz, Iyz, Izz]])
        return [Part(name, mass, np.asarray(pos, float), R @ J @ R.T, R)]

    raise ValueError(f"Mass buildup: '{name}' has unknown shape '{shape}'")


MEASURED_BLOCK = "Measured Vehicle Properties"


def _sheet_lines(path) -> list:
    '''All rows of the sheet as lists of cell strings.'''
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")   # Excel's default "CSV (Comma delimited)" export
    return list(csv.reader(text.splitlines()))


def _first_cells(lines) -> list:
    return [line[0].strip() if line else "" for line in lines]


def _table_rows(lines) -> list:
    '''Rows of the parts table as dicts: everything between the row whose
    first cell is "item" and the measured vehicle properties block.'''
    first = _first_cells(lines)
    if "item" not in first:
        raise ValueError("Mass buildup: no header row starting with 'item'")

    start = first.index("item")
    end = first.index(MEASURED_BLOCK) if MEASURED_BLOCK in first else len(lines)
    header = [h.strip() for h in lines[start]]
    return [dict(zip(header, line)) for line in lines[start + 1:end]]


def _measured_properties(lines):
    '''Mass and inertia matrix from the measured vehicle properties block, or
    (None, None) if the block is missing or not filled in.'''
    first = _first_cells(lines)
    if MEASURED_BLOCK not in first:
        return None, None

    block = lines[first.index(MEASURED_BLOCK):]
    header_idx = _first_cells(block).index("mass")
    header = [h.strip() for h in block[header_idx]]
    values = dict(zip(header, block[header_idx + 2]))   # skip the units row
    if not _cell(values, "mass"):
        return None, None

    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = (_num(values, k) for k in ("Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz"))
    J = np.array([[Ixx, Ixy, Ixz],
                  [Ixy, Iyy, Iyz],
                  [Ixz, Iyz, Izz]])
    return _num(values, "mass"), J


def read_mass_buildup(path):
    '''Read the sheet. Returns ({category: [Part, ...]}, measured_mass,
    measured_cg, measured_J). The measured values are None until filled in.
    The measured vehicle properties block (mass + inertia) overrides the
    "whole vehicle" row mass.'''
    lines = _sheet_lines(path)
    groups = {}
    measured_mass, measured_cg = None, None
    no_mass = []

    for row in _table_rows(lines):
        name = _cell(row, "item")
        if not name:
            continue
        category = _cell(row, "category").lower()

        if category == "measured":
            if _cell(row, "mass_kg"):
                measured_mass = _num(row, "mass_kg")
            if all(_cell(row, k) for k in ("x_m", "y_m", "z_m")):
                measured_cg = np.array([_num(row, k) for k in ("x_m", "y_m", "z_m")])
            continue

        if not _cell(row, "mass_kg"):
            no_mass.append(name)
        groups.setdefault(category, []).extend(parts_from_row(row))

    block_mass, measured_J = _measured_properties(lines)
    if measured_J is not None:
        measured_mass = block_mass
    elif no_mass:
        logging.warning("Mass buildup: no mass for %s, using 0", ", ".join(no_mass))

    return groups, measured_mass, measured_cg, measured_J


# ---------------------------------------------------------------------------
# Motor-prop assembly
# ---------------------------------------------------------------------------

@dataclass
class RotorSpec:
    max_speed : float   # [rad/s] physical motor limit
    k_thr     : float   # thrust = k_thr * omega^2  [N*s^2]
    k_torq    : float   # torque = k_torq * omega^2 [N*m*s^2]


class MotorPropAssembly:
    """Motor + prop adapter + propeller on one mount.

    The motor part's orientation sets the thrust axis (rotor z), and the prop
    part's position is the thrust application point.
    spin_dir : +1 / -1, sign of the reaction torque about rotor z
    """

    def __init__(self, id, description, motor: Part, adapter: Part, prop: Part,
                 spec: RotorSpec, spin_dir):
        self.id = id
        self.description = description
        self.motor = motor
        self.adapter = adapter
        self.prop = prop
        self.spec = spec
        self.spin_dir = spin_dir
        self.omega = 0.0

    # Shortcuts so existing controller code using rotor.k_thr still works
    @property
    def k_thr(self):
        return self.spec.k_thr

    @property
    def k_torq(self):
        return self.spec.k_torq

    @property
    def max_speed(self):
        return self.spec.max_speed

    @property
    def dcm(self) -> np.ndarray:
        '''Rotor frame -> body frame.'''
        return self.motor.R

    @property
    def hub_pos(self) -> np.ndarray:
        '''Prop hub (thrust application point) from datum.'''
        return self.prop.pos

    @property
    def thrust(self) -> np.ndarray:
        '''Thrust in body frame [N].'''
        return self.dcm @ np.array([0, 0, -self.k_thr * self.omega**2])

    @property
    def torque(self) -> np.ndarray:
        '''Reaction torque in body frame [N*m].'''
        return self.dcm @ np.array([0, 0, self.spin_dir * self.k_torq * self.omega**2])


# ---------------------------------------------------------------------------
# Aerodynamic surfaces
# ---------------------------------------------------------------------------

@dataclass
class Wing():
    """
        Dataclass for one wing half
    """
    id          : int
    description : str       # "left" or "right"
    S           : float     # half-wing planform area [m^2]
    b           : float     # full span [m]
    c           : float     # mean chord [m]
    inc         : float     # incidence relative to body x axis [degrees]
    pos         : np.array  # x, y, z position of half-wing aerodynamic center from datum [meters]
    CL_a        : float     # lift curve slope [1/rad]
    CL_max      : float     # max lift coefficient
    CD0         : float     # zero-lift drag coefficient
    e           : float     # Oswald efficiency factor
    Cm0         : float     # zero-lift pitching moment coefficient
    tau_a       : float     # aileron effectiveness d(alpha)/d(delta_ail) [-]
    ail_sign    : float     # +1 or -1, direction this half's aileron deflects for positive del_ail


@dataclass
class Fuselage():
    """
        Dataclass for fuselage quadratic drag. Force along each body axis is
        0.5 * rho * coeff * |v| * v, so coefficients are negative (CD * area).
    """
    pos : np.array  # x, y, z position of fuselage aerodynamic center from datum [meters]
    Xuu : float     # axial drag coefficient * area [m^2]
    Yvv : float     # side drag coefficient * area [m^2]
    Zww : float     # vertical drag coefficient * area [m^2]


def CL_lookup(alpha : float, CL_a : float, CL_max : float) -> float:
    '''Lift coefficient vs angle of attack [rad]. Linear to stall, linear
    blend to a flat plate at 45 deg, flat plate sin(2*alpha) beyond.'''

    alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
    alpha_stall = CL_max / CL_a
    alpha_plate = np.pi / 4
    CL_plate = 1.0

    a = abs(alpha)
    if a < alpha_stall:
        CL = CL_a * a
    elif a < alpha_plate:
        CL = CL_max + (CL_plate - CL_max) * (a - alpha_stall) / (alpha_plate - alpha_stall)
    else:
        CL = CL_plate * np.sin(2 * a)

    return np.sign(alpha) * CL


# ---------------------------------------------------------------------------
# Vehicle
# ---------------------------------------------------------------------------

class Vehicle():
    """Parent class for vehicles"""

    def __init__(self, name: str, mass_buildup_csv=MASS_BUILDUP_CSV):

        self.name: str = name

        # ---- Parts from the mass buildup sheet -----------------------------
        groups, self.measured_mass, self.measured_cg, self.measured_J = read_mass_buildup(mass_buildup_csv)
        self.groups = {category: PartGroup(category, parts) for category, parts in groups.items()}
        self.parts = [p for parts in groups.values() for p in parts]

        self.gravity_vec = np.array([0.0, 0.0, 9.81])

        # Aero
        self.rho = 1.225    # air density [kg/m^3]
        self.del_ail = 0.0  # aileron deflection [rad]
        wing_descrips = ["left", "right"]
        wing_signs = [1.0, -1.0]
        wing_y = [-0.25, 0.25] # half-wing AC lateral position [m], at b/4

        self.fuselage = Fuselage(pos=np.array([0.0, 0.0, 0.0]),  # PLACEHOLDER
                                 Xuu=-0.011,   # PLACEHOLDER: CD ~0.5 * frontal area 0.15 x 0.15
                                 Yvv=-0.175,   # PLACEHOLDER: CD ~1.0 * side area 1.17 x 0.15
                                 Zww=-0.175)   # PLACEHOLDER: CD ~1.0 * top area 1.17 x 0.15

        self.wings = []
        for i in range(2):
            self.wings.append(Wing(id=i+1,
                                    description=wing_descrips[i],
                                    S=0.15,
                                    b=1.0,
                                    c=0.3,
                                    inc=10.0,
                                    pos=np.array([0.0, wing_y[i], 0.0]),
                                    CL_a=3.12,
                                    CL_max=0.9,
                                    CD0=0.012,
                                    e=0.8,
                                    Cm0=0.0,
                                    tau_a=0.45,
                                    ail_sign=wing_signs[i]))

        # ---- Motor-prop assemblies -----------------------------------------
        # Mass and geometry come from the sheet; performance specs live here.
        spec = RotorSpec(max_speed=363.4, k_thr=0.000677846, k_torq=0.00000251043)

        rotor_descrips = [
            "forward right top",
            "forward left top",
            "aft left top",
            "aft right top",
            "forward left bottom",
            "forward right bottom",
            "aft right bottom",
            "aft left bottom"]

        by_name = {p.name: p for p in self.parts}
        self.num_rotors = 8
        self.rotors = [
            MotorPropAssembly(id=i + 1,
                              description=rotor_descrips[i],
                              motor=by_name[f"motor {i + 1}"],
                              adapter=by_name[f"prop adapter {i + 1}"],
                              prop=by_name[f"prop {i + 1}"],
                              spec=spec,
                              spin_dir=(-1) ** i)
            for i in range(self.num_rotors)]

        # ---- State ----------------------------------------------------------
        for rotor in self.rotors:
            rotor.omega = self.omega_hover
        self._init_state()

        logging.info("Vehicle name: %s", self.name)
        logging.debug("Vehicle total mass: %s [kg]", str(self.total_mass))
        logging.debug("Vehicle c.g. from datum: %s [m]", str(self.cg.tolist()))
        logging.debug("Vehicle rotor positions: %s [m]", str(self.rotor_positions.tolist()))
        logging.debug("Vehicle MOI matrix: %s [kg*m^2]", str(self.moi_matrix.tolist()))

    def _init_state(self):
        init_pos = [0, 0, 0]       # [n, e, d] [m]
        init_quat = [0, 0, 0, 1]   # scalar last
        init_vel = [0, 0, 0]       # [u, v, w] [m/s]
        init_ang_rate = [0, 0, 0]  # [p, q, r] [rad/s]
        self.x = np.array(init_pos + init_quat + init_vel + init_ang_rate, dtype=float)
        self.x_dot = np.zeros(13)

    def reset_vehicle(self):
        self._init_state()
        logging.info("Vehicle state reset to initial values: %s", str(self.x.tolist()))

    # ---- Mass properties --------------------------------------------------

    @cached_property
    def _mass_props(self):
        # Measured vehicle properties override the build-up. The parts are then
        # only used for rotor geometry, plus the c.g. if it hasn't been measured.
        if self.measured_J is not None:
            if self.measured_cg is None:
                cg = mass_properties(self.parts)[1]
                logging.warning("Using measured mass and inertia, but c.g. is from the build-up")
            else:
                cg = self.measured_cg
            return self.measured_mass, cg, self.measured_J

        parts = list(self.parts)
        M0, cg0, _ = mass_properties(parts)

        # Mass missing from the buildup (wiring, fasteners, ...) is lumped into
        # one point placed so the c.g. matches the measured c.g.
        if self.measured_mass is not None:
            m_res = self.measured_mass - M0
            if m_res <= 0:
                logging.warning("Build-up mass %.3f kg exceeds measured mass %.3f kg; "
                                "no residual added", M0, self.measured_mass)
            else:
                if self.measured_cg is None:
                    pos = cg0
                else:
                    pos = (self.measured_mass * self.measured_cg - M0 * cg0) / m_res
                parts.append(point("unmodeled", m_res, pos))

        return mass_properties(parts)

    @cached_property
    def total_mass(self) -> float:
        return self._mass_props[0]

    @cached_property
    def cg(self) -> np.ndarray:
        '''c.g. position from datum [m]'''
        return self._mass_props[1]

    @cached_property
    def moi_matrix(self) -> np.ndarray:
        '''Inertia about the c.g. [kg*m^2]'''
        return self._mass_props[2]

    # ---- Rotor geometry ---------------------------------------------------

    @cached_property
    def rotor_positions(self) -> np.ndarray:
        '''Prop hub positions relative to the c.g. [m], same order as self.rotors'''
        return np.array([rotor.hub_pos for rotor in self.rotors]) - self.cg

    @cached_property
    def rotor_to_body_DCMs(self) -> np.ndarray:
        return np.array([rotor.dcm for rotor in self.rotors])

    @cached_property
    def omega_hover(self) -> float:
        '''Equal rotor speed whose total vertical thrust balances weight'''
        vert = sum(rotor.k_thr * rotor.dcm[2, 2] for rotor in self.rotors)
        return np.sqrt(self.total_mass * np.linalg.norm(self.gravity_vec) / vert)

    @cached_property
    def mixer_matrix(self) -> np.ndarray:
        '''Allocation matrix: [Mx; My; Mz; Fz] = A @ T. Pure geometry.'''
        Mx, My, Mz, Fz = [], [], [], []
        for i, rotor in enumerate(self.rotors):
            u = rotor.dcm @ np.array([0, 0, -1])                                           # thrust direction
            q = rotor.dcm @ np.array([0, 0, rotor.spin_dir * rotor.k_torq / rotor.k_thr])  # torque per unit thrust
            M = np.cross(self.rotor_positions[i], u) + q

            Mx.append(M[0])
            My.append(M[1])
            Mz.append(M[2])
            Fz.append(u[2])

        A = np.array([
            Mx,
            My,
            Mz,
            Fz,
        ])
        return A

    @cached_property
    def torque_authority(self) -> np.ndarray:
        '''Moment [N*m] produced by a normalized torque of 1.0 about roll, pitch, yaw.
        Taken as the largest moment the rotors can produce about that axis (either
        direction, whichever is smaller) with the other two moments at zero and the
        vertical thrust held at hover.'''
        A = self.mixer_matrix
        T_hover = self.rotors[0].k_thr * self.omega_hover**2
        bounds = [(0.0, rotor.k_thr * rotor.max_speed**2) for rotor in self.rotors]

        authority = np.zeros(3)
        for axis in range(3):
            others = [i for i in range(3) if i != axis]
            A_eq = np.vstack([A[others], A[3]])
            b_eq = np.array([0.0, 0.0, A[3].sum() * T_hover])

            best = []
            for sign in (1.0, -1.0):
                res = linprog(-sign * A[axis], A_eq=A_eq, b_eq=b_eq, bounds=bounds)
                if not res.success:
                    raise ValueError(f"Torque authority LP failed for axis {axis}: {res.message}")
                best.append(-res.fun)
            authority[axis] = min(best)
        return authority

    # ---- Forces and moments -----------------------------------------------

    @property
    def rotor_thrusts(self) -> np.ndarray:
        return np.array([rotor.thrust for rotor in self.rotors])

    @property
    def rotor_torques(self) -> np.ndarray:
        return np.array([rotor.torque for rotor in self.rotors])

    def motor_mixing(self, cmd: np.ndarray) -> float:
        '''cmd = [p_dot, q_dot, r_dot, w_dot] from the control loops.
        Returns yaw_scale in [0, 1]: the fraction of the yaw command that was applied.
        yaw_scale < 1 means yaw was limited to keep the motors inside their limits.'''

        #Splits the command into a base part (roll, pitch, thrust) and a yaw part,
        #so yaw can be scaled back on its own if the motors can't deliver everything
        cmd_base = np.array([cmd[0], cmd[1], 0.0])
        cmd_yaw = np.array([0.0, 0.0, cmd[2]])

        #Converts the desired accelerations from the controller into desired moments and thrust using mass and inertia
        #(each part keeps its own cross-coupling through the products of inertia)
        M_base = self.moi_matrix @ cmd_base
        M_yaw = self.moi_matrix @ cmd_yaw
        F_cmd = self.total_mass * cmd[3]

        #Combines everything into wrench command vectors [Mx, My, Mz, Fz]
        wrench_base = np.array([M_base[0], M_base[1], M_base[2], F_cmd])
        wrench_yaw = np.array([M_yaw[0], M_yaw[1], M_yaw[2], 0.0])

        #computes the current hover thrust for each rotor
        T_hover = self.rotors[0].k_thr * self.omega_hover**2

        #Computes the rotor thrusts for the base command and for the yaw command separately
        A_pinv = spla.pinv(self.mixer_matrix)
        T_base = T_hover + A_pinv @ wrench_base
        T_yaw = A_pinv @ wrench_yaw

        #Finds the largest fraction of the yaw command that keeps every rotor between 0 and its max thrust
        yaw_scale = 1.0
        for i, rotor in enumerate(self.rotors):
            T_max = rotor.k_thr * rotor.max_speed**2

            if T_yaw[i] > 0:
                #This rotor speeds up for yaw, so it is limited by its max thrust
                limit = (T_max - T_base[i]) / T_yaw[i]
            elif T_yaw[i] < 0:
                #This rotor slows down for yaw, so it is limited by zero thrust
                limit = (0.0 - T_base[i]) / T_yaw[i]
            else:
                continue

            yaw_scale = min(yaw_scale, limit)

        #If the base command alone already saturates a rotor, no yaw can be added
        yaw_scale = max(yaw_scale, 0.0)

        #Total thrust per rotor with the scaled yaw command
        T = T_base + yaw_scale * T_yaw

        #clips the thrust for each rotor to its maximum and converts it to rotor speed
        for i, rotor in enumerate(self.rotors):
            T_max = rotor.k_thr * rotor.max_speed**2
            T_i = np.clip(T[i], 0, T_max)
            rotor.omega = np.sqrt(T_i / rotor.k_thr)

        return yaw_scale

    def aero_FM(self, x : np.array) -> tuple:
        '''Aerodynamic force and moment on the vehicle in the body frame from 
        the fuselage and wing halves. Takes the state vector. '''

        vel = x[7:10]
        ang_rate = x[10:13]

        F_aero = np.zeros(3)
        M_aero = np.zeros(3)

        # Fuselage
        r_fus = self.fuselage.pos - self.cg
        v_fus = vel + np.cross(ang_rate, r_fus)
        F_fus = 0.5 * self.rho * np.array([self.fuselage.Xuu, self.fuselage.Yvv, self.fuselage.Zww]) * np.abs(v_fus) * v_fus
        M_fus = np.cross(r_fus, F_fus)

        F_aero += F_fus
        M_aero += M_fus

        # Wing halves
        self.wing_data = []
        for wing in self.wings:
            r_wing = wing.pos - self.cg
            v_wing = vel + np.cross(ang_rate, r_wing)
            V = np.linalg.norm(v_wing)
            if V < 0.1:
                self.wing_data += [0.0, 0.0, 0.0, 0.0]
                continue

            alpha = np.arctan2(v_wing[2], v_wing[0])
            beta = np.arcsin(v_wing[1] / V)
            q = 0.5 * self.rho * V ** 2

            alpha_eff = alpha + np.radians(wing.inc) + wing.ail_sign * wing.tau_a * self.del_ail
            AR = wing.b ** 2 / (2 * wing.S)
            CL = CL_lookup(alpha_eff, wing.CL_a, wing.CL_max) * np.cos(beta)
            CD = wing.CD0 + CL ** 2 / (np.pi * AR * wing.e)

            L = q * wing.S * CL
            D = q * wing.S * CD
            M = q * wing.S * wing.c * wing.Cm0
            self.wing_data += [alpha_eff, CL, L, D]

            F_wind = np.array([-D, 0.0, -L])
            R_wind_to_body = Rotation.from_euler('zy', [beta, -alpha]).as_matrix()
            F_wing = R_wind_to_body @ F_wind
            M_wing = np.cross(r_wing, F_wing) + np.array([0.0, M, 0.0])

            F_aero += F_wing
            M_aero += M_wing

        return F_aero, M_aero

    def EOMs(self, x : np.array, t: float) -> np.array:
        '''Function for body frame equations of motion for the vehicle'''

        # Prop forces in the body frame
        F_grav = Rotation.from_quat(x[3:7]).as_matrix().T @ np.array(self.gravity_vec) * self.total_mass # rotate grav force from inertial to body frame
        F_aero, M_aero = self.aero_FM(x)
        F_prop = self.rotor_thrusts
        F_net = np.sum([F_grav, F_aero, np.sum(F_prop,0)], 0)
        logging.debug("Fnet: %s", str(F_net.tolist()))

        # Prop moments
        M_thrusts = np.cross(self.rotor_positions, F_prop )# Thrust contribution to moment
        M_torq = self.rotor_torques # Rotor torque contribution to moment
        M_net = np.sum(M_thrusts + M_torq, 0) + M_aero

        # Initialize output
        x_dot = np.zeros_like(x, dtype=float)

        # Inertial velocity
        x_dot[0:3] = Rotation.from_quat(x[3:7]).as_matrix() @ x[7:10]

        # Quaternion (attitude) derivative
        x_dot[3:7] = 0.5 * (skew_quat(x[10:13]) @ x[3:7])
        
        # Body acceleration
        x_dot[7:10] = F_net / self.total_mass - np.cross(x[10:13], x[7:10])

        # Angular acceleration
        x_dot[10:13] = spla.inv(self.moi_matrix) @ (M_net - np.cross(x[10:13], self.moi_matrix @ x[10:13]))

        # Return state derivative as a list
        return x_dot
