# Advanced Air Mobility Vehicle Simulation

'''
This file contains the nonlinear model predictive controller (NMPC), the Python
version of src/matlab/nmpc_setup.m and closed_loop_nmpc.m.

Prediction model (JunebugPointMassModel): point mass + wing + fuselage drag, the
same physics as src/matlab/junebug_dynamics_nmpc.m. The MATLAB model treats the
attitude loops as first-order lags; here they are modeled from the controller's
own gains instead ("control-augmented dynamics"), because the real angle/rate
loops are lightly damped and rate limited, and a first-order lag made the NMPC
oscillate on the simulated vehicle:

    phi_ddot   = Kr * (R_max * tanh(Ka * (phi_c - phi) / R_max) - phi_dot)    (same for theta)
    psi_ddot   = Kr_yaw * (psidot_c - psi_dot)
    T_dot      = (T_c - T) / tau_T

    x = [pn pe pd  vn ve vd  phi theta psi  T  phi_dot theta_dot psi_dot]   (NED, rad, N, rad/s)
    u = [phi_c theta_c psidot_c T_c]                                         (setpoints for the inner loops)

The MATLAB version solves the full nonlinear program every step with CasADi and
IPOPT. CasADi is not available here, so this version uses the Real-Time
Iteration (RTI) scheme: each step it shifts the previous plan, simulates the
nonlinear model along it, linearizes around that trajectory, and solves one
quadratic program for the correction (Gauss-Newton). The quadratic program is
solved with ADMM, the algorithm behind OSQP, so only numpy and scipy are needed.

Cost (same terms and weights as the MATLAB NMPC), summed over the horizon:
    position / velocity tracking (terminal step weighted by Qf)
  + input-rate penalty (smooth setpoints)
  + yaw-rate penalty (tracks the pilot's yaw stick in hover)
  + rotor power ~ (T / T_hover)^1.5
  + sideslip penalty that grows with airspeed (coordinated flight at speed)
  + linear + quadratic slack penalty

Soft constraints (gated by horizontal speed where the quantity is meaningless in hover):
    |alpha_w| <= a_max, n <= n_max, |beta| <= beta_max,
    ||v_xy|| <= v_xy_max, -vz_up <= v_d <= vz_dn
'''

import math
import numpy as np
import scipy.linalg as spla


class JunebugPointMassModel():
    '''
        Point mass + wing prediction model. Parameters come from the Vehicle object so the
        model stays in step with the simulated vehicle. All functions take states and inputs
        as columns, so many points (e.g. finite-difference perturbations) are evaluated at once.
    '''

    def __init__(self, vehicle, angle_P : np.array, rate_P : np.array, rate_max : np.array, tau_T : float = 0.05):
        '''angle_P  [roll, pitch] angle loop P gains [1/s]
        rate_P   [roll, pitch, yaw] rate loop P gains [1/s] (the rate loop outputs angular acceleration)
        rate_max [roll, pitch] rate setpoint limits [rad/s]
        tau_T    thrust lag [s] (keep >= 0.04 so one RK4 step of 0.1 s stays stable)'''

        self.nx = 13
        self.g = float(np.linalg.norm(vehicle.gravity_vec))
        self.rho = vehicle.rho
        self.m = vehicle.total_mass
        self.T_hover = self.m * self.g
        self.T_max = sum(rotor.k_thr * rotor.max_speed**2 * rotor.dcm[2, 2] for rotor in vehicle.rotors)

        # Wing: the two halves are lumped into one wing at the c.g. (Vehicle.aero_FM)
        wing = vehicle.wings[0]
        self.S = sum(w.S for w in vehicle.wings)
        self.i_w = np.radians(wing.inc)
        self.CL0 = 0.0
        self.CLa = wing.CL_a
        self.CD0 = wing.CD0
        self.k = 1 / (np.pi * wing.e * wing.b**2 / (2 * wing.S))   # AR as in Vehicle.aero_FM
        self.alpha0 = wing.CL_max / wing.CL_a                        # stall angle
        self.CYb = 0.0                                               # the wing makes no side force
        self.M = 50.0                                                # linear -> flat-plate blend sharpness

        # Fuselage quadratic drag per body axis (Vehicle stores them as negative CD * area)
        self.CdA = -np.array([vehicle.fuselage.Xuu, vehicle.fuselage.Yvv, vehicle.fuselage.Zww])

        # Inner loops (from the controller's gains) and hover smoothing
        self.angle_P = np.asarray(angle_P, dtype=float)
        self.rate_P = np.asarray(rate_P, dtype=float)
        self.rate_max = np.asarray(rate_max, dtype=float)
        self.tau_T = tau_T
        self.v_eps = 0.1

    def wing_coeffs(self, a : np.array) -> tuple:
        '''Linear lift blended into flat-plate lift past stall (Beard & McLain, Eq. 4.9-4.10)'''
        e1 = np.exp(-self.M * (a - self.alpha0))
        e2 = np.exp(self.M * (a + self.alpha0))
        sigma = (1 + e1 + e2) / ((1 + e1) * (1 + e2))
        CL_lin = self.CL0 + self.CLa * a
        CL = (1 - sigma) * CL_lin + sigma * 2 * np.sign(a) * np.sin(a)**2 * np.cos(a)
        CD = (1 - sigma) * (self.CD0 + self.k * CL_lin**2) + sigma * (self.CD0 + 2 * np.sin(a)**2)
        return CL, CD

    def f(self, X : np.array, U : np.array, d : np.array) -> tuple:
        '''State derivatives and outputs. X (13, K), U (4, K), d (3,) disturbance acceleration.
        Returns xdot (13, K) and y (7, K) = [V_s, alpha_w, beta, n, L, D, Vsq].'''

        vn, ve, vd = X[3], X[4], X[5]
        phi, theta, psi, T = X[6], X[7], X[8], X[9]
        phi_dot, theta_dot, psi_dot = X[10], X[11], X[12]
        cph, sph = np.cos(phi), np.sin(phi)
        cth, sth = np.cos(theta), np.sin(theta)
        cps, sps = np.cos(psi), np.sin(psi)

        # Body -> NED rotation (3-2-1), element by element so it works on columns
        r11, r12, r13 = cth * cps, sph * sth * cps - cph * sps, cph * sth * cps + sph * sps
        r21, r22, r23 = cth * sps, sph * sth * sps + cph * cps, cph * sth * sps - sph * cps
        r31, r32, r33 = -sth, sph * cth, cph * cth

        # Air-relative velocity in the body frame (no wind) and aero angles
        ub = r11 * vn + r21 * ve + r31 * vd
        vb = r12 * vn + r22 * ve + r32 * vd
        wb = r13 * vn + r23 * ve + r33 * vd
        Vsq = ub**2 + vb**2 + wb**2
        V_s = np.sqrt(Vsq + self.v_eps**2)
        alpha = np.arctan2(wb, ub + self.v_eps)
        beta = np.arcsin(vb / V_s)
        qbar = 0.5 * self.rho * Vsq

        # Wing forces in wind axes, rotated to body axes by the flow angle
        alpha_w = np.arctan2(np.sin(alpha + self.i_w), np.cos(alpha + self.i_w))
        CL, CD = self.wing_coeffs(alpha_w)
        CL = CL * np.cos(beta)
        L = qbar * self.S * CL
        D = qbar * self.S * CD
        Y = qbar * self.S * self.CYb * beta
        ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)

        # Total body force: wing + fuselage drag + thrust along body -z
        Fx = -D * ca * cb - Y * ca * sb + L * sa - 0.5 * self.rho * self.CdA[0] * np.sqrt(ub**2 + self.v_eps**2) * ub
        Fy = -D * sb + Y * cb                    - 0.5 * self.rho * self.CdA[1] * np.sqrt(vb**2 + self.v_eps**2) * vb
        Fz = -D * sa * cb - Y * sa * sb - L * ca - 0.5 * self.rho * self.CdA[2] * np.sqrt(wb**2 + self.v_eps**2) * wb - T

        xdot = np.vstack([vn, ve, vd,
                          (r11 * Fx + r12 * Fy + r13 * Fz) / self.m + d[0],
                          (r21 * Fx + r22 * Fy + r23 * Fz) / self.m + d[1],
                          self.g + (r31 * Fx + r32 * Fy + r33 * Fz) / self.m + d[2],
                          phi_dot,
                          theta_dot,
                          psi_dot,
                          (U[3] - T) / self.tau_T,
                          # Angle P -> rate P loops; tanh is a smooth version of the rate setpoint limit
                          self.rate_P[0] * (self.rate_max[0] * np.tanh(self.angle_P[0] * (U[0] - phi) / self.rate_max[0]) - phi_dot),
                          self.rate_P[1] * (self.rate_max[1] * np.tanh(self.angle_P[1] * (U[1] - theta) / self.rate_max[1]) - theta_dot),
                          self.rate_P[2] * (U[2] - psi_dot)])
        n = np.sqrt(Fx**2 + Fy**2 + Fz**2) / (self.m * self.g)
        y = np.vstack([V_s, alpha_w, beta, n, L, D, Vsq])
        return xdot, y

    def step(self, X : np.array, U : np.array, d : np.array, dt : float) -> np.array:
        '''One RK4 step of length dt (columns)'''
        k1 = self.f(X, U, d)[0]
        k2 = self.f(X + dt / 2 * k1, U, d)[0]
        k3 = self.f(X + dt / 2 * k2, U, d)[0]
        k4 = self.f(X + dt * k3, U, d)[0]
        return X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _f_point(self, x : list, u : list, d : list) -> list:
        '''Same state derivatives as f() for ONE state, with plain Python floats. numpy has a large per-call
        overhead on single columns, and the rollout evaluates one state at a time, so this is ~10x faster there.
        Any change to the physics must be made in f() as well (NMPC checks that the two agree when it starts).'''

        vn, ve, vd, phi, theta, psi, T, phi_dot, theta_dot, psi_dot = x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12]
        cph, sph, cth, sth, cps, sps = math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta), math.cos(psi), math.sin(psi)
        r11, r12, r13 = cth * cps, sph * sth * cps - cph * sps, cph * sth * cps + sph * sps
        r21, r22, r23 = cth * sps, sph * sth * sps + cph * cps, cph * sth * sps - sph * cps
        r31, r32, r33 = -sth, sph * cth, cph * cth

        ub = r11 * vn + r21 * ve + r31 * vd
        vb = r12 * vn + r22 * ve + r32 * vd
        wb = r13 * vn + r23 * ve + r33 * vd
        eps2 = self.v_eps**2
        Vsq = ub * ub + vb * vb + wb * wb
        V_s = math.sqrt(Vsq + eps2)
        alpha = math.atan2(wb, ub + self.v_eps)
        beta = math.asin(vb / V_s)
        qbar = 0.5 * self.rho * Vsq

        a = math.atan2(math.sin(alpha + self.i_w), math.cos(alpha + self.i_w))
        # exp arguments are clipped only to avoid float overflow; the blend is already 0 or 1 there
        e1 = math.exp(min(-self.M * (a - self.alpha0), 700.0))
        e2 = math.exp(min(self.M * (a + self.alpha0), 700.0))
        sigma = (1 + e1 + e2) / ((1 + e1) * (1 + e2))
        CL_lin = self.CL0 + self.CLa * a
        sa_ = math.sin(a)
        CL = (1 - sigma) * CL_lin + sigma * 2 * math.copysign(1.0, a) * (a != 0) * sa_ * sa_ * math.cos(a)
        CD = (1 - sigma) * (self.CD0 + self.k * CL_lin * CL_lin) + sigma * (self.CD0 + 2 * sa_ * sa_)
        CL = CL * math.cos(beta)
        L, D, Y = qbar * self.S * CL, qbar * self.S * CD, qbar * self.S * self.CYb * beta
        ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)

        k = 0.5 * self.rho
        Fx = -D * ca * cb - Y * ca * sb + L * sa - k * self.CdA[0] * math.sqrt(ub * ub + eps2) * ub
        Fy = -D * sb + Y * cb                    - k * self.CdA[1] * math.sqrt(vb * vb + eps2) * vb
        Fz = -D * sa * cb - Y * sa * sb - L * ca - k * self.CdA[2] * math.sqrt(wb * wb + eps2) * wb - T

        return [vn, ve, vd,
                (r11 * Fx + r12 * Fy + r13 * Fz) / self.m + d[0],
                (r21 * Fx + r22 * Fy + r23 * Fz) / self.m + d[1],
                self.g + (r31 * Fx + r32 * Fy + r33 * Fz) / self.m + d[2],
                phi_dot, theta_dot, psi_dot,
                (u[3] - T) / self.tau_T,
                self.rate_P[0] * (self.rate_max[0] * math.tanh(self.angle_P[0] * (u[0] - phi) / self.rate_max[0]) - phi_dot),
                self.rate_P[1] * (self.rate_max[1] * math.tanh(self.angle_P[1] * (u[1] - theta) / self.rate_max[1]) - theta_dot),
                self.rate_P[2] * (u[2] - psi_dot)]

    def step_point(self, x : np.array, u : np.array, d : np.array, dt : float) -> np.array:
        '''One RK4 step for ONE state (fast path used by the rollout)'''
        x, u, d = x.tolist(), u.tolist(), d.tolist()
        k1 = self._f_point(x, u, d)
        k2 = self._f_point([xi + dt / 2 * ki for xi, ki in zip(x, k1)], u, d)
        k3 = self._f_point([xi + dt / 2 * ki for xi, ki in zip(x, k2)], u, d)
        k4 = self._f_point([xi + dt * ki for xi, ki in zip(x, k3)], u, d)
        return np.array([xi + dt / 6 * (a + 2 * b + 2 * c + e) for xi, a, b, c, e in zip(x, k1, k2, k3, k4)])


def ruiz_scaling(P, A, iterations=10):
    '''Ruiz equilibration (as in OSQP): returns D, E, c so that c D P D and E A D are well scaled'''
    D, E = np.ones(P.shape[0]), np.ones(A.shape[0])
    P_s, A_s = P.copy(), A.copy()
    for _ in range(iterations):
        col = np.maximum(np.max(np.abs(P_s), axis=0), np.max(np.abs(A_s), axis=0))
        d_ = 1 / np.sqrt(np.maximum(col, 1e-4))
        e_ = 1 / np.sqrt(np.maximum(np.max(np.abs(A_s), axis=1), 1e-4))
        P_s = d_[:, None] * P_s * d_[None, :]
        A_s = e_[:, None] * A_s * d_[None, :]
        D, E = D * d_, E * e_
    c = 1 / max(np.mean(np.max(np.abs(P_s), axis=0)), 1e-4)
    return D, E, c


def admm_qp(P, q, A, l, u, x_warm, y_warm, scaling, rho=0.1, max_iter=400, eps=1e-3):
    '''Solves  min 0.5 x'Px + q'x  s.t.  l <= Ax <= u  with ADMM (the OSQP algorithm):
    scaling (D, E, c from ruiz_scaling), over-relaxation and adaptive rho, warm started from x_warm / y_warm.
    Returns (x, y, iterations, status).'''

    n = P.shape[0]
    alpha, sigma = 1.6, 1e-6

    # Scaled problem: P_s = c D P D, A_s = E A D
    D, E, c = scaling
    P_s = c * (D[:, None] * P * D[None, :])
    A_s = E[:, None] * A * D[None, :]
    q_s, l_s, u_s = c * D * q, E * l, E * u

    # Warm start in scaled space
    x = x_warm / D
    z = np.clip(A_s @ x, l_s, u_s)
    y = c * y_warm / E

    kkt = spla.cho_factor(P_s + sigma * np.eye(n) + rho * A_s.T @ A_s)
    status = 'max_iter'
    for it in range(1, max_iter + 1):
        x_t = spla.cho_solve(kkt, sigma * x - q_s + A_s.T @ (rho * z - y))
        z_t = A_s @ x_t
        x = alpha * x_t + (1 - alpha) * x
        z_relax = alpha * z_t + (1 - alpha) * z
        z_new = np.clip(z_relax + y / rho, l_s, u_s)
        y = y + rho * (z_relax - z_new)
        z = z_new

        if it % 10 == 0:
            # Residuals of the unscaled problem
            x_u, y_u = D * x, E * y / c
            Ax, z_u = A @ x_u, z / E
            Px, ATy = P @ x_u, A.T @ y_u
            r_prim = np.max(np.abs(Ax - z_u))
            r_dual = np.max(np.abs(Px + q + ATy))
            scale_p = max(np.max(np.abs(Ax)), np.max(np.abs(z_u)), 1e-10)
            scale_d = max(np.max(np.abs(Px)), np.max(np.abs(ATy)), np.max(np.abs(q)), 1e-10)
            if r_prim < eps * (1 + scale_p) and r_dual < eps * (1 + scale_d):
                status = 'solved'
                break

            # Adaptive rho: rebalance primal vs. dual progress, refactor if it moves a lot
            rho_new = float(np.clip(rho * np.sqrt((r_prim / scale_p) / max(r_dual / scale_d, 1e-10)), 1e-6, 1e6))
            if rho_new > 5 * rho or rho_new < rho / 5:
                rho = rho_new
                kkt = spla.cho_factor(P_s + sigma * np.eye(n) + rho * A_s.T @ A_s)

    return D * x, E * y / c, it, status


class NMPC():
    '''
        Nonlinear MPC (Real-Time Iteration). Build once, then every control step call
        shift(elapsed time) and solve(...).
    '''

    def __init__(self, model : JunebugPointMassModel, dt : float = 0.1, N : int = 20,
                 Qp : tuple = (4.0, 4.0, 6.0), Qv : tuple = (1.0, 1.0, 1.5), Qf : float = 5.0,
                 Rd : tuple = (100.0, 100.0, 5.0, 200.0), w_psidot : float = 0.5, w_psi : float = 1000.0,
                 w_beta : float = 50.0, V_beta : float = 5.0, w_P : float = 1.0,
                 w_s1 : float = 1e3, w_s2 : float = 1e4,
                 a_max : float = None, n_max : float = 2.0, beta_max : float = np.radians(5), V_gate : float = 5.0,
                 v_xy_max : float = 15.0, vz_up : float = 3.0, vz_dn : float = 1.5,
                 lb : np.array = None, ub : np.array = None,
                 n_sqp : int = 1, max_iter : int = 150, eps : float = 1e-3):
        '''Stores the settings (defaults match src/matlab/closed_loop_nmpc.m)'''

        self.model, self.dt, self.N = model, dt, N
        self.Qp, self.Qv, self.Qf = np.array(Qp), np.array(Qv), Qf
        self.Rd = np.array(Rd)
        self.w_psidot, self.w_beta, self.V_beta, self.w_P = w_psidot, w_beta, V_beta, w_P
        self.w_psi = w_psi               # heading-hold weight (scaled by 1 - beta_scale each solve)
        self.w_s1, self.w_s2 = w_s1, w_s2
        self.a_max = model.alpha0 - np.radians(3) if a_max is None else a_max     # 3 deg below stall
        self.n_max, self.beta_max, self.V_gate = n_max, beta_max, V_gate
        self.v_xy_max, self.vz_up, self.vz_dn = v_xy_max, vz_up, vz_dn
        self.lb = np.array([np.radians(-30), np.radians(-30), np.radians(-45), 0.0]) if lb is None else np.asarray(lb, float)
        self.ub = np.array([np.radians(30), np.radians(30), np.radians(45), model.T_max]) if ub is None else np.asarray(ub, float)

        # Total tilt limit on the roll / pitch commands, as an octagon around a circle of radius tilt_max. Without it
        # the separate roll and pitch limits form a square, whose corners allow ~40% more tilt diagonally, and the
        # NMPC learns to yaw the vehicle so it can brake along a diagonal (a big, slow yaw swing after a turn)
        self.tilt_max = min(self.ub[0], self.ub[1], -self.lb[0], -self.lb[1])
        ang = np.arange(8) * np.pi / 4
        self.tilt_H = np.column_stack([np.cos(ang), np.sin(ang)])
        self.n_sqp, self.max_iter, self.eps = n_sqp, max_iter, eps

        # Input-rate scaling: thrust rate is measured in units of hover thrust
        self.u_scale = np.array([1.0, 1.0, 1.0, 1.0 / model.T_hover])

        self.nx, self.nu, self.ns = model.nx, 4, 6
        self.rescale_every = 10          # solves between recomputing the QP scaling
        self.beta_scale = 1.0            # 0..1 multiplier on the sideslip penalty and limit (set in solve)
        self.reset()

        # The rollout uses the model's fast single-state path: check it matches the vectorized model
        x_test = np.array([1.0, -2.0, -50.0, 9.0, 3.0, -1.0, 0.2, -0.15, 0.7, 1.1 * model.T_hover, 0.1, -0.2, 0.3])
        u_test = np.array([0.1, -0.2, 0.3, 0.9 * model.T_hover])
        d_test = np.array([0.1, -0.05, 0.2])
        err = np.max(np.abs(model.step(x_test[:, None], u_test[:, None], d_test, dt)[:, 0] - model.step_point(x_test, u_test, d_test, dt)))
        if err > 1e-9:
            raise RuntimeError(f"NMPC model mismatch: f() and _f_point() differ by {err:.2e}; update both together")

    def reset(self):
        '''Clears the plan and the solver warm start (used when the simulation is reset)'''
        self.U_bar = np.tile(np.array([0.0, 0.0, 0.0, self.model.T_hover]), (self.N, 1))
        self.slack = np.zeros(self.ns * self.N)
        self.y_dual = np.zeros((self.nu + 8 + 7 + self.ns) * self.N)   # box, tilt, soft, slack rows
        self.scaling, self.n_solves = None, 0
        self.X_pred = None
        self.status, self.iters = 'not solved', 0

    def shift(self, elapsed : float):
        '''Moves the stored plan forward by the time since the last solve (warm start)'''
        t_plan = np.arange(self.N) * self.dt
        self.U_bar = np.column_stack([np.interp(t_plan + elapsed, t_plan, self.U_bar[:, i]) for i in range(self.nu)])

    def _rollout(self, x0, U, d):
        X = np.zeros((self.N + 1, self.nx))
        X[0] = x0
        for k in range(self.N):
            X[k + 1] = self.model.step_point(X[k], U[k], d, self.dt)
        return X

    def _dynamics_jacobians(self, X, U, d):
        '''A_k = dF/dx, B_k = dF/du at every horizon point, all by one batched central difference'''
        N, nx, nu = self.N, self.nx, self.nu
        nz = nx + nu
        Z = np.hstack([X[:N], U])                                   # (N, 14)
        h = 1e-6 * np.maximum(1.0, np.abs(Z))                       # (N, 14)
        pert = np.repeat(Z[:, None, :], 2 * nz, axis=1)             # (N, 28, 14)
        idx = np.arange(nz)
        pert[:, idx, idx] += h
        pert[:, nz + idx, idx] -= h
        cols = pert.reshape(-1, nz).T                               # (14, 28N)
        Fp = self.model.step(cols[:nx], cols[nx:], d, self.dt).T.reshape(N, 2 * nz, nx)
        J = (Fp[:, :nz] - Fp[:, nz:]) / (2 * h[:, :, None])         # (N, 14, 10): row j = dF/dz_j
        return np.transpose(J[:, :nx], (0, 2, 1)), np.transpose(J[:, nx:], (0, 2, 1))

    def _aux(self, X):
        '''Sideslip residual and the 7 soft-constraint functions, for state columns X (13, K)'''
        y = self.model.f(X, np.zeros((self.nu, X.shape[1])), np.zeros(3))[1]
        aw, beta, n = y[1], y[2], y[3]
        # The stall and sideslip terms only matter in wing-borne flight, so they are gated by HORIZONTAL speed.
        # (The MATLAB version gates by total airspeed, which also switches them on in a fast vertical climb or
        # descent, where the wing sits near +/-90 deg angle of attack but carries no load.)
        Vh_sq = X[3]**2 + X[4]**2
        g4 = Vh_sq**2 / (Vh_sq**2 + self.V_gate**4)                # ~0 in hover, ~1 above V_gate
        sV = Vh_sq / (Vh_sq + self.V_beta**2)
        # The sideslip penalty and limit are also scaled by beta_scale (set each solve from the COMMANDED speed),
        # so the nose only follows the velocity while the pilot is flying forward, not while braking to a stop
        return np.vstack([np.sqrt(self.w_beta * sV * self.beta_scale) * beta,
                          g4 * (aw - self.a_max),
                          g4 * (-self.a_max - aw),
                          n - self.n_max,
                          self.beta_scale * g4 * (beta**2 - self.beta_max**2),
                          np.sqrt(X[3]**2 + X[4]**2 + 1e-4) - self.v_xy_max,
                          -X[5] - self.vz_up,
                          X[5] - self.vz_dn])

    def _aux_jacobians(self, Xs):
        '''Values and state gradients of _aux at every predicted state Xs (N, 13)'''
        N, nx = Xs.shape
        h = 1e-6 * np.maximum(1.0, np.abs(Xs))
        pert = np.repeat(Xs[:, None, :], 2 * nx + 1, axis=1)        # (N, 21, 10): base, +, -
        idx = np.arange(nx)
        pert[:, 1 + idx, idx] += h
        pert[:, 1 + nx + idx, idx] -= h
        vals = self._aux(pert.reshape(-1, nx).T).T.reshape(N, 2 * nx + 1, -1)
        grad = (vals[:, 1:1 + nx] - vals[:, 1 + nx:]) / (2 * h[:, :, None])   # (N, 10, 8)
        return vals[:, 0], np.transpose(grad, (0, 2, 1))                       # (N, 8), (N, 8, 10)

    def solve(self, x0 : np.array, r : np.array, u_prev : np.array, psidot_ref : float, d : np.array,
              beta_scale : float = 1.0, psi_hold : float = None, roll_max : float = None) -> np.array:
        '''Returns the first input of the optimal plan [phi_c, theta_c, psidot_c, T_c].

        x0          measured state [p; v; phi; theta; psi; T; phi_dot; theta_dot; psi_dot] (13,)
        r           reference [p; v] over the horizon (6, N+1), column 0 = now
        u_prev      last applied input (4,)
        psidot_ref  yaw rate the pilot asks for [rad/s] (followed when the sideslip penalty is weak)
        d           disturbance acceleration estimate, NED (3,)
        beta_scale  0..1 multiplier on the sideslip penalty and limit: 1 = coordinated flight,
                    0 = no sideslip penalty (e.g. while braking to a stop)
        psi_hold    heading to hold now [rad], moving at psidot_ref over the horizon and weighted by
                    w_psi * (1 - beta_scale); None = no heading hold.
                    Without it the NMPC turns the vehicle broadside while stopping, because the fuselage's
                    side drag makes a good airbrake
        roll_max    roll limit for this solve [rad] (e.g. opened up in a turn so the bank can use the wing's
                    lift); it can only widen the roll bound and the total tilt limit, never tighten them.
                    None = the limits given at construction
        '''

        N, nx, nu, ns = self.N, self.nx, self.nu, self.ns
        lb, ub, tilt_max = self.lb.copy(), self.ub.copy(), self.tilt_max
        if roll_max is not None:
            lb[0], ub[0] = min(lb[0], -roll_max), max(ub[0], roll_max)
            tilt_max = max(tilt_max, roll_max)
        self.beta_scale = float(np.clip(beta_scale, 0.0, 1.0))
        w_hold = 0.0 if psi_hold is None else self.w_psi * (1.0 - self.beta_scale)
        nU = nu * N
        U = self.U_bar.copy()

        for _ in range(self.n_sqp):
            # 1. Simulate the nonlinear model along the current plan
            X = self._rollout(x0, U, d)

            # 2. Linearize along it and condense: dX_{k+1} = Gam[k] dU
            A, B = self._dynamics_jacobians(X, U, d)
            Gam = np.zeros((N, nx, N, nu))
            for k in range(N):
                Gam[k, :, k] = B[k]
                if k > 0:
                    Gam[k, :, :k] = np.einsum('ab,bjc->ajc', A[k], Gam[k - 1, :, :k])
            Gam = Gam.reshape(N, nx, nU)

            # 3. Gauss-Newton cost: residuals r_bar + G dU, 14 per horizon step
            aux, aux_grad = self._aux_jacobians(X[1:])
            nr = 14
            G = np.zeros((nr * N, nU))
            r_bar = np.zeros(nr * N)
            sq_Rd = np.sqrt(self.Rd) * self.u_scale
            for k in range(N):
                rows = slice(nr * k, nr * k + nr)
                xk, uk = X[k + 1], U[k]
                u_before = u_prev if k == 0 else U[k - 1]
                w = self.Qf if k == N - 1 else 1.0

                Jx = np.zeros((nr, nx))
                Jx[0:3, 0:3] = np.diag(np.sqrt(w * self.Qp))
                Jx[3:6, 3:6] = np.diag(np.sqrt(w * self.Qv))
                T_s = np.sqrt(xk[9]**2 + 1)                          # smoothed so T < 0 stays real
                Jx[11, 9] = np.sqrt(self.w_P) * 0.75 * (T_s / self.model.T_hover)**(-0.25) * (xk[9] / T_s) / self.model.T_hover
                Jx[12] = aux_grad[k, 0]
                Jx[13, 8] = np.sqrt(w_hold)
                # The held heading moves at the commanded yaw rate over the horizon, so it never fights the yaw stick
                psi_target = 0.0 if psi_hold is None else psi_hold + psidot_ref * (k + 1) * self.dt
                psi_err = 0.0 if psi_hold is None else np.arctan2(np.sin(xk[8] - psi_target), np.cos(xk[8] - psi_target))

                r_k = np.concatenate([np.sqrt(w * self.Qp) * (xk[0:3] - r[0:3, k + 1]),
                                      np.sqrt(w * self.Qv) * (xk[3:6] - r[3:6, k + 1]),
                                      sq_Rd * (uk - u_before),
                                      [np.sqrt(self.w_psidot) * (uk[2] - psidot_ref)],
                                      [np.sqrt(self.w_P) * (T_s / self.model.T_hover)**0.75],
                                      [aux[k, 0]],
                                      [np.sqrt(w_hold) * psi_err]])
                r_bar[rows] = r_k
                G[rows] = Jx @ Gam[k]
                G[nr * k + 6:nr * k + 10, nu * k:nu * k + nu] += np.diag(sq_Rd)
                if k > 0:
                    G[nr * k + 6:nr * k + 10, nu * (k - 1):nu * k] -= np.diag(sq_Rd)
                G[nr * k + 10, nu * k + 2] += np.sqrt(self.w_psidot)

            P = spla.block_diag(2 * G.T @ G + 1e-6 * np.eye(nU), 2 * self.w_s2 * np.eye(ns * N))
            q = np.concatenate([2 * G.T @ r_bar, self.w_s1 * np.ones(ns * N)])

            # 4. Constraints on [dU; slacks]: input box, total tilt, linearized soft constraints, slacks >= 0
            slack_of = [0, 0, 1, 2, 3, 4, 5]                         # constraint j -> slack index
            A_box = np.hstack([np.eye(nU), np.zeros((nU, ns * N))])
            A_tilt = np.zeros((8 * N, nU + ns * N))
            for k in range(N):
                A_tilt[8 * k:8 * k + 8, nu * k:nu * k + 2] = self.tilt_H
            u_tilt = (tilt_max - U[:, 0:2] @ self.tilt_H.T).ravel()
            A_soft = np.zeros((7 * N, nU + ns * N))
            u_soft = np.zeros(7 * N)
            for k in range(N):
                for j in range(7):
                    row = 7 * k + j
                    A_soft[row, :nU] = aux_grad[k, j + 1] @ Gam[k]
                    A_soft[row, nU + ns * k + slack_of[j]] = -1.0
                    u_soft[row] = -aux[k, j + 1]
            A_s = np.hstack([np.zeros((ns * N, nU)), np.eye(ns * N)])
            A_qp = np.vstack([A_box, A_tilt, A_soft, A_s])
            l_qp = np.concatenate([(lb - U).ravel(), np.full(8 * N, -np.inf), np.full(7 * N, -np.inf), np.zeros(ns * N)])
            u_qp = np.concatenate([(ub - U).ravel(), u_tilt, u_soft, np.full(ns * N, np.inf)])

            # 5. Solve for the correction, warm started from the last solve. The QP's structure barely changes
            #    between steps, so its scaling is only recomputed every few solves
            if self.scaling is None or self.n_solves % self.rescale_every == 0:
                self.scaling = ruiz_scaling(P, A_qp)
            self.n_solves += 1
            z_warm = np.concatenate([np.zeros(nU), self.slack])
            z, self.y_dual, self.iters, self.status = admm_qp(P, q, A_qp, l_qp, u_qp, z_warm, self.y_dual, self.scaling,
                                                              max_iter=self.max_iter, eps=self.eps)
            dU = z[:nU]
            self.slack = z[nU:]
            U = U + dU.reshape(N, nu)

        self.U_bar = U
        self.X_pred = X[1:] + (Gam @ dU)                             # linearized prediction of the new plan
        u0 = np.clip(U[0], lb, ub)
        tilt = np.hypot(u0[0], u0[1])                                # ADMM is approximate: enforce the tilt circle
        if tilt > tilt_max:
            u0[0:2] *= tilt_max / tilt
        return u0
