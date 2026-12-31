"""
cfd_3d.py — 3D Tetrahedral Finite-Element Incompressible Navier-Stokes / Stokes Solver
======================================================================================
Solves steady 3D incompressible Navier-Stokes flow on unstructured tetrahedral arterial lumen
meshes (such as the CT-segmented LMCA -> LAD + LCx bifurcation of SimVascular VMR `0066_H_CORO_H`)
using the stabilized P1-P1 SUPG/PSPG formulation (Hughes, Franca & Balestra, Comput. Methods
Appl. Mech. Eng. 59:85-99, 1986; Brezzi & Pitkaranta 1984 — the same stabilized finite-element
family used by SimVascular's `svSolver`):

    -mu Laplacian(u) + rho (u . grad) u + grad(p) = 0   in Omega
                                         div(u)   = 0   in Omega
    u = u_in(x)                                         on Gamma_inlet   (Dirichlet parabolic profile)
    u = 0                                               on Gamma_wall    (Dirichlet no-slip)
    (-p I + mu grad(u)) n = -p_out n                    on Gamma_outlet  (natural traction BC)

Provides fast barycentric tetrahedral velocity interpolation (`TetVelocityField3D`) so 5 um
microrobots can be advected and steered directly inside the 3D PDE velocity solution and
cross-validated against the 1D analytical `HemodynamicField`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class CFD3DSolution:
    """Converged 3D finite-element velocity and pressure fields on a tetrahedral mesh."""

    points: np.ndarray          # (N, 3) vertex coordinates (m)
    tets: np.ndarray            # (M, 4) vertex indices
    velocity: np.ndarray        # (N, 3) nodal velocity (m/s)
    pressure: np.ndarray        # (N,) nodal pressure (Pa)
    inlet_flow_m3s: float
    outlet_flows_m3s: dict[str, float]
    mass_balance_rel_error: float
    picard_iterations: int
    picard_rel_change: float


def _tet_gradients_and_volumes(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized computation of signed/positive volumes V_k (M,), shape-function gradients
    grad_phi (M, 4, 3), and element diameters h_k = (6 V_k)^(1/3) (M,) for linear tetrahedra.
    """
    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]

    # Jacobian columns J = [p1 - p0, p2 - p0, p3 - p0] -> shape (M, 3, 3)
    j_mat = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=-1)
    det_j = np.linalg.det(j_mat)
    vol = np.abs(det_j) / 6.0
    if np.any(vol <= 1e-22):
        raise ValueError("Degenerate tetrahedron with near-zero volume encountered in 3D mesh.")

    inv_jt = np.linalg.inv(np.swapaxes(j_mat, 1, 2))  # (M, 3, 3); col i is grad(phi_{i+1})
    g1 = inv_jt[:, :, 0]
    g2 = inv_jt[:, :, 1]
    g3 = inv_jt[:, :, 2]
    g0 = -(g1 + g2 + g3)
    grad_phi = np.stack([g0, g1, g2, g3], axis=1)  # (M, 4, 3)
    h_elem = (6.0 * vol) ** (1.0 / 3.0)
    return vol, grad_phi, h_elem


def parabolic_cap_velocity(
    cap_points: np.ndarray,
    inward_normal: np.ndarray,
    target_flow_m3s: float,
    wall_ref_points: np.ndarray | None = None,
) -> np.ndarray:
    """
    Construct a smooth no-slip Poiseuille-like inflow velocity profile on a planar cross-section cap
    whose surface integral matches `target_flow_m3s`.
    """
    n_vec = np.asarray(inward_normal, dtype=np.float64)
    n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-15)
    if wall_ref_points is not None and len(wall_ref_points) > 0:
        d_wall = cKDTree(wall_ref_points).query(cap_points, k=1)[0]
        r_max = max(float(np.max(d_wall)), 1e-9)
        # Distance-to-rim profile w(x) = d_wall (2 r_max - d_wall) / r_max^2 equals (1 - (r/R)^2) on a circle!
        shape = np.clip((d_wall * (2.0 * r_max - d_wall)) / (r_max**2), 0.0, None)
        area_est = math.pi * (r_max**2)
    else:
        c = np.mean(cap_points, axis=0)
        r = np.linalg.norm(cap_points - c, axis=1)
        r_max = max(float(np.max(r)), 1e-9)
        shape = np.clip(1.0 - (r / (1.02 * r_max)) ** 2, 0.0, None)
        area_est = math.pi * (r_max**2)

    mean_shape = max(float(np.mean(shape)), 1e-12)
    # On an interior-node disk sample with zero rim, mean(1 - rho^2) ~ 0.5 -> v_mean = Q / A
    v_mean = target_flow_m3s / max(area_est, 1e-18)
    v_mag = v_mean * (shape / (0.5 if wall_ref_points is not None else mean_shape))
    return v_mag[:, None] * n_vec[None, :]


def integrate_cap_flux(
    points: np.ndarray,
    boundary_faces: np.ndarray,
    velocity: np.ndarray,
    cap_origin: np.ndarray,
    outward_normal: np.ndarray,
    radius_limit: float = 0.0050,
    plane_tol: float = 3.0e-4,
) -> float:
    """Exact surface integral int_{Gamma_cap} (u . n_out) dS over triangles lying on `cap_origin`."""
    n_out = outward_normal / max(float(np.linalg.norm(outward_normal)), 1e-15)
    p0 = points[boundary_faces[:, 0]]
    p1 = points[boundary_faces[:, 1]]
    p2 = points[boundary_faces[:, 2]]
    centroids = (p0 + p1 + p2) / 3.0
    on_plane = (np.abs((centroids - cap_origin) @ n_out) <= plane_tol) & (
        np.linalg.norm(centroids - cap_origin, axis=1) <= radius_limit
    )
    if not np.any(on_plane):
        return 0.0
    f_sel = boundary_faces[on_plane]
    q0, q1, q2 = points[f_sel[:, 0]], points[f_sel[:, 1]], points[f_sel[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(q1 - q0, q2 - q0), axis=1)
    u_avg = (velocity[f_sel[:, 0]] + velocity[f_sel[:, 1]] + velocity[f_sel[:, 2]]) / 3.0
    return float(np.sum((u_avg @ n_out) * areas))


def _assemble_outlet_traction_rhs(
    points: np.ndarray,
    boundary_faces: np.ndarray,
    cap_origin: np.ndarray,
    outward_normal: np.ndarray,
    pressure_pa: float,
    n_verts: int,
    radius_limit: float = 0.0050,
    plane_tol: float = 3.0e-4,
) -> np.ndarray:
    """Assemble -int_{Gamma_out} p_out phi_a n_out dS into (n_verts, 3) nodal force vector."""
    rhs = np.zeros((n_verts, 3), dtype=np.float64)
    if abs(pressure_pa) <= 1e-15:
        return rhs
    n_out = outward_normal / max(float(np.linalg.norm(outward_normal)), 1e-15)
    p0 = points[boundary_faces[:, 0]]
    p1 = points[boundary_faces[:, 1]]
    p2 = points[boundary_faces[:, 2]]
    centroids = (p0 + p1 + p2) / 3.0
    on_plane = (np.abs((centroids - cap_origin) @ n_out) <= plane_tol) & (
        np.linalg.norm(centroids - cap_origin, axis=1) <= radius_limit
    )
    for tri in boundary_faces[on_plane]:
        area = 0.5 * float(np.linalg.norm(np.cross(points[tri[1]] - points[tri[0]], points[tri[2]] - points[tri[0]])))
        contrib = -(pressure_pa * area / 3.0) * n_out
        for v_id in tri:
            rhs[int(v_id)] += contrib
    return rhs


def solve_navier_stokes_3d(
    points: np.ndarray,
    tets: np.ndarray,
    boundary_faces: np.ndarray,
    wall_nodes: np.ndarray,
    inlet_nodes: np.ndarray,
    inlet_velocity: np.ndarray,
    inlet_cap: tuple[np.ndarray, np.ndarray],
    outlet_caps: dict[str, tuple[np.ndarray, np.ndarray, float]],
    viscosity_pa_s: float = 0.0040,
    density_kg_m3: float = 1060.0,
    max_picard_iters: int = 6,
    picard_tol: float = 1.0e-3,
    relaxation: float = 0.75,
    linear_tol: float = 1.0e-7,
) -> CFD3DSolution:
    """
    Solve steady 3D incompressible Navier-Stokes (or Stokes when `max_picard_iters=1` and `u=0`)
    via Picard Oseen iterations with SUPG + PSPG P1-P1 finite-element stabilization.

    `outlet_caps`: dict mapping outlet name -> `(cap_origin, outward_normal, prescribed_pressure_pa)`.
    """
    n_v = len(points)
    vol, grad_phi, h_elem = _tet_gradients_and_volumes(points, tets)

    # Precompute index pairs (M, 4, 4) -> flattened (16*M,) for fast sparse matrix assembly
    ii = np.repeat(tets, 4, axis=1).ravel()
    jj = np.tile(tets, (1, 4)).ravel()

    # Viscous stiffness K_ab = mu * V_k * (grad_phi_a . grad_phi_b)
    g_dot_g = np.einsum("mij,mkj->mik", grad_phi, grad_phi)  # (M, 4, 4)
    k_vals = (viscosity_pa_s * vol[:, None, None] * g_dot_g).ravel()
    k_visc = sp.coo_matrix((k_vals, (ii, jj)), shape=(n_v, n_v)).tocsr()

    # Gradient blocks G_d: -(V_k / 4) * d(phi_a)/dx_d  (test function is a, pressure is b)
    # Continuity blocks D_d = -G_d^T: +(V_k / 4) * d(phi_b)/dx_d
    g_blocks = []
    d_blocks = []
    for d in range(3):
        gd_elem = np.repeat((-0.25 * vol[:, None]) * grad_phi[:, :, d], 4, axis=1)  # (M, 16)
        g_mat = sp.coo_matrix((gd_elem.ravel(), (ii, jj)), shape=(n_v, n_v)).tocsr()
        g_blocks.append(g_mat)
        d_blocks.append((-g_mat.T).tocsr())

    # Assemble constant outlet pressure traction RHS
    f_mom = np.zeros((n_v, 3), dtype=np.float64)
    for _oname, (p_cap, n_cap, p_out_pa) in outlet_caps.items():
        f_mom += _assemble_outlet_traction_rhs(points, boundary_faces, p_cap, n_cap, p_out_pa, n_v)

    # Rescale inlet_velocity so exact integrated cap flux matches target if needed
    u_cur = np.zeros((n_v, 3), dtype=np.float64)
    p_cur = np.zeros(n_v, dtype=np.float64)

    # Dirichlet velocity DOFs: wall_nodes = 0, inlet_nodes = inlet_velocity
    dir_nodes = np.concatenate([wall_nodes, inlet_nodes])
    dir_vals = np.vstack([np.zeros((len(wall_nodes), 3), dtype=np.float64), inlet_velocity])

    # Build DOF mask over 4 * n_v system: [u_x (0..N-1), u_y (N..2N-1), u_z (2N..3N-1), p (3N..4N-1)]
    total_dofs = 4 * n_v
    is_dir = np.zeros(total_dofs, dtype=bool)
    bc_vec = np.zeros(total_dofs, dtype=np.float64)
    for d in range(3):
        dofs_d = d * n_v + dir_nodes
        is_dir[dofs_d] = True
        bc_vec[dofs_d] = dir_vals[:, d]
    free_dofs = np.flatnonzero(~is_dir)

    rel_change = 1.0
    iters_done = 0
    for it in range(max_picard_iters):
        iters_done = it + 1
        u_elem = np.mean(u_cur[tets], axis=1)  # (M, 3)
        u_mag = np.linalg.norm(u_elem, axis=1)
        tau = 1.0 / np.sqrt(
            (2.0 * density_kg_m3 * u_mag / h_elem) ** 2 + (12.0 * viscosity_pa_s / (h_elem**2)) ** 2
        )

        # u_elem . grad_phi -> (M, 4)
        u_dot_g = np.einsum("mj,mij->mi", u_elem, grad_phi)

        if it == 0 and float(np.max(u_mag)) == 0.0:
            a_mom = k_visc
        else:
            # Convective + SUPG term: rho * V_k * (0.25 * u_dot_g_b + tau * u_dot_g_a * u_dot_g_b)
            conv_elem = density_kg_m3 * vol[:, None, None] * (
                0.25 * u_dot_g[:, None, :] + tau[:, None, None] * (u_dot_g[:, :, None] * u_dot_g[:, None, :])
            )
            c_mat = sp.coo_matrix((conv_elem.ravel(), (ii, jj)), shape=(n_v, n_v)).tocsr()
            a_mom = k_visc + c_mat

        # PSPG pressure Laplacian: tau * V_k * (grad_phi_a . grad_phi_b)
        pspg_vals = (tau[:, None, None] * vol[:, None, None] * g_dot_g).ravel()
        s_pspg = sp.coo_matrix((pspg_vals, (ii, jj)), shape=(n_v, n_v)).tocsr()

        # PSPG convective coupling in continuity: tau * V_k * rho * d(phi_a)/dx_d * (u_elem . grad_phi_b)
        d_eff = []
        for d in range(3):
            if it == 0 and float(np.max(u_mag)) == 0.0:
                d_eff.append(d_blocks[d])
            else:
                pspg_u = (
                    tau[:, None, None]
                    * vol[:, None, None]
                    * density_kg_m3
                    * (grad_phi[:, :, d][:, :, None] * u_dot_g[:, None, :])
                )
                d_eff.append(d_blocks[d] + sp.coo_matrix((pspg_u.ravel(), (ii, jj)), shape=(n_v, n_v)).tocsr())

        # Assemble 4x4 block saddle-point matrix
        # [ A    0    0   Gx ]
        # [ 0    A    0   Gy ]
        # [ 0    0    A   Gz ]
        # [ Dx   Dy   Dz -Sp ]  (negate continuity row or keep positive: A u + G p = f, D u + Sp p = 0)
        # Note: with G = -int grad(v) p and D = +int q div(u) = -G^T, stabilized continuity is:
        #   int q div(u) + sum tau int grad(q) . (rho u.grad(u) + grad(p)) = 0  =>  D_eff u + S_pspg p = 0
        # Wait: let's check sign! In Stokes: A u + G p = f and -G^T u + S_p p = 0 -> eliminating u gives
        #   (G^T A^{-1} G + S_p) p = G^T A^{-1} f, which is symmetric POSITIVE DEFINITE only if the
        #   (4,4) block has the OPPOSITE sign of G^T A^{-1} G when written as [A, G; G^T, -S_p] OR
        #   SAME sign when written as [A, G; -G^T, +S_p]:
        #   Check: -G^T u + S_p p = 0, and u = A^{-1}(f - G p) => -G^T A^{-1} f + (G^T A^{-1} G + S_p) p = 0!
        #   YES!! With D = -G^T (+int q div u) and +S_p p = 0, Schur complement is +(G^T A^{-1} G + S_p), SPD!!
        full_mat = sp.bmat(
            [
                [a_mom, None, None, g_blocks[0]],
                [None, a_mom, None, g_blocks[1]],
                [None, None, a_mom, g_blocks[2]],
                [d_eff[0], d_eff[1], d_eff[2], s_pspg],
            ],
            format="csr",
        )

        rhs_full = np.concatenate([f_mom[:, 0], f_mom[:, 1], f_mom[:, 2], np.zeros(n_v, dtype=np.float64)])
        rhs_free = rhs_full[free_dofs] - full_mat[free_dofs][:, is_dir] @ bc_vec[is_dir]
        a_free = full_mat[free_dofs][:, free_dofs]

        # Jacobi diagonal scaling + SuperLU / LGMRES fallback
        if len(free_dofs) <= 18000:
            sol_free = spla.spsolve(a_free.tocsc(), rhs_free)
        else:
            # Block-preconditioned GMRES: invert momentum block diagonal + pressure PSPG mass/Laplacian
            n_u_free = int(np.sum(free_dofs < 3 * n_v))
            a_uu = a_free[:n_u_free, :n_u_free].tocsc()
            a_pp = a_free[n_u_free:, n_u_free:].tocsc()
            ilu_u = spla.spilu(a_uu, drop_tol=1e-3, fill_factor=8)
            ilu_p = spla.spilu(a_pp, drop_tol=1e-3, fill_factor=8)

            # Upper-triangular block Schur preconditioner for [A_uu, B_up; B_pu, A_pp]
            b_up = a_free[:n_u_free, n_u_free:]

            def _precond(
                v: np.ndarray,
                n_u: int = n_u_free,
                iu=ilu_u,
                ip=ilu_p,
                bu=b_up,
            ) -> np.ndarray:
                vu, vp = v[:n_u], v[n_u:]
                zp = ip.solve(vp)
                zu = iu.solve(vu - bu @ zp)
                return np.concatenate([zu, zp])

            m_op = spla.LinearOperator(a_free.shape, matvec=_precond, dtype=np.float64)
            x0_free = np.concatenate([u_cur[:, 0], u_cur[:, 1], u_cur[:, 2], p_cur])[free_dofs]
            sol_free, info_gmres = spla.lgmres(a_free, rhs_free, x0=x0_free, M=m_op, rtol=linear_tol, maxiter=120)
            if info_gmres != 0:
                sol_free = spla.spsolve(a_free.tocsc(), rhs_free)

        sol = bc_vec.copy()
        sol[free_dofs] = sol_free
        u_new = np.column_stack([sol[:n_v], sol[n_v : 2 * n_v], sol[2 * n_v : 3 * n_v]])
        p_new = sol[3 * n_v :]

        if it > 0:
            u_next = relaxation * u_new + (1.0 - relaxation) * u_cur
            rel_change = float(np.linalg.norm(u_next - u_cur) / max(np.linalg.norm(u_next), 1e-15))
            u_cur = u_next
            p_cur = relaxation * p_new + (1.0 - relaxation) * p_cur
            if rel_change <= picard_tol:
                break
        else:
            u_cur = u_new
            p_cur = p_new
            rel_change = 0.0 if max_picard_iters == 1 else 1.0

    # Compute exact integrated fluxes on inlet and outlet caps
    q_in = -integrate_cap_flux(points, boundary_faces, u_cur, inlet_cap[0], inlet_cap[1])
    q_outs: dict[str, float] = {}
    for oname, (p_cap, n_cap, _p_pa) in outlet_caps.items():
        q_outs[oname] = integrate_cap_flux(points, boundary_faces, u_cur, p_cap, n_cap)
    q_out_sum = sum(q_outs.values())
    mass_err = abs(q_out_sum - q_in) / max(abs(q_in), 1e-18)

    return CFD3DSolution(
        points=points,
        tets=tets,
        velocity=u_cur,
        pressure=p_cur,
        inlet_flow_m3s=q_in,
        outlet_flows_m3s=q_outs,
        mass_balance_rel_error=mass_err,
        picard_iterations=iters_done,
        picard_rel_change=rel_change,
    )


class TetVelocityField3D:
    """Fast 3D barycentric tetrahedral velocity interpolator for microrobot advection."""

    def __init__(self, solution: CFD3DSolution) -> None:
        self.sol = solution
        p = solution.points
        t = solution.tets
        self.centroids = np.mean(p[t], axis=1)
        self.kdtree = cKDTree(self.centroids)
        self.p0 = p[t[:, 0]]
        j_mat = np.stack([p[t[:, 1]] - self.p0, p[t[:, 2]] - self.p0, p[t[:, 3]] - self.p0], axis=-1)
        self.inv_j = np.linalg.inv(j_mat)

    def evaluate(self, pos: np.ndarray, k_candidates: int = 24) -> tuple[np.ndarray, bool]:
        """Return `(velocity_m_s, inside_domain)` at 3D point `pos`."""
        pt = np.asarray(pos, dtype=np.float64).reshape(3)
        _, cand_ids = self.kdtree.query(pt, k=min(k_candidates, len(self.centroids)))
        cand_ids = np.atleast_1d(cand_ids)

        rel = pt[None, :] - self.p0[cand_ids]  # (K, 3)
        b123 = np.einsum("kij,kj->ki", self.inv_j[cand_ids], rel)
        b0 = 1.0 - np.sum(b123, axis=1)
        bary = np.column_stack([b0, b123])  # (K, 4)
        min_b = np.min(bary, axis=1)
        best_loc = int(np.argmax(min_b))
        tet_idx = int(cand_ids[best_loc])
        weights = bary[best_loc]
        inside = bool(min_b[best_loc] >= -1.0e-3)
        weights_clamped = np.clip(weights, 0.0, 1.0)
        w_sum = float(np.sum(weights_clamped))
        if w_sum > 0.0:
            weights_clamped /= w_sum
        vel = weights_clamped @ self.sol.velocity[self.sol.tets[tet_idx]]
        return vel, inside
