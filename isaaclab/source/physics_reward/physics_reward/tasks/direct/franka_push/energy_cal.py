import torch


def quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternion (w, x, y, z) to rotation matrix.
    q: (..., 4)
    returns: (..., 3, 3)
    """
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(dim=-1)

    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    R = torch.stack(
        [
            ww + xx - yy - zz, 2 * (xy - wz),       2 * (xz + wy),
            2 * (xy + wz),       ww - xx + yy - zz, 2 * (yz - wx),
            2 * (xz - wy),       2 * (yz + wx),     ww - xx - yy + zz,
        ],
        dim=-1,
    )
    return R.reshape(q.shape[:-1] + (3, 3))


def compute_articulation_energy(robot, body_ids=None, gravity_mag: float = 9.81):
    """Compute translational KE, rotational KE, PE, and total energy.

    Args:
        robot: Isaac Lab Articulation
        body_ids: list/tensor of body indices to include. If None, uses all bodies.
        gravity_mag: gravity magnitude in m/s^2

    Returns:
        dict of tensors with shape (num_envs,)
    """
    if body_ids is None:
        body_ids = slice(None)

    # --- masses and inertias
    masses = robot.data.default_mass[:, body_ids].to(robot.device)                      # (N, B)
    inertia_link = robot.data.default_inertia[:, body_ids].reshape(
        *masses.shape, 3, 3
    ).to(robot.device)                                                                  # (N, B, 3, 3)

    # --- kinematic state at each body's COM
    p_com_w = robot.data.body_com_pos_w[:, body_ids]                   # (N, B, 3)
    v_com_w = robot.data.body_com_lin_vel_w[:, body_ids]               # (N, B, 3)
    w_w = robot.data.body_com_ang_vel_w[:, body_ids]                   # (N, B, 3)

    # --- rotate inertia from link frame to world frame
    q_link_w = robot.data.body_link_quat_w[:, body_ids]                # (N, B, 4), wxyz
    R_wl = quat_wxyz_to_rotmat(q_link_w)                               # (N, B, 3, 3)
    inertia_world = R_wl @ inertia_link @ R_wl.transpose(-1, -2)       # (N, B, 3, 3)

    # --- translational kinetic energy: 1/2 m v^2
    T_trans_per_body = 0.5 * masses * torch.sum(v_com_w * v_com_w, dim=-1)   # (N, B)

    # --- rotational kinetic energy: 1/2 w^T I w
    Iw = torch.matmul(inertia_world, w_w.unsqueeze(-1)).squeeze(-1)           # (N, B, 3)
    T_rot_per_body = 0.5 * torch.sum(w_w * Iw, dim=-1)                         # (N, B)

    # --- potential energy: U = - sum m g^T p
    gravity_dir_w = robot.data.GRAVITY_VEC_W.unsqueeze(1).to(robot.device)               # (N, 1, 3), normalized
    U_per_body = -gravity_mag * masses * torch.sum(gravity_dir_w * p_com_w, dim=-1)

    # --- totals
    T_trans = T_trans_per_body.sum(dim=-1)                              # (N,)
    T_rot = T_rot_per_body.sum(dim=-1)                                  # (N,)
    T = T_trans + T_rot
    U = U_per_body.sum(dim=-1)
    E = T + U

    return {
        "kinetic_trans": T_trans,
        "kinetic_rot": T_rot,
        "kinetic": T,
        "potential": U,
        "total": E,
    }
