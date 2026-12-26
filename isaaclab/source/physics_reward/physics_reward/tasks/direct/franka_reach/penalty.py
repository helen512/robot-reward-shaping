"""Joint-constraint penalty functions.

Reference: ``franka_reach_nolimit_paper/joint_constraint.md``.

The joint-position, joint-velocity and joint-torque constraints are mapped to a
common *normalized* coordinate ``x`` where ``|x| = 1`` at the constraint limit:

* position:  ``x = (theta - center) / half_range``  (``center``/``half_range``
  from the two-sided, possibly asymmetric limits) -> ``x = -1`` at the lower
  limit, ``x = +1`` at the upper limit.
* velocity:  ``x = vel / vel_limit``  (symmetric) -> ``x = +/-1`` at +/- limit.
* torque:    ``x = tau / effort_limit``  (symmetric) -> ``x = +/-1`` at +/- limit.

The penalty ``phi(x) >= 0`` turns on only once ``|x|`` exceeds ``start`` (e.g.
0.95 of the limit) and is exactly 0 below it, so the penalty "starts" at the
chosen fraction of the constraint for every penalty form.

Four forms are provided (selected by ``penalty_type``):

* ``"linear"``    : ``[|x| - start]_+``
* ``"quadratic"`` : ``[|x| - start]_+ ** 2``
* ``"log"``       : logarithmic barrier ``[log((1 - start) / (1 - |x|))]_+``
                    (shifted to be 0 at the start point, clamped by a margin so
                    it does not diverge exactly at the limit)
* ``"softplus"``  : ``[softplus(beta * (|x| - 1)) - softplus(beta * (start - 1))]_+``

The scaling factor ``lambda`` is chosen (in the env) so that ``phi`` evaluated
at the constraint limit (``phi_ref``, see :func:`penalty_phi_ref`) has a
magnitude comparable to the maximum possible contribution of the remaining
reward terms: ``lambda = (R_energy_max + dR_task_max) / phi_ref``.
"""

import math

import torch
import torch.nn.functional as F

PENALTY_TYPES = ("linear", "quadratic", "log", "softplus")


def normalized_position(theta: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Normalize joint position to ``[-1, 1]`` using two-sided (asymmetric) limits."""
    center = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower)
    return (theta - center) / half.clamp_min(1e-9)


def normalized_velocity(vel: torch.Tensor, vel_limit: torch.Tensor) -> torch.Tensor:
    """Normalize joint velocity to ``[-1, 1]`` using the symmetric velocity limit."""
    return vel / vel_limit.clamp_min(1e-9)


def normalized_torque(torque: torch.Tensor, torque_limit: torch.Tensor) -> torch.Tensor:
    """Normalize joint torque to ``[-1, 1]`` using the symmetric effort limit."""
    return torque / torque_limit.clamp_min(1e-9)


def penalty_phi(
    x: torch.Tensor,
    start: float,
    penalty_type: str,
    barrier_margin: float = 1e-3,
    softplus_beta: float = 20.0,
) -> torch.Tensor:
    """Per-element penalty ``phi(x) >= 0``, zero for ``|x| <= start``.

    Uses ``|x|`` so both sides of the constraint are penalized symmetrically.
    """
    ax = x.abs()
    # normalized amount past the "start" point (0 below start)
    excess = (ax - start).clamp_min(0.0)

    if penalty_type == "linear":
        return excess
    if penalty_type == "quadratic":
        return excess * excess
    if penalty_type == "log":
        # distance to the limit in normalized units, clamped so -log() stays finite
        # (also handles |x| >= 1, i.e. an actual violation).
        d = (1.0 - ax).clamp_min(barrier_margin)
        phi = torch.log((1.0 - start) / d)
        return phi.clamp_min(0.0)
    if penalty_type == "softplus":
        sp = F.softplus(softplus_beta * (ax - 1.0))
        sp_start = math.log1p(math.exp(softplus_beta * (start - 1.0)))
        return (sp - sp_start).clamp_min(0.0)
    raise ValueError(f"unknown penalty_type: {penalty_type!r} (expected one of {PENALTY_TYPES})")


def penalty_phi_ref(
    start: float,
    penalty_type: str,
    barrier_margin: float = 1e-3,
    softplus_beta: float = 20.0,
) -> float:
    """Reference penalty value ``phi_ref`` at the constraint limit (``|x| = 1``).

    For the log barrier the limit is approached to within ``barrier_margin``
    (it diverges exactly at ``|x| = 1``). Used to scale ``lambda``.
    """
    if penalty_type == "linear":
        return 1.0 - start
    if penalty_type == "quadratic":
        return (1.0 - start) ** 2
    if penalty_type == "log":
        return math.log((1.0 - start) / barrier_margin)
    if penalty_type == "softplus":
        sp_limit = math.log1p(math.exp(0.0))                       # |x| = 1
        sp_start = math.log1p(math.exp(softplus_beta * (start - 1.0)))  # |x| = start
        return sp_limit - sp_start
    raise ValueError(f"unknown penalty_type: {penalty_type!r} (expected one of {PENALTY_TYPES})")
