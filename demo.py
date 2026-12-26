"""Check the real Franka energy function on one synthetic link, without Isaac Sim."""
from pathlib import Path
from types import SimpleNamespace
import runpy
import torch

module = Path(__file__).parent / "isaaclab/source/physics_reward/physics_reward/tasks/direct/franka_reach/energy_cal.py"
energy = runpy.run_path(str(module))["compute_articulation_energy"]
state = SimpleNamespace(
    default_mass=torch.tensor([[2.]]),
    default_inertia=torch.eye(3).reshape(1, 1, 9),
    body_com_pos_w=torch.tensor([[[0., 0., 1.]]]),
    body_com_lin_vel_w=torch.tensor([[[3., 0., 0.]]]),
    body_com_ang_vel_w=torch.tensor([[[0., 0., 2.]]]),
    body_link_quat_w=torch.tensor([[[1., 0., 0., 0.]]]),
    GRAVITY_VEC_W=torch.tensor([[0., 0., -1.]]),
)
values = energy(SimpleNamespace(data=state, device="cpu"))
for key, expected in {"kinetic_trans": 9., "kinetic_rot": 2., "potential": 19.62, "total": 30.62}.items():
    torch.testing.assert_close(values[key], torch.tensor([expected]))
    print(f"{key} = {values[key].item():.2f} J")
