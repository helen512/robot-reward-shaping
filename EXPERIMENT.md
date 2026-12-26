# Simulation setup

The CPU example is independent of the training environments. The two training paths require separate environments and have not been rerun for this snapshot.

## Gymnasium / MuJoCo

Run from `gymnasium/`. The Reacher environment uses Gymnasium Robotics, MuJoCo, Stable-Baselines3, PyTorch, CVXPY, SciPy, pandas, NumPy and Matplotlib. Start with [Reacher-v5](gymnasium/reacher/reacher_cbf.py) to inspect where the action changes. Compare training with evaluation after removing that intervention.

The [cart safety comparison](gymnasium/safe_rl/cartpole2_safe_rl.py) uses InvertedPendulum-v4, TensorFlow v1 compatibility and a separate Safety Starter Agents checkout in `gymnasium/safety-starter-agents/`. The original local dependency and its modifications are excluded. Some exploratory scripts also require the external model_base_env package. The retrieval experiments in `rag/` require an independently supplied literature index and may call paid APIs. No keys, documents or vector database are included.

## Isaac Lab

Use an Isaac Lab environment with Isaac Sim and RSL-RL. From the repository root, install the extension and list its tasks before selecting a training run.

```sh
cd isaaclab
python -m pip install -e source/physics_reward
python scripts/list_envs.py
python scripts/rsl_rl/train.py --task Template-Franka-Reach-OperationalSpace-Direct-v0 --headless
```

The extension builds on the Isaac Lab project template. Upstream copyright and SPDX notices remain in the source. Check the robot assets and simulation version before training.
