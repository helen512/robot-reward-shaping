# Robot reward shaping and safe reinforcement learning

How does a robot learn to reach a target while staying within a safety limit?

This project explores two ways to guide a policy. Reward shaping changes what the policy learns from each step. A control barrier function checks the proposed action and can correct it before execution. To test whether the policy itself learned the limit, compare its behavior with the filter active and with it disabled in simulation.

## One project, two simulation environments

| Environment | What to inspect |
|---|---|
| [Gymnasium and MuJoCo](gymnasium) | Compare [inverted pendulum training](gymnasium/safe_rl/cartpole2_safe_rl.py) with [Reacher action filtering](gymnasium/reacher/reacher_cbf.py) and [reward shaping](gymnasium/reacher/reacher_cbf_reward.py). |
| [Isaac Lab](isaaclab) | Inspect the [Franka energy calculation](isaaclab/source/physics_reward/physics_reward/tasks/direct/franka_reach/energy_cal.py) and the reaching and pushing tasks. |

The environments use different robots and tasks. Evaluate each policy against its own task baseline.

## Check the energy calculation on CPU

With Python and PyTorch installed, run the [example](demo.py).

```sh
python demo.py
```

A synthetic 2 kg link moves at 3 m/s and rotates at 2 rad/s one metre above the reference plane. The test calls the Franka task's energy function and checks each term. Expect 9 J of translation, 2 J of rotation and 19.62 J of potential energy, totaling **30.62 J**.

[Simulation setup and dependencies](EXPERIMENT.md)
