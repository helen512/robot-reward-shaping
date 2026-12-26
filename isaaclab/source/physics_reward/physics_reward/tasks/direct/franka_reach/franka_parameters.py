import argparse
from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="Print Franka parameters.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG

def main():
    # Initialize simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    
    # Spawn robot
    robot_cfg = FRANKA_PANDA_CFG.replace(prim_path="/World/Robot")
    robot = Articulation(robot_cfg)
    
    # Play simulation
    sim.reset()
    
    print("\n" + "="*80)
    print(f"{'Franka Panda Joint Parameters':^80}")
    print("="*80)
    
    joint_names = robot.data.joint_names
    
    for i, name in enumerate(joint_names):
        print(f"\nJoint: {name}")
        print("-" * 40)

        pos_lower = robot.data.joint_pos_limits[0, i, 0].item()
        pos_upper = robot.data.joint_pos_limits[0, i, 1].item()

        # simulation-side velocity / effort limits
        vel_limit = robot.data.joint_vel_limits[0, i].item()
        effort_limit = robot.data.joint_effort_limits[0, i].item()

        default_pos = robot.data.default_joint_pos[0, i].item()

        print(f"  Position Limits: [{pos_lower:.4f}, {pos_upper:.4f}]")
        print(f"  Velocity Limit:  {vel_limit:.4f}")
        print(f"  Max Effort:      {effort_limit:.4f}")
        print(f"  Default Angle:   {default_pos:.4f}")
            
        print("\n" + "="*80)
    print(f"{'Franka Panda Link Masses':^80}")
    print("="*80)
    
    try:
        body_names = robot.data.body_names
        # Try to get masses from the physx view
        if hasattr(robot, 'root_physx_view') and hasattr(robot.root_physx_view, 'get_masses'):
            masses = robot.root_physx_view.get_masses()[0]
            for name, mass in zip(body_names, masses):
                print(f"Link: {name:<25} Mass: {mass.item():.4f} kg")
        else:
            print("Could not find mass information in the robot view.")
    except Exception as e:
        print(f"Could not retrieve masses: {e}")
        
    print("="*80 + "\n")
        
    simulation_app.close()

if __name__ == "__main__":
    main()
