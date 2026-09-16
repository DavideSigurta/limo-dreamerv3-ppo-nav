"""Shared constants for inference on CoppeliaSim.

ALL constants must match reward.py and limo_env.py exactly.
LIDAR_FOV is corrected to 120deg (2pi/3) — the real scene value,
NOT the old Lab5 value of np.pi*0.8 (144deg).
"""

import numpy as np

# ── LiDAR ──────────────────────────────────────────────────────────────────
LIDAR_MAX_DIST = 5.0       # max range in meters
LIDAR_FOV      = 2 * np.pi / 3   # 120 degrees — verified from CoppeliaSim scene
N_LIDAR        = 20        # number of rays

# ── Observation normalization ──────────────────────────────────────────────
DIST_NORM_MAX = 7.0        # max distance for goal distance normalization

# ── Robot ──────────────────────────────────────────────────────────────────
ROBOT_INIT_POS = (-1.7, 0.74, 0.0)   # x, y, theta — from Lab5 scene

# ── Termination ────────────────────────────────────────────────────────────
GOAL_DIST  = 0.1            # meters — robot within this distance = goal reached
CRASH_DIST = 0.05           # meters — min lidar reading below this = crash
                            # 0.05 = 5cm (permissive for CoppeliaSim, avoids false
                            # positives from grazing LiDAR readings; training
                            # env used 0.15 but real scene needs more tolerance)
MAX_STEPS  = 300            # max steps per episode before timeout

# ── Reward ─────────────────────────────────────────────────────────────────
GOAL_BONUS   = 10.0
CRASH_COST   = 10.0
STEP_PENALTY = -0.01

# ── CBF ────────────────────────────────────────────────────────────────────
CBF_LOOKAHEAD = 0.25        # CBF lookahead is the distance ahead of the robot to check for obstacles
CBF_R_SAFE    = 0.15        # CBF safe radius is the minimum distance to obstacles that is considered safe around the lookahead point
CBF_GAMMA     = 5.0         # CBF gamma indicates how rapidly the CBF constraint needs to be satisfied (higher = more aggressive)
CBF_V_MIN     = 0.1         # CBF minimum linear velocity (m/s) — below this, robot is considered stopped
CBF_V_MAX     = 1.0         # CBF maximum linear velocity (m/s) — above this, robot is considered too fast

# ── Default checkpoint paths (relative to project root) ────────────────────
DEFAULT_PPO_CHECKPOINT     = "results/checkpoints_ppo/ppo_limo_final.zip"
DEFAULT_DREAMER_CHECKPOINT = "results/checkpoints_dreamer/LimoCustomEnv_final_60k.pth"
DEFAULT_DREAMER_CONFIG     = "limo-dreamer.yml"

# ── Default scene path (relative to inference/ dir) ────────────────────────
DEFAULT_SCENE = "scenes/hard.ttt"
