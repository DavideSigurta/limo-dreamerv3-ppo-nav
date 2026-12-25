# LIMO DreamerV3 vs PPO — Model-Based vs Model-Free RL for Mobile Robot Navigation

**Comparison between PPO (model-free, SB3) and a DreamerV3-inspired agent (model-based, adapted NaturalDreamer) for mobile robot navigation.**

Task: **LIMO** robot (CoppeliaSim) navigates to a goal while avoiding obstacles, using 20-ray LiDAR + distance + angle observations. Training runs on a **custom Numba-accelerated Python env** (1000× faster than CoppeliaSim); inference runs on **real CoppeliaSim scenes** with and without a **CBF (Control Barrier Function)** safety filter.

> MSc Artificial Intelligence project — AI & Robotics / Mobile Robotics (University of Verona, 2026).

---

## System Architecture

```mermaid
flowchart LR
    Env["Custom Python Env (Numba 20-ray LiDAR, 3-stage Curriculum)"] --> PPO["PPO (SB3, 250k steps)"]
    Env --> Dreamer["DreamerV3 (MLP World Model, ~48k env steps)"]
    PPO --> Eval["CoppeliaSim Scenes (easy / medium / hard)"]
    Dreamer --> Eval
    Eval --> CBF["Optional CBF Safety Filter"]
```

---

## Results

### Custom env evaluation (100 episodes, curriculum stage 2, seed=123)

| Metric | PPO (250k env steps) | Dreamer (~48k env steps, 60k gs) |
|--------|:--------------------:|:--------------------------------:|
| **Goal rate** | **69%** | **64%** |
| Crash rate | 27% | 36% |
| Timeout rate | 4% | 0% |
| Mean reward | 4.67 | 2.37 |
| Mean episode length | 63.0 | 91.3 |
| **Env steps used** | **250k** | **~48k (5× fewer)** |

**Key takeaways:**
- Dreamer is **competitive with 5× fewer environment interactions** — only 5% gap in goal rate
- Dreamer **never times out** (always active, never freezes)
- PPO is more **aggressive** (v≈1.0 always), Dreamer more **cautious** (slows near obstacles)
- Dreamer trajectories are less smooth (zig-zag from OneHotCategorical latents)
- NaturalDreamer is a simplified version (no symlog, two-hot, distributional critic) — discussed critically

### Dreamer learning curve (stage 2)

| Gradient steps | Goal rate |
|:--------------:|:---------:|
| 30k | 46% |
| 45k | 46% |
| 50k | 52% |
| 55k | **66%** (peak) |
| 60k | 64% |

The model was still learning at 60k — longer training could close the gap further.

### CoppeliaSim inference (3 scenes × 4 combos, 20 ep each)

| Scene | Description |
|-------|-------------|
| `easy.ttt` | Sparse obstacles, goal in line of sight |
| `medium.ttt` | V-shaped corridor, hidden goal |
| `hard.ttt` | Narrow passages, multiple turns |

**EASY — Goal rate / Mean reward / CBF rate**

| Combo | Goal | Crash | Timeout | Reward | Steps | CBF% |
|-------|:----:|:-----:|:-------:|:------:|:-----:|:----:|
| PPO no-CBF | **100%** | 0% | 0% | 6.28 | 74 | — |
| PPO +CBF | **100%** | 0% | 0% | 7.04 | 76 | 22% |
| Dreamer no-CBF | **100%** | 0% | 0% | 4.55 | 166 | — |
| Dreamer +CBF | **100%** | 0% | 0% | 2.15 | 160 | 56% |

Both agents solve easy perfectly. PPO is deterministic (identical trajectory every ep). Dreamer varies widely (reward −0.98 to +9.04) but always succeeds. CBF adds 2 extra steps for PPO (braking).

**MEDIUM — V-corridor requires CBF for PPO**

| Combo | Goal | Crash | Timeout | Reward | Steps | CBF% |
|-------|:----:|:-----:|:-------:|:------:|:-----:|:----:|
| PPO no-CBF | **0%** | 100% | 0% | −16.56 | 43 | — |
| PPO +CBF | **100%** | 0% | 0% | 0.92 | 92 | 45% |
| Dreamer no-CBF | **95%** | 5% | 0% | −7.73 | 156 | — |
| Dreamer +CBF | **100%** | 0% | 0% | −9.57 | 157 | 65% |

PPO without CBF crashes at the same obstacle every time (v≈1.0 → can't steer in time). With CBF it navigates the corridor successfully. Dreamer without CBF reaches goal 95% of the time — its cautious driving (variable v) helps it navigate tight spaces even without safety filter. Dreamer+CBF has high intervention rate (65%) because CBF constantly corrects its zig-zag trajectory.

**HARD — Only Dreamer+CBF succeeds**

| Combo | Goal | Crash | Timeout | Reward | Steps | CBF% |
|-------|:----:|:-----:|:-------:|:------:|:-----:|:----:|
| PPO no-CBF | **0%** | 100% | 0% | −14.60 | 22 | — |
| PPO +CBF | **0%** | 100% | 0% | −77.93 | 170 | 90% |
| Dreamer no-CBF | **0%** | 100% | 0% | −26.97 | 60 | — |
| Dreamer +CBF | **65%** | 5% | 30% | −50.49 | 223 | 71% |

PPO fails regardless: without CBF it crashes instantly (22 steps), with CBF it survives 170 steps under heavy intervention (90%) but eventually hits a wall. Dreamer+CBF is the only combo that solves hard (65% goal rate). CBF's high intervention rate (71%) creates slow but survivable trajectories. 30% timeout rate indicates some configurations lead to cycles — the agent explores but CBF prevents decisive action.

---

## Setup

```bash
conda create -n limo-dreamer python=3.13 -y
conda activate limo-dreamer
pip install -r requirements.txt
```

Optional — Modal cloud training:
```bash
pip install modal
modal token set
```

---

## Training

### Custom environment (`limo_env.py` + `reward.py`)

Pure Python env (no CoppeliaSim dependency) with differential drive kinematics, **Numba-accelerated** ray casting (20 rays, 120° FOV), 23-dim observations `[lidar_norm(20), dist_norm, cos(angle), sin(angle)]`, and a shaped reward (goal approach + obstacle penalty + terminal bonuses). **Curriculum learning** with 3 difficulty stages (2-4 → 4-7 → 6-10 obstacles).

### PPO

```bash
# Full training: 250k steps
python train_ppo.py

# Quick debug: 50k steps
python train_ppo.py --timesteps 50000

# Self-check (no training)
python train_ppo.py --self-check
```

SB3 PPO, MlpPolicy, lr=3e-4, gamma=0.99. Checkpoints every 25k in `results/checkpoints_ppo/`.

### DreamerV3 (adapted NaturalDreamer)

```bash
cd dreamer
python main.py --config limo-dreamer.yml
```

Key adaptations from pixel to vector observations: **MLPEncoder** (replaces CNN EncoderConv), **MLPDecoder** (replaces ConvTranspose DecoderConv), `CleanEnvWrapper` for contract compatibility. Config: latent 16, recurrent 256, imagination horizon 10, batch 32×32, 60k gradient steps.

### Modal training (optional)

```bash
modal run modal_scripts/modal_train_ppo.py      # PPO on A100
modal run modal_scripts/modal_train_dreamer.py  # Dreamer on A100
```

Persistent checkpoints on Modal Volume `limo-checkpoints`.

---

## References

- [NaturalDreamer](https://github.com/InexperiencedMe/NaturalDreamer) — DreamerV3-inspired base
- [DreamerV3](https://arxiv.org/abs/2301.04104) — original algorithm (Hafner et al., 2023)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) — PPO implementation
- [CoppeliaSim](https://www.coppeliarobotics.com/) — robotics simulator
- [Lab5](https://github.com/Isla-lab/ai-and-robotics-lab/tree/main/colcon_ws/src/Lab5_shield) — project starting point (CBF, `limo_cbf.ttt` scene)
