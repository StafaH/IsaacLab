# MDP2 tasks

Tasks written with MDP2 (`isaaclab_experimental.mdp2`), one folder per task family. Each folder registers its
tasks in `__init__.py` and holds its environment configs, its terms (`mdp.py` or `mdp/`), and its agents
(`agents/`) when it has its own. The tests are in `source/isaaclab_tasks_experimental/test/mdp2`, and
`test_experimental_mdp2_environments.py` builds and steps every task below.

Training commands:

- **train.py**: the RSL-RL entry point of the registry,
  `uv run python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task <id> physics=newton_mjwarp`.
- **mdp2/<script>**: a lean on-device trainer in `scripts/reinforcement_learning/mdp2/`, run as
  `uv run python scripts/reinforcement_learning/mdp2/<script>`; each script's docstring gives its arguments.
- **-**: no trainer; the task is built and stepped by its tests, or evaluates a given policy.

Some tasks read motion clips that the repository does not hold; the `README.md` of their `motions` folder says how
to download them, and their tests skip without them.

## Locomotion and classic control

| Task id | Folder | Training | MDP1 counterpart | Purpose |
|---|---|---|---|---|
| `Isaac-Cartpole-MDP2` | `cartpole` | train.py | `Isaac-Cartpole` | Balance a pole on a cart. |
| `Isaac-Cartpole-Direct-MDP2` | `cartpole` | train.py | `Isaac-Cartpole-Direct` | The direct-workflow cartpole, as an MDP2 task. |
| `Isaac-Ant-MDP2` | `locomotion` | train.py | `Isaac-Ant` | Run forward with the ant. |
| `Isaac-Humanoid-MDP2` | `locomotion` | train.py | `Isaac-Humanoid` | Run forward with the humanoid. |
| `Isaac-Reach-Franka-MDP2` | `reach` | train.py | `Isaac-Reach-Franka` | Reach a commanded end-effector pose. |
| `Isaac-Reach-UR10-MDP2` | `reach` | train.py | `Isaac-Reach-UR10` | Reach a commanded end-effector pose. |
| `IsaacContrib-Velocity-Flat-UnitreeA1-MDP2` | `velocity_a1` | train.py | `IsaacContrib-Velocity-Flat-UnitreeA1` | Track a base velocity on flat ground. |
| `IsaacContrib-Velocity-Flat-AnymalB-MDP2` | `velocity_anymal_b` | train.py | `IsaacContrib-Velocity-Flat-AnymalB` | Track a base velocity on flat ground. |
| `IsaacContrib-Velocity-Flat-AnymalC-MDP2` | `velocity_anymal_c` | train.py | `IsaacContrib-Velocity-Flat-AnymalC` | Track a base velocity on flat ground. |
| `Isaac-Velocity-Flat-AnymalD-MDP2` | `velocity_anymal_d` | train.py | `Isaac-Velocity-Flat-AnymalD` | Track a base velocity on flat ground. |
| `Isaac-Velocity-Flat-Cassie-MDP2` | `velocity_cassie` | train.py | `Isaac-Velocity-Flat-Cassie` | Track a base velocity on flat ground. |
| `Isaac-Velocity-Flat-G1-MDP2` | `velocity_g1` | train.py | `Isaac-Velocity-Flat-G1` | Track a base velocity on flat ground, term for term as MDP1. |
| `IsaacContrib-Velocity-Flat-UnitreeGo1-MDP2` | `velocity_go1` | train.py | `IsaacContrib-Velocity-Flat-UnitreeGo1` | Track a base velocity on flat ground. |
| `Isaac-Velocity-Flat-UnitreeGo2-MDP2` | `velocity_go2` | train.py | `Isaac-Velocity-Flat-UnitreeGo2` | Track a base velocity on flat ground. |
| `Isaac-Velocity-Flat-WalkStand-UnitreeGo2-MDP2` | `velocity_go2` | train.py | - | Walk in some worlds and stand in the others, with one policy. |
| `Isaac-Velocity-Flat-H1-MDP2` | `velocity_h1` | train.py | `Isaac-Velocity-Flat-H1` | Track a base velocity on flat ground. |
| `Isaac-Velocity-Flat-G1-Style-MDP2` | `velocity_style` | mdp2/train_velocity_style.py --robot g1 | `velocity_style_mdp1_baseline.py` | Track velocity in the style of walking clips in half of the worlds. |
| `Isaac-Velocity-Flat-UnitreeGo2-Style-MDP2` | `velocity_style` | mdp2/train_velocity_style.py --robot go2 | `velocity_style_mdp1_baseline.py` | Track velocity in the style of dog clips in half of the worlds. |
| `Isaac-Distillation-Flat-UnitreeGo2-MDP2` | `distillation` | mdp2/train_distillation.py | `mdp1_baselines.py distillation` | Train a privileged teacher and a student in one simulation. |
| `Isaac-Skills-UnitreeGo2-MDP2` | `skills` | mdp2/train_skills.py | `skills_mdp1_baseline.py` | Split the worlds between skills that one policy learns. |

## Motion tracking

| Task id | Folder | Training | MDP1 counterpart | Purpose |
|---|---|---|---|---|
| `Isaac-Tracking-Humanoid-{Walk,Run,Dance}-MDP2` | `tracking_humanoid` | mdp2/train_tracking.py --motion walk | `tracking_mdp1_baseline.py` | Track an AMP clip frame by frame with the 28-DoF humanoid. |
| `Isaac-Tracking-Humanoid-{Backflip,Cartwheel,Hop}-MDP2` | `tracking_humanoid` | mdp2/train_tracking.py --motion backflip | `tracking_mdp1_baseline.py` | Track a converted clip, held in `motions`. |
| `Isaac-Tracking-Humanoid-All-MDP2` | `tracking_humanoid` | train.py | - | Track one of all the clips per world, starting where episodes fail half the time. |
| `Isaac-Tracking-Humanoid-LiveEval-MDP2` | `tracking_humanoid` | train.py, or mdp2/train_tracking_live.py for its split | - | Walk tracking with noise-free evaluation worlds in the training simulation. |
| `Isaac-Tracking-G1-MDP2` | `tracking_humanoid` | mdp2/train_tracking.py --robot g1 | - | Track retargeted LAFAN1 clips with the 29-DoF G1 (downloaded clips). |
| `Isaac-Motion-Tracking-G1-MDP2` | `motion_tracking_g1` | train.py | `Isaac-Motion-Tracking-G1` | MDP1's whole-body G1 tracking on its scene, physics, clip, and agent. |
| `Isaac-Motion-Tracking-G1-MDP2` | `motion_tracking_g1` | train.py `--agent rsl_rl_supermimic_cfg_entry_point presets=state_obs` | `Isaac-Motion-Tracking-G1` (same agent) | The same task trained with SuperMimic, through a world model and its differentiable task. |
| `Isaac-Recovery-Humanoid-Dance-MDP2` | `recovery` | mdp2/train_tracking.py --pushes half | `mdp1_baselines.py recovery` | Track the dance clip, pushed in half of the worlds. |
| `Isaac-RewardSearch-Humanoid-Walk-MDP2` | `reward_search` | mdp2/train_reward_search.py | `mdp1_baselines.py reward_search` | Split the worlds between weightings of the tracking rewards. |
| `Isaac-HIL-Humanoid-Walk-MDP2` | `hil` | mdp2/train_hil.py | `mdp1_baselines.py hil` | Track clips in some worlds and reach goals in their style in the others. |
| `Isaac-Interfaces-G1-MDP2` | `interfaces` | mdp2/train_interfaces.py | - | Track G1 clips through several target interfaces with one policy (downloaded clips). |

## Manipulation

| Task id | Folder | Training | MDP1 counterpart | Purpose |
|---|---|---|---|---|
| `Isaac-Lift-KukaAllegro-MDP2` | `lift_kuka_allegro` | train.py | `Isaac-Lift-KukaAllegro` | Lift objects with a dexterous hand, from reset states the policy solves half the time. |
| `Isaac-Lift-KukaAllegro-Camera-MDP2` | `lift_kuka_allegro` | train.py | `Isaac-Lift-KukaAllegro-Camera` | The lift from a 64x64 base camera image. |
| `Isaac-Lift-Franka-MDP2` | `lift_franka` | train.py | `Isaac-Lift-Franka` | Lift objects with a parallel gripper, from pre-grasp reset states. |
| `Isaac-Manipulation-KukaAllegro-MDP2` | `manipulation` | mdp2/train_manipulation.py | - | Lift and place in split worlds, with one policy. |
| `Isaac-PickPlace-Franka-MDP2` | `pick_place_franka` | - | - | Put a cube on a plate with DROID's cameras and actions, to evaluate VLA policies. |
