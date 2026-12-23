# 目录
- [1.IsaacLab3](#1IsaacLab3)
- [2.Lerobot](#2Lerobot)
- [3.Linker-Lerobot](#3Linker-Lerobot)
- [4.TacMind](#4TacMind)
- [5.VLA](#5VLA)



## 1.IsaacLab3
- [Gettting Started With Isaac Lab 3](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/index.html)


<details>
<summary>Gettting Started With IsaacLab</summary>    
### Robot Learning Foundamentals
#### State and Observation
```
Observations: information available to the robot. What is State(robot and environment at a particular monent)? What is the difference between state and observation? ot ~ p(. | st)
Actions: commands that the policy can issue.
Policies: functions that select actions based on observations.
Tasks: descriptions of the environment, goals, and the robot.

MDP
train a teacher policy
train a camera policy

```
- Actions and Commands
```
policy action at
command send to actuator ut
at ~ policy(. | ot), ut = g(at, st)
    for example, action = 0.5, target = 0.5 * scale + initial_position. Then a low-level joint controller convert that target into effort.
st+1 ~ p(. | st, ut) 

two different physical states produce the same observation? Yes    ????
state-based policy and camera-based policy
```
#### Forms of Learning
```
1.监督学习
    Imitation Learning: 监督学习的一种， trajectories = { {obs_t, a_t} }
        Behavior cloning(BC): 有ground truth a_t
2.无监督学习
3.强化学习
sparse reward
reward progress
```
#### Reinforcement Learning
- IsaacLab build upon Gymnasium environment API
```python
observations, info = env.reset()
episode_done = False
while not episode_done:
    actions = policy(observations)
    observations, rewards, terminated, truncated, info = env.step(actions)
    episode_done = terminated or truncated
env.close()
```
- ** Episodes, Transitions, and Rollouts **
```
A transition: (ot, at, r_t+1, o_t+1, terminated_t+1, truncated_t+1), 把策略观察到的，策略做的， 做这个动作会拿到的reward, 为什么交互contunued or neded。

A episode: a sequence of transitions from a reset to a termination/truncation.

A rollout: batch of recent transitions.用来更新策略。 可以不是一条episode, 可以是part of a long episode, several short episodes or an episode boundary folloed by data from a reset.
    do, do, do , end, reset, do, do, do, do
```
- Rewards and Behaviors
```
reward: Gt = r_t+1 + gamma r_t+2 + gamma^2 r_t+3 + ...
theta* = arg max E[G0]
reward shaping: 
```
- Value Functions and Advantage Estimation
```
state-value function: V^pi(st) = E_pi [Gt|st]
action-value function: Q^pi(st, at) = E_pi[Gt|st, at]
the difference between them is the advantage: A^pi(st, at) = Q^pi(st, at) - V^pi(st)
    正的advantage意味着action at会让结果更好。
    负的advantage意味着action at会让结果更差。
poligy-gradient methods:
actor-critic method(比如PPO)
    学习一个critic V_\pi
    Temporal-difference(TD) residual
        delta_t = r_t+1 + gamma V_\pi(s_t+1) - V_\pi(s_t)
        其中r_t+1 + gamma V_\pi(s_t+1)是boostrapped target
```
- Exploration, Training, and Inference
```
exploration(从一个分布中获取action) and exploitation(总选最好的action)
```

- **Learning Loop**
![Learning Loop](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/_images/rl-learning-loop.svg)
```python
actor = initialize_policy_randomly()
critic = initialize_value_function_randomly()
for iteration in range(number_of_iterations):
    rollout = collect_parallel_experience(envs, actor)
    returns, advantages = estimate_returns_and_advantages(rollout, critic)
    update_actor(actor, rollout, advantages)
    update_critic(critic, rollout, returns)
```

#### Proximal Policy Optimization
```
RSL-RL, 它支持PPO实现

Policy optimization uses the resulting rewards to adjust the policy directly: actions associated with useful outcomes become more likely, while actions associated with unhelpful outcomes become less likely. Over many rollouts, the probability distribution shifts toward action sequences that produce greater cumulative return, which should result in better behaviors.
The rollout reflects the policy used to collect it. If the policy is drastically changed during an update, the rollout becomes a poor guide to how the new policy behaves. A large update can also discard useful behavior or reduce exploration before the policy has learned a reliable strategy.
```

- PPO
```
PPO addresses this problem by discouraging each update from changing the policy too abruptly. The result is a sequence of measured updates: collect experience, make useful actions more likely without changing the policy too much, and then collect fresh experience with the updated policy.

思路：
TD residual -> Combine a sequence of TD residuals with GAE(generallized advantage) A^^_t = delta_t + (gamma lambda) delta_t+1 + (gamma lambda)^2 delta_t+2 + ...
The discount factor controls how strongly future outcomes matter. The GAE parameter controls how much information from later steps enters the estimate. Shorter estimates are usually less noisy but depend more on the imperfect critic. Longer estimates use more observed rewards but can vary more between rollouts.

A positive A^^_t means the sampled action did better than the critic expected. The actor should make the action more likely. A negative A^^_t means it did worse than expected, so the actor should make it less likely. The critic is trained to predict the return target, improving the baseline used to evaluate future actions.

Episode endings matter to this calculation. A true terminal state (i.e., success or failure) has no future reward to estimate, so the return does not bootstrap beyond it. A time-limit truncation may still have future value. The environment wrapper and RL library must preserve that distinction.
```
- The Clipped PPO Update
```
ratio(theta) = new policy概率/old policy概率
之前有优化 ratio(theta) * A^^_t, 但这会导致一个batch让策略改变太大。然后就出现PPO-Clip，它 adds a guardrail for this:
```
<img width="489" height="59" alt="image" src="https://github.com/user-attachments/assets/1b410150-372e-46ef-b000-28d5bacd0ac0" />

- 监控什么 ？
```
Smoke Test （A short trial run）
用来验证是否能创建环境， 收集a rollout, run PPO updates, and write a checkpoint>

看Retrun and Reward Terms
看Task Metrics: grasp, lift, insertion and stable-placement success
看KL Divergence
    KL divergence shows how far the updated policy moved from the rollout policy. A sudden increase can indicate an unstable update.
看Entropy and Action Standard Deviation
    Entropy and action standard deviation describe exploration. A rapid collapse can leave the actor stuck; persistently high noise can prevent precise grasping or insertion.
看Value Loss
    Value loss shows how well the critic fits its return targets. A spike can follow a change in behavior, but persistent growth or non-finite values requires investigation.
看Episode Length and Ending Reasons

```

#### Reward Design and Evaluation
```
task-success criterion
reward
reward shaping: approaching, aligning, meshing, seating, effort
penalizes
```
#### Policy Distillation
```
Imagine you train a strong policy in simulation that knows the exact pose of every object. How would you use this policy on a physical robot that only has access to camera images and joint measurements? Policy distillation lets you use the simulation-only policy as a teacher for a new student policy whose observations are available on the physical robot.
```
<img width="1100" height="921" alt="image" src="https://github.com/user-attachments/assets/8b12d96b-471c-4519-ba67-ffb0e41e1624" />
- Distillation Loop
<img width="811" height="726" alt="image" src="https://github.com/user-attachments/assets/dbf6bc5b-f101-4918-934d-c6229b7d6e5d" />


#### Simulation to Reality
```
simulation-to-reality gap, also called reality gap. 
Sim-to-real and sim2real.
Sucessful transfer 取决于robot, sensors, control timing, contact behavior, training conditions, and the performance required.
performance gap. 比如成功率差异
```

- Locate the Gap
```
Dynamics, 
Observations
Actuation and control: motor strength, backlash, command filtering, and control delay change
Task setup: object pose,  geometry, fixtures, and reset accuracy change the situations
```
- Closing the Reality Gap.
```
System identification
Domain randomization
Observation augmentation
Robust policy design
Adaptation or fine-tuning
```

#### Robot Learning Workflows

<img width="1100" height="370" alt="image" src="https://github.com/user-attachments/assets/c8182501-cd79-4f11-98c5-7d5fb0302749" />

### IsaacLab Basics

#### 在windows上安装Isaaclab 3.1.0
```
参考https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html

它推荐使用Automatic setup with uv (recommended) 这个部分。

Linux(WSL2)上具体安装步骤
    以管理员身份打开powershell
    wsl: 连到WSL
    cd到IsaacLab所在源码
    安装uv
        curl -LsSf https://astral.sh/uv/install.sh | sh
        会安装到/home/liangjin/.local/bin
    起一个newton_mjwarp
        uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct physics=newton_mjwarp
    略略略    
```

#### 生成项目
```
uv run isaaclab --new
    会指定生成位置IsaacTest/Test

Create the generated project’s environment with the matching Isaac Lab checkout.
    cd ../IsaacTest/Test
    uv sync

三种Run Simulation方式
    Workstation: uv run isaaclab zero_agent --task IsaacLabTutorial-Balance-Cartpole --num_envs 16 --max_steps 300 --visualizer newton
    headless: uv run isaaclab zero_agent --task IsaacLabTutorial-Balance-Cartpole --num_envs 16 --max_steps 300 --visualizer none
    Browser Viewer: uv run isaaclab zero_agent --task IsaacLabTutorial-Balance-Cartpole --num_envs 16 --max_steps 300 --visualizer Viser  

zero_agent
    uv run isaaclab zero_agent                 \
      --task IsaacLabTutorial-Balance-Cartpole \
      --num_envs 16                            \
      --max_steps 300                          \
      --visualizer newton

Tour the soruce code
    isaac_lab_tutorial
    ├── pyproject.toml
    └── src
        └── isaac_lab_tutorial
            ├── assets
            │   ├── __init__.py
            │   └── data
            └── tasks
                ├── __init__.py
                └── balance
                    ├── config
                    │   └── cartpole
                    │       ├── __init__.py
                    │       ├── agents
                    │       │   └── rsl_rl_ppo_cfg.py
                    │       └── env_cfg.py
                    └── mdp
                        ├── __init__.py
                        └── rewards.py

    config
        <task>
            agents
                rsl_rl_ppo_cfg.py: 定义一个loss函数
            env_cfg.py: 定义绝大多数概念：     
    mdp
        rewards.py

    ManagerBasedRLEnv, the Isaac Lab environment implementation.
    BalanceEnvCfg, the task configuration.
    PPORunnerCfg, the default RSL-RL agent configuration.

    BalancePhysicsCfg defines Newton MJWarp as the default physics backend.
    BalanceSceneCfg creates the ground plane, light, and cartpole articulation.
    ActionsCfg connects actions to the cart’s slider_to_cart joint.
    ObservationsCfg defines policy inputs from joint positions and velocities.
    EventCfg randomizes the cart and pole positions and velocities at reset.
    RewardsCfg defines reward-shaping components for the cartpole.
    TerminationsCfg ends an episode after a time limit or bounds violation.
    BalanceEnvCfg assembles everything into an environment.
```

- 项目结构和各个文件是干嘛的
  - https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/02-isaac-lab-projects.html#tour-the-generated-project

#### Development WOrkflow

#### IsaacLab CLI
```
uv run [uv options] isaaclab <command> [command options] [configuration selectors]
zero_agent, random_agent, benchmark, train, play
The command changes as you move through a task’s lifecycle:
    Start with the zero_agent to check that the task runs without errors.
    Next run random_agent to see how random actions affect the simulation.
    Then use benchmark runtime to measure simulation speed.
    When you’re ready to train a policy, use train.
    Finally, run play to see a saved policy in action.

uv run isaaclab --help
uv run isaaclab <command> --help
uv run python scripts/list_envs.py --show_presets

Run a Short Simulation Check
uv run isaaclab random_agent               \
  --task IsaacLabTutorial-Balance-Cartpole \
  --num_envs 16                            \
  --max_steps 300                          \
  --visualizer newton
```


#### Manager-based Workflows
<img width="1100" height="503" alt="image" src="https://github.com/user-attachments/assets/8cecfd62-aee3-49d6-b213-76570d9c059b" />
<img width="1100" height="503" alt="image" src="https://github.com/user-attachments/assets/87de9daa-5b2a-4f5a-8e5c-2fef076eb139" />

- From Configuration to Runtime: 配置一个Cfg可以找到Runtime环境中的某个子对象，比如关节什么的
```
Find BalanceEnvCfg, the class that inherits from ManagerBasedRLEnvCfg. Its fields assemble the scene, actions, observations, events, rewards, and terminations. Its simulation settings also select BalancePhysicsCfg and set the physics time step and the control decimation (how many physics steps happen for each control step).

Think of these classes as a recipe. When Isaac Lab constructs a ManagerBasedRLEnv object, it follows the recipe: it builds the scene, then creates one manager for each job the task needs.

The scene = BalanceSceneCfg(...) field creates an InteractiveScene, which holds the cartpole and its surroundings. Managers look up named assets in this scene. For example, a term can use the SceneEntityCfg to pick out the cart joint from the robot asset. The configuration below selects the joint that connects the slider to the cart:

SceneEntityCfg("robot", joint_names=["slider_to_cart"])
```

- **Terms Are the Smallest Pieces**
```
每个Manager是从terms构造出来的。
A term is one small, named piece of the task： a single function (or callable class) plus the parameters it needs

Actions: Action Manager
Observations: ObservationsCfg
Events: EventCfg contain reset terms, env_cfg.py中可以去看那些cfg类里有些的注释就是描述成xxx term
Rewards: RewardsCfg combines reward terms. 比如：
    # (1) Constant running reward                                                                                                                                                                                                                                                               alive = RewTerm(func=mdp.is_alive, weight=1.0) , alive是一个RewTerm
Terminations： time_out = DoneTerm(func=mdp.time_out, time_out=True)
```

- How Managers Handle Terms
```
Managers handle their terms through three stages:
Prepare
Execute
Reset
```
- Base and RL Environments
```
ManagerBasedEnv
ManagerBasedRLEnv
command Manager
curriculum manager
```
<img width="1100" height="1144" alt="image" src="https://github.com/user-attachments/assets/7f85a664-8cb7-4225-a2af-4f67edf4f488" />

- Follow One Control Step

<img width="1100" height="1328" alt="image" src="https://github.com/user-attachments/assets/f9c7301f-f590-44c3-8379-3561f27e988d" />

- Default Configuration and Overrides


#### Cartpole Example
- Verify Task Registration
```
confirm that the task is registered and discoverable by Isaac Lab
uv run python scripts/list_envs.py --show_presets

run the generated registration test
    uv run pytest tests/test_registration.py
```
- Testing With the Zero Agent
```
uv run isaaclab zero_agent                 \
  --task IsaacLabTutorial-Balance-Cartpole \
  --num_envs 16                            \
  --max_steps 300                          \
  --visualizer newton
```
- ...
- Recording a Video
```
uv run --with 'moviepy<2'                                \
  isaaclab zero_agent                                    \
  --task IsaacLabTutorial-Balance-Cartpole               \
  --num_envs 16                                          \
  --max_steps 900                                        \
  --visualizer newton                                    \
  --video --video_length 900                             \
  env.seed=123                                           \
  env.sim.default_visualizer_cfg.eye='[14.0,-18.0,13.0]' \
  env.sim.default_visualizer_cfg.lookat='[0.0,0.0,0.8]'  \
  env.sim.default_visualizer_cfg.focal_length=24.0

```

#### CartPole Training
```
uv run isaaclab train
--rl_library rsl_rl selects RSL-RL to perform PPO updates.
--task selects the registered cartpole environment.
--num_envs 64 and --max_iterations 50 set the short run’s size/duration.
--seed 42 sets the random seed.
--run_name cartpole_short labels the saved run.
--visualizer none trains without drawing a live viewer.
```

#### IsaacLab-Arena v0.4
```
这个在lerobot这个开源代码中有使用，看看这个代码是怎么在isaaclab上设计的。 
2025 Isaac Lab-Arena: Composable Environment Creation and Policy Evaluation for Robotics


Workflow	What Arena provides
Author	    Build reusable benchmark environments through modular composition, relational placement, agentic authoring, and controlled variations. Register Arena environments with Isaac Lab for learning and data generation.
Execute	    Evaluate one policy concurrently across thousands of heterogeneous environments on a GPU. Package multiple tasks and policies as experiments that run locally or across nodes through OSMO and a common policy client.
Analyze	    Collect aggregate and per-episode metrics, trace predicate-based subtask progress, and run sensitivity analysis over controlled conditions to see where and why policies fail.

Author      使用Codex和Claude Code作为coding agent，使用Arena仓库中的skill来通过语言描述构造模拟环境。
```

- Usage Example
```python
from isaaclab_arena.assets.asset_registry import AssetRegistry
from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder, ArenaEnvBuilderCfg
from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
from isaaclab_arena.scene.scene import Scene

asset_registry = AssetRegistry()

# Select building blocks
background = asset_registry.get_asset_by_name("kitchen")()
embodiment = asset_registry.get_asset_by_name("franka_ik")()
cracker_box = asset_registry.get_asset_by_name("cracker_box")()
tomato_soup_can = asset_registry.get_asset_by_name("tomato_soup_can")()

# Compose the environment
scene = Scene(assets=[background, cracker_box, tomato_soup_can])
env_cfg = IsaacLabArenaEnvironment(
    name="franka_kitchen_example",
    embodiment=embodiment,
    scene=scene,
)

builder_cfg = ArenaEnvBuilderCfg()
env_builder = ArenaEnvBuilder(env_cfg, builder_cfg)
env = env_builder.make_registered()
env.reset()
Python callers set builder options directly on ArenaEnvBuilderCfg. Runner scripts continue to accept the same options as CLI flags, such as --num_envs 4 --seed 7, and translate them into an ArenaEnvBuilderCfg before building the environment.
```

</details>



### Train a Robot Arm
https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/index.html
```
IsaacLab 3.1.0
SO101 Vial Pick-and-Place
https://github.com/isaac-sim/IsaacLabTutorial
branch learning-path
需要一步步把一些代码加上去
```


## 2.Lerobot
- https://huggingface.co/docs/lerobot/installation?create_venv=conda
```
LeRobot aims to provide models, datasets, and tools for real-world robotics in PyTorch. The goal is to lower the barrier to entry so that everyone can contribute to and benefit from shared datasets and pretrained models.

🤗 A hardware-agnostic, Python-native interface that standardizes control across diverse platforms, from low-cost arms (SO-100) to humanoids.
🤗 A standardized, scalable LeRobotDataset format (Parquet + MP4 or images) hosted on the Hugging Face Hub, enabling efficient storage, streaming and visualization of massive robotic datasets.
🤗 State-of-the-art policies that have been shown to transfer to the real-world ready for training and deployment.
🤗 Comprehensive support for the open-source ecosystem to democratize physical AI.
```

Teleoperate → Record → Train → Deploy



<details>
<summary>Lerobot Get Started</summary>    
### 文档 https://huggingface.co/docs/lerobot/main/en/index
#### Get Started
```
Teleoperate → Record → Train → Deploy

Teleoperate - control the robot yourself (with a leader arm, keyboard, or phone) so it can learn from your movements.
Record - each demonstration is saved as a dataset: synchronized camera video plus the actions you took.
Train - a policy (the neural network that will control the robot) learns to imitate your demonstrations.
Deploy - run the trained policy on the robot and watch it complete the task on its own.
```
#### 安装
https://huggingface.co/docs/lerobot/installation
```
Step 1 ( conda only): Install miniforge
    wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
    bash Miniforge3-$(uname)-$(uname -m).sh
Step 2: Environment Setup
    conda create -y -n lerobot python=3.12
    conda activate lerobot
    conda install evdev -c conda-forge
    conda install ffmpeg -c conda-forge
Step 3: Install LeRobot 
    pip install -e ".[core_scripts]"  # For robot workflows (recording, replaying, calibrate)
    ip install -e ".[training]"      # For training policies
    pip install -e ".[all]"           # Everything (all policies, envs, hardware, dev tools)

Step 4: Extras
    pip install -e ".[evaluation]"
    pip install -e ".[dataset]"
    pip install -e ".[hardware]"
    pip install -e ".[viz]"
    pip install -e ".[dataset_viz]"
```



#### LeRobotDataset v3.0 https://huggingface.co/docs/lerobot/lerobot-dataset-v3
```
LeRobotDataset v3.0 is a standardized format for robot learning data. It provides unified access to multi-modal time-series data, sensorimotor signals and multi‑camera video, as well as rich metadata for indexing, search, and visualization on the Hugging Face Hub.

可在huggingface网页上可视化，比如：https://huggingface.co/spaces/lerobot/visualize_dataset?path=/lerobot/svla_so101_pickplace/episode_0
```

- Lerobot数据集标签页 https://huggingface.co/datasets?other=LeRobot
```
看了一下目前上面有90734个数据集
```

- Lerobot数据集可视化页 数据集可视化 Space（粘贴 repo id 即可看 episode 内容）： https://huggingface.co/spaces/lerobot/visualize_dataset

- 不下载，只读元数据（不下载全部 episode）
```
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

meta = LeRobotDatasetMetadata("lerobot/pusht")
print(meta.repo_id, meta.total_episodes, meta.total_frames)
print(meta.features)

repo_id 的格式就是 HF Hub 的 <namespace>/<dataset-name>，例如：
    lerobot/pusht
```

- 加载成功后数据通常在：~/.cache/huggingface/lerobot/hub/datasets--lerobot--pusht/
```
或由环境变量 HF_LEROBOT_HOME 指定的目录下。WSL 里没设这个变量时就是上面的默认路径。
```


#### 验证代码：数据集、环境、特征
- 仓库导入 + 数据集加载（首次会下载 lerobot/pusht）
```python
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; ds = LeRobotDataset('lerobot/pusht'); print('episodes:', ds.num_episodes, 'frames:', ds.num_frames); print('features:', list(ds.features)); s = ds[0]; print({k: tuple(v.shape) if hasattr(v, 'shape') else v for k, v in s.items()})"


Downloading bytes:                                                                                                                                                                                                                                                 |  0.00B            Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.                                                                                                                  |  0.00B /  0.00B
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.                                                                                    | 0/4 [00:00<?, ?it/s]
Fetching 4 files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 4/4 [00:04<00:00,  1.03s/it]
Download complete: ████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 62.0kB, 36.9kB/s
Reconstruction complete: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████|  115kB /  115kB, 43.3kB/s
Fetching 8 files: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8/8 [00:10<00:00,  1.33s/it]
Download complete: ████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 6.15MB,  518kB/s  episodes: 206 frames: 2565000%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 7.57MB / 7.57MB,  994kB/s
features: ['observation.image', 'observation.state', 'action', 'episode_index', 'frame_index', 'timestamp', 'next.reward', 'next.done', 'next.success', 'index', 'task_index']
{'observation.image': (3, 96, 96), 'observation.state': (2,), 'action': (2,), 'episode_index': (), 'frame_index': (), 'timestamp': (), 'next.reward': (), 'next.done': (), 'next.success': (), 'index': (), 'task_index': (), 'task': 'Push the T-shaped block onto the T-shaped target.'}
Download complete: ████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 6.15MB,  518kB/s
Reconstruction complete: 100%|
```

- 仿真环境创建、reset、step
```
python -c "from lerobot.envs.configs import PushtEnv; from lerobot.envs.factory import make_env; d = make_env(PushtEnv()); env = d['pusht'][0]; obs, info = env.reset(); print('env OK:', type(env).__name__, list(obs.keys()), 'action_space:', env.single_action_space); obs, reward, term, trunc, info = env.step(env.action_space.sample()); print('step OK, reward=', reward, 'info keys=', list(info.keys()))"


gym id 'gym_pusht/PushT-v0' not found, attempting to import 'gym_pusht'...
/home/liangjin/anaconda3/envs/lerobot/lib/python3.12/site-packages/pygame/pkgdata.py:25: UserWarning: pkg_resources is deprecated as an API. See https://setuptools.pypa.io/en/latest/pkg_resources.html. The pkg_resources package is slated for removal as early as 2025-11-30. Refrain from using this package or pin to Setuptools<81.
  from pkg_resources import resource_stream, resource_exists
env OK: SyncVectorEnv ['agent_pos', 'pixels'] action_space: Box(0.0, 512.0, (2,), float32)
step OK, reward= [0.06919466] info keys= ['pos_agent', '_pos_agent', 'vel_agent', '_vel_agent', 'block_pose', '_block_pose', 'goal_pose', '_goal_pose', 'n_contacts', '_n_contacts', 'is_success', '_is_success', 'coverage', '_coverage']
```

- 可选本地可视化
```
lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0
```

#### 验证仿真评测（预训练策略）
```
lerobot-eval \
  --policy.path=lerobot/diffusion_pusht \
  --env.type=pusht \
  --eval.batch_size=1 \
  --eval.n_episodes=2 \
  --policy.use_amp=false \
  --policy.device=cuda

1. 解析配置
2. 设置运行环境
3. 创建 PushT 仿真环境
4. 加载策略和处理管线
5. 进入评测主循环
    因此会跑 2 次 rollout：
    第 1 次：seed = 1000
    第 2 次：seed = 1001
6. 单个 episode 的 rollout 细节
7. 画面渲染与视频保存
8. 计算指标
9. 收尾

最终产物
outputs/eval/YYYY-MM-DD/HH-MM-SS_pusht_diffusion/
├── eval_info.json
└── videos/
    ├── eval_episode_0.mp4
    └── eval_episode_1.mp4

一句话总结：下载模型 → 建 PushT 仿真环境 → 加载模型和归一化管线 → 用 seed 1000/1001 各跑一个最多 300 步的回合 → 每步预处理观测、选动作、执行动作、记录 reward/success → 渲染视频 → 汇总成功率并写 eval_info.json。整个过程中不会重新训练模型，也不会下载 PushT 数据集（评测只依赖模型仓库自带的配置和统计量）。

/home/liangjin/anaconda3/envs/lerobot/lib/python3.12/site-packages/peft/import_utils.py:52: FutureWarning: Support for Transformers < 5.6 is deprecated in PEFT and will be removed in the next release, v1.0. You have Transformers 5.5.4. Please upgrade to Transformers >= 5.6.
  warnings.warn(
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING 2026-12-23 09:31:20 ls/_http.py:993 Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.63k/1.63k [00:00<00:00, 4.98MB/s]
WARNING 2026-12-23 09:31:21 figs/eval.py:69 No job name provided, using 'pusht_diffusion' as job name.
INFO 2026-12-23 09:31:21 bot_eval.py:741 {'env': {'disable_env_checker': True,
         'episode_length': 300,
         'features': {'action': {'shape': (2,),
                                 'type': <FeatureType.ACTION: 'ACTION'>},
                      'agent_pos': {'shape': (2,),
                                    'type': <FeatureType.STATE: 'STATE'>},
                      'pixels': {'shape': (384, 384, 3),
                                 'type': <FeatureType.VISUAL: 'VISUAL'>}},
         'features_map': {'action': 'action',
                          'agent_pos': 'observation.state',
                          'environment_state': 'observation.environment_state',
                          'pixels': 'observation.image'},
         'fps': 10,
         'max_parallel_tasks': 1,
         'obs_type': 'pixels_agent_pos',
         'observation_height': 384,
         'observation_width': 384,
         'render_mode': 'rgb_array',
         'task': 'PushT-v0',
         'visualization_height': 384,
         'visualization_width': 384},
 'eval': {'batch_size': 1,
          'n_episodes': 2,
          'recording': False,
          'recording_private': False,
          'recording_repo_id': None,
          'use_async_envs': True},
 'job_name': 'pusht_diffusion',
 'output_dir': PosixPath('outputs/eval/2026-12-23/09-31-21_pusht_diffusion'),
 'policy': {'beta_end': 0.02,
            'beta_schedule': 'squaredcos_cap_v2',
            'beta_start': 0.0001,
            'clip_sample': True,
            'clip_sample_range': 1.0,
            'compile_mode': 'reduce-overhead',
            'compile_model': False,
            'crop_is_random': True,
            'crop_ratio': 1.0,
            'crop_shape': (84, 84),
            'device': 'cuda',
            'diffusion_step_embed_dim': 128,
            'do_mask_loss_for_padding': False,
            'down_dims': (512, 1024, 2048),
            'drop_n_last_frames': 7,
            'gradient_checkpointing': False,
            'horizon': 16,
            'input_features': {'observation.image': {'shape': (3, 96, 96),
                                                     'type': <FeatureType.VISUAL: 'VISUAL'>},
                               'observation.state': {'shape': (2,),
                                                     'type': <FeatureType.STATE: 'STATE'>}},
            'kernel_size': 5,
            'license': None,
            'n_action_steps': 8,
            'n_groups': 8,
            'n_obs_steps': 2,
            'noise_scheduler_type': 'DDPM',
            'normalization_mapping': {'ACTION': <NormalizationMode.MIN_MAX: 'MIN_MAX'>,
                                      'STATE': <NormalizationMode.MIN_MAX: 'MIN_MAX'>,
                                      'VISUAL': <NormalizationMode.MEAN_STD: 'MEAN_STD'>},
            'num_inference_steps': None,
            'num_train_timesteps': 100,
            'optimizer_betas': (0.95, 0.999),
            'optimizer_eps': 1e-08,
            'optimizer_lr': 0.0001,
            'optimizer_weight_decay': 1e-06,
            'output_features': {'action': {'shape': (2,),
                                           'type': <FeatureType.ACTION: 'ACTION'>}},
            'prediction_type': 'epsilon',
            'pretrained_backbone_weights': None,
            'pretrained_path': PosixPath('lerobot/diffusion_pusht'),
            'pretrained_revision': None,
            'private': None,
            'push_to_hub': True,
            'repo_id': None,
            'resize_shape': None,
            'scheduler_name': 'cosine',
            'scheduler_warmup_steps': 500,
            'spatial_softmax_num_keypoints': 32,
            'tags': None,
            'use_amp': False,
            'use_film_scale_modulation': True,
            'use_group_norm': True,
            'use_peft': False,
            'use_separate_rgb_encoder_per_camera': False,
            'vision_backbone': 'resnet18'},
 'rename_map': {},
 'seed': 1000,
 'trust_remote_code': False}
INFO 2026-12-23 09:31:21 bot_eval.py:750 Output dir: outputs/eval/2026-12-23/09-31-21_pusht_diffusion
INFO 2026-12-23 09:31:21 bot_eval.py:752 Making environment (batch_size=1, async=True).
gym id 'gym_pusht/PushT-v0' not found, attempting to import 'gym_pusht'...
/home/liangjin/anaconda3/envs/lerobot/lib/python3.12/site-packages/pygame/pkgdata.py:25: UserWarning: pkg_resources is deprecated as an API. See https://setuptools.pypa.io/en/latest/pkg_resources.html. The pkg_resources package is slated for removal as early as 2025-11-30. Refrain from using this package or pin to Setuptools<81.
  from pkg_resources import resource_stream, resource_exists
INFO 2026-12-23 09:31:21 bot_eval.py:760 Making policy.
model.safetensors: downloading bytes: █████████▏                                                                                                                                                                                                                   | 43.7MB, 1.18MB/s
model.safetensors: reconstructing file:   0%|                                                                                                                                                                                                             |  0.00B / 1.05GB

```


#### 训练烟测（SmokTest）（200 步） 
```
lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/act_pusht_smoke \
  --job_name=act_pusht_smoke \
  --batch_size=8 \
  --num_workers=0 \
  --steps=200 \
  --save_freq=200 \
  --log_freq=20 \
  --env_eval_freq=0 \
  --wandb.enable=false

1. 解析并校验配置
2. 初始化 Accelerator、日志、随机种子
3. 创建数据集
4. 创建 ACT 策略
5. 创建预/后处理管线
6. 创建优化器和 scheduler
7. 构建 DataLoader
8. 训练主循环（200 步）
9. 保存 checkpoint（step 200）
10. 结束
    push_to_hub
最终产物
outputs/train/act_pusht_smoke/
└── checkpoints/
    ├── 000200/
    │   ├── pretrained_model/
    │   └── training_state/
    └── last -> 000200
一句话总结：下载 lerobot/pusht 数据集和 ResNet18 初始权重 → 从零构建 ACT + 基于数据集统计量的归一化管线 → 用 AdamW 跑 200 个 batch=8 的训练步（每 20 步打日志，不做任何评测）→ 在第 200 步保存完整 checkpoint 到本地目录。接着就可以用 lerobot-eval --policy.path=outputs/train/act_pusht_smoke/checkpoints/000200/pretrained_model --env.type=pusht ... 验证这份 checkpoint。
```

#### 评测刚训练出的 checkpoint
```
lerobot-eval \
  --policy.path=outputs/train/act_pusht_smoke/checkpoints/000200/pretrained_model \
  --env.type=pusht \
  --eval.n_episodes=2 \
  --eval.batch_size=1 \
  --policy.use_amp=false \
  --policy.device=cuda
```

#### 正式训练
```
lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=diffusion \
  --policy.device=cuda \
  --env.type=pusht \
  --output_dir=outputs/train/diffusion_pusht \
  --job_name=diffusion_pusht \
  --batch_size=8 \
  --steps=20000 \
  --save_freq=5000 \
  --log_freq=200 \
  --env_eval_freq=5000 \
  --eval.n_episodes=5 \
  --eval.batch_size=1 \
  --wandb.enable=false
```

#### 可选：MetaWorld / SmolVLA
```
# 先装 SmolVLA 依赖
pip install -e ".[smolvla]"

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.repo_id=你的HF用户名/metaworld_smolvla \
  --policy.input_features=null \
  --policy.output_features=null \
  --dataset.repo_id=lerobot/metaworld_mt50 \
  --env.type=metaworld \
  --env.task=assembly-v3 \
  --policy.device=cuda \
  --output_dir=outputs/train/smolvla_metaworld \
  --job_name=smolvla_metaworld \
  --batch_size=4 \
  --steps=100000 \
  --env_eval_freq=1000 \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --wandb.enable=false

如果你不想上传到 Hugging Face，把 --policy.repo_id=... 换成：
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false \
  --policy.input_features=null \
  --policy.output_features=null \
  --dataset.repo_id=lerobot/metaworld_mt50 \
  --env.type=metaworld \
  --env.task=assembly-v3 \
  --policy.device=cuda \
  --output_dir=outputs/train/smolvla_metaworld \
  --job_name=smolvla_metaworld \
  --batch_size=4 \
  --steps=100000 \
  --env_eval_freq=1000 \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --wandb.enable=false
这个命令成功开始训练。
```


LeRobot 本身**不自带物理仿真引擎**：它的通用层是 Gymnasium 封装（`gymnasium>=1.1.1` 是核心依赖）。具体 benchmark 接入的是各自第三方框架：

| Benchmark | 配置类 | 底层仿真框架 |
|---|---|---|
| LIBERO / LIBERO-plus | `LiberoEnv` | MuJoCo（robosuite 的 `OffScreenRenderEnv`） |
| Meta-World | `MetaworldEnv` | MuJoCo（`metaworld==3.0.0`） |
| RoboCasa | `RobocasaEnv` | MuJoCo + robosuite |
| VLABench | `VLABenchEnv` | MuJoCo / dm_control |
| RoboTwin 2.0 | `RoboTwinEnvConfig` | SAPIEN（非 MuJoCo） |
| RoboMME | `RoboMMEEnv` | ManiSkill / SAPIEN |
| PushT | `PushtEnv`（`gym-pusht`） | pymunk（2D） |
| ALOHA | `AlohaEnv`（`gym-aloha`） | MuJoCo |
| IsaacLab Arena | `IsaaclabArenaEnv` | Isaac Sim / IsaacLab（通过 EnvHub 外部仓库 `nvidia/isaaclab-arena-envs` 加载） |

主仓内主流是 **MuJoCo**，其次是 SAPIEN，IsaacLab/Isaac Sim 目前只是 EnvHub 这一外部评测集成。当前 `main` 没有自研的 `lerobot.sim` 包（`src/lerobot` 下只有 `envs/`）。


- Q: Env/环境的概念其实是包含模拟器的，是吧？
对。在 LeRobot 里，相关概念是分层的：

- **Simulator（物理/渲染引擎）**：MuJoCo、SAPIEN、Isaac Sim、pymunk 等，负责动力学和渲染。
- **gym.Env（环境实例）**：对模拟器加一层 Gymnasium 接口（`reset()`/`step()`、`observation_space`/`action_space`、`info["is_success"]`）。这是"环境"最直接的实现，LeRobot 的 `envs/*.py` 就是这些 wrapper。默认情况下模拟器就在这个 env 内部。
- **EnvConfig（环境配置/工厂）**：`src/lerobot/envs/configs.py` 里注册的 `EnvConfig` 子类，只声明任务、特征、action/state 维度等，并通过 `create_envs()` 或 `hub_path` 创建 `gym.vector.VectorEnv`。
- **EnvHub / HubEnvConfig**：一种特殊 EnvConfig，环境代码不放在本仓，而是从 HF Hub 下载（如 `nvidia/isaaclab-arena-envs`）再加载，相当于把 env（和其背后的模拟器绑定的代码）外置。
- **EnvProcessor**：把 env 输出的观测转成 LeRobot 的 policy 特征格式，不涉及模拟本身。

所以"环境"通常指 gym.Env（包含或调用模拟器），而 `EnvConfig` 是它的配置与创建入口；最底层模拟器可以是独立的、甚至跨进程/需要特定 GPU 环境（如 Isaac Sim）。

</details>





## 3.Linker-Lerobot 
- https://github.com/linkerbot-org/linker-lerobot
基于Lerobot v0.6.1

- 与lerobot v0.6.1的比较
```
已确认：`D:\robots\lerobot` 现在是干净的 `v0.6.1`（`7e241bd630a3719a56157a497ce5d08f244784f1`），与 `provenance/upstream-changes.json` 记录的基线完全一致。之前由于直接使用仓库里的 `v0.6.1` 标签进行对比，结论不变；如果你此前看过对比结果，重新核对后的精确统计如下：

- 上游 v0.6.1：1006 个文件；本仓库 HEAD：1926 个文件。
- 新增 **1248** 个，修改 **210** 个，删除 **328** 个。
- `src/lerobot` 下：
  - 原地修改 **58** 个源码文件（非 md/mdx），另有 **26** 个 `.md/.mdx` 文档被修改；
  - 新增 **108** 个文件（如 `policies/pi05/native_alignment/*`、`policies/rtc/protocol.py`、`utils/training_hooks.py`、`robots/so100_follower/*`、`rl/vine` 等）；
  - 删除 **0** 个——上游核心源码全部保留。
- 新增的 Linker 实现主要在：
  - `src/linker_lerobot/`：407 个文件；
  - `src/lerobot_robot_linker/`、`src/lerobot_camera_linker/`、`src/lerobot_teleoperator_linker/`：3 个插件发现 shim；
  - `tests/linker/`：186 个测试；`web/`：108 个；`scripts/`：113 个；`docs/`：83 个。
- 被删除的 328 个文件全部在 `src/lerobot` 之外，主要是上游文档站 `docs/source/*`、`docker/*`、部分 `tests/` 和 `examples/`、`uv.lock`、`setup.py`，属于为精简仓库而删减的周边内容。
- 被修改的 `src/lerobot` 源码可分为几组：
  - 插件/运行时身份：`utils/import_utils.py`、`__init__.py`、`__version__.py`
  - 训练集成：`utils/training_hooks.py`(新)、`common/train_utils.py`、`configs/train.py`、`scripts/lerobot_train.py`
  - PI05/RTC/推理：`policies/pi05/*`、`policies/rtc/*`、`async_inference/policy_server.py`、`policies/factory.py`
  - 数据与 processor：`datasets/lerobot_dataset.py`、`dataset_writer.py`、`video_utils.py`、`processor/normalize_processor.py`、`tokenizer_processor.py`
  - 共享运行与 RL/设备兼容：`utils/robot_utils.py`、`utils/utils.py`、`rl/*`、`robots/so_follower/robot_kinematic_processor.py`、`teleoperators/*`
- 顶层修改：`pyproject.toml`、`Makefile`、`MANIFEST.in`、`README.md`、`LICENSE`/`SECURITY.md`/`CONTRIBUTING.md`、`.gitignore`、`.github/workflows/*` 等。

也就是说：和 v0.6.1 对齐后，可以明确地看到本仓库的做法是**完整保留上游核心代码，仅在约 58 个上游源文件上做必要改造，再以独立命名空间 `linker_lerobot` + 三个插件 shim 的形式接入灵心巧手相关设备、采集、转换、训练和仿真能力**。
```

-  本仓库对 LeRobot v0.6.1 的修改集中在少数地方，主要建立在它原有的一组**可扩展架构**上。按依赖程度，可以归纳为以下 9 类：

| 上游设计 / 扩展点 | 上游关键位置 | 本仓库如何利用 |
|---|---|---|
| **1. 设备抽象基类 + 配置类绑定设备名** | `src/lerobot/robots/robot.py`、`robots/config.py`、`cameras/camera.py`、`cameras/configs.py`、`teleoperators/teleoperator.py`、`teleoperators/config.py` | 实现 `LinkerArmHandRobot(Robot)`、`Ros2ImageCamera(Camera)`、`LinkerKeyboardTeleop(Teleoperator)`、`LinkerPicoTeleop(Teleoperator)` 等；按上游约定声明 `config_class` / `name` / `observation_features` / `action_features` / `connect` / `get_observation` / `send_action` 等接口；配置类通过 `RobotConfig` / `CameraConfig` / `TeleoperatorConfig` 的 `draccus.ChoiceRegistry` 注册为 `linker_arm_hand`、`ros2_image`、`linker_pico` 等 `.type` 名称 |
| **2. draccus 组合配置 + CLI 解析** | `src/lerobot/robots/config.py:RobotConfig`、`configs/parser.py:382 wrap()`、各 CLI 的 `@dataclass Config` + `@parser.wrap()` | 复用 `--robot.type=... --robot.arm.type=... --robot.hand.type=... --robot.cameras=...` 这种嵌套配置；Linker 自己又套了一层 `ArmConfig` / `HandConfig` ChoiceRegistry；station / teleop / task / simulation 配置均以 JSON/TOML 交给 `draccus.parse` 和 `parser.wrap` 加载；新增 `linker-lerobot-*` 入口并直接复用 `lerobot-*` 标准 CLI |
| **3. 第三方插件自动发现机制** | `src/lerobot/utils/import_utils.py:223 register_third_party_plugins()`（按发行包名前缀 `lerobot_robot_*` / `lerobot_camera_*` / `lerobot_teleoperator_*` 及 policy/env 导入） | 新增三个只做 `import linker_lerobot.*` 的 shim 包 `lerobot_robot_linker`、`lerobot_camera_linker`、`lerobot_teleoperator_linker`，让上游插件导入机制自动触发 Linker 配置类注册；同时扩展出 `lerobot.plugins` entry point 组、包名 `-`→`_` 规范化和 `register_third_party_devices()` 兼容函数（`src/lerobot/utils/import_utils.py:250` 起） |
| **4. `ChoiceRegistry` 到实现的自动工厂** | `src/lerobot/utils/import_utils.py:158 make_device_from_device_class()`：由 `XxxConfig` 推导 `Xxx` 类名并从同一模块附近导入、实例化；上游工厂的 `else` 分支会回退到这里 | 这是 Linker 设备**不需要修改上游 `make_robot_from_config` 等 if/elif 分支**的关键：`LinkerArmHandRobotConfig → LinkerArmHandRobot`、`Ros2ImageCameraConfig → Ros2ImageCamera`、`LinkerGamepadTeleopConfig → LinkerGamepadTeleop` 等按命名约定自动实例化；这也是三个 shim 只需做注册导入的原因 |
| **5. 统一 feature 字典契约** | `Robot.observation_features` / `action_features`，`src/lerobot/lerobot_types.py`（`RobotAction` / `RobotObservation` / `TransitionKey`），`utils/feature_utils.py:47 hw_to_dataset_features()`、`:110 build_dataset_frame()` | `LinkerArmHandRobot` 把臂 + 灵心巧手统一展开成上游 feature 字典（`{side}_arm.*`、`{side}_hand.*`、`{side}_hand.*.force`、EE、图像键），使数据集统计、policy 输入输出、MCAP 转换、校验脚本都直接沿用上游的 feature 构建逻辑；action 仅暴露关节目标，保证 record / convert / train 一致 |
| **6. 可组合、可序列化的 Processor Pipeline** | `src/lerobot/processor/pipeline.py:66 ProcessorStepRegistry`、`:150 ProcessorStep`、`:261 DataProcessorPipeline`、`processor/converters.py`（Transition 与 RobotAction 互转）、`processor/factory.py` | Linker 的动作转换全部做成 `RobotActionProcessorStep` 并注册：`linker_ee_delta_to_joints`、`linker_hand_command`、`linker_safety_clamp`、`linker_fill_missing_targets`（`src/linker_lerobot/processor/*.py`）；在 `processor/factory.py:make_linker_processors()` 组装成上游 `record_loop` 的三条管线（teleop action / robot action / observation）；`DataProcessorPipeline` 继承 `HubMixin`、带 `state_dict`/`from_pretrained`，因此这些步骤还能随 policy 一起持久化和加载 |
| **7. 采集主循环与数据集写入设计** | `scripts/lerobot_record.py:228 record_loop()`（观测→teleop→processor→`send_action`→`add_frame`）、`LeRobotDataset.create()/resume()/add_frame()/save_episode()`、`datasets/dataset_writer.py` 的异步视频编码和分片写入、`datasets/compute_stats.py`、`video_utils.py` | `src/linker_lerobot/recording/session.py` 明确声明其每 tick 逻辑“mirrors `record_loop`”；`ControlLoop` 复用同一 processor 触发和关节目标下发语义；MCAP 与 direct 两种录制模式最终都落到上游 `LeRobotDataset` v3.0 存储、`DatasetWriter` 和统计/视频流程；`convert/lerobot_adapter.py` 通过检查 `LeRobotDataset.create` 签名做版本兼容适配 |
| **8. 策略/训练/异步推理的框架化结构** | `policies/pretrained.py:PreTrainedPolicy`、`policies/factory.py:make_policy()/make_pre_post_processors()`、`configs/train.py:TrainPipelineConfig`、`common/train_utils.py:save_checkpoint()`、`scripts/lerobot_train.py`、`async_inference/policy_server.py:PolicyServer`、`async_inference/helpers.py`、`transport` 的 gRPC/protobuf | Linker 基本不改训练循环骨架，而是在 `TrainPipelineConfig`/`save_checkpoint`/`lerobot_train` 上挂 **training hooks**（新增 `utils/training_hooks.py`，entry point `lerobot.training_hooks:default`）写硬件契约；在 policy 层复用 `make_policy` 和 pre/post processor 机制扩展 PI05 容量、原生对齐、RTC；在 async inference 层沿用 `PolicyServer` 服务和 gRPC 协议，新增 RTC 协商/会话/预热和可注入的 `TelemetrySink` |
| **9. 可选依赖隔离与错误/校准约定** | `pyproject.toml` extras、`utils/import_utils.py:is_package_available()/require_package()`、`utils/errors.py`、`Robot/Teleoperator` 的 `calibration_dir` 约定、`TeleopEvents` | Linker 新增 `ros2`、`web`、`pico`、`linker`、`sim_workbench` 等 extras；所有 ROS/SDK 导入放在函数或类内部以便 mock 和 core 环境运行；沿用上游 `DeviceAlreadyConnectedError`、`DeviceNotConnectedError`、`precise_sleep`、校准目录结构；扩展 `TeleopEvents` 时另建 `teleoperators/contract.py` 而不破坏基类 |

## 上游设计无法覆盖、因此不得不在原地修改的地方

之所以只修改了约 58 个上游源码文件，是因为有几个需求在 v0.6.1 中**没有扩展点**：

1. **插件入口缺少 entry point 组**：只有按包名前缀导入，故在 `import_utils.py` 增加 `lerobot.plugins` 支持。
2. **训练/checkpoint 没有生命周期钩子**：上游没有 `prepare` / `save_checkpoint` 扩展点，故新增 `lerobot.training_hooks` 并改 `train.py`、`train_utils.py`、`lerobot_train.py`。
3. **PI05 / RTC 协议与数值实现耦合在策略内部**：为支持硬件动作容量（灵心巧手关节维度）、OpenPI JAX 对齐、RTC 前缀训练与引导执行，只能直接改 `policies/pi05/*`、`policies/rtc/*`。
4. **异步推理服务没有遥测注入点**：在 `async_inference/policy_server.py` 等加入 `TelemetrySink`。
5. **数据集/媒体管线需要适配 Linker 录制与转换**：直接修改 `lerobot_dataset.py`、`dataset_writer.py`、`video_utils.py`、`compute_stats.py` 等，并增加向后兼容模块。

总体而言，本仓库主要依赖的是 LeRobot v0.6.1 的 **配置驱动 + ChoiceRegistry + 命名约定自动实例化 + 插件自动发现 + feature 字典契约 + Processor Pipeline + LeRobotDataset/Policy/AsyncInference 框架**；它自身则把“灵心巧手”放在同一套 `Robot/Action/Observation` 抽象和上游数据格式之内，因此能够复用 `lerobot-record`、训练、评估和转换生态，只在确实缺少钩子的策略、训练和推理内部做最小侵入修改。



- 代码结构图
<img width="2700" height="2340" alt="code-structure" src="https://github.com/user-attachments/assets/4670b411-90f8-49e6-9986-e6f137bcb879" />


## 4.TacMind









## 5.VLA

### 1.GR00T-N1 
短时程桌面操作、VLM骨干不够强、合成数据仍然难兼顾多样性与物理真实
```
输入：机器人状态 qt + 图像观测 + 语言指令  →  输出：电机动作序列
VLA 采用双系统：System 2 为冻结/预训练 Eagle-2 VLM；System 1 为 DiT + 动作流匹配（flow matching）。
System 2 · 视觉语言推理（10 Hz）
    Eagle-2 = SmolLM2 + SigLIP-2 图像编码器。
    图像 224×224，pixel shuffle → 每帧 64 个图像 token。
  图像 + 文本经 LLM 编码，输出 φt（语言-视觉特征）。
System 1 · 动作生成（120 Hz）
  DiT 处理本体状态与带噪动作；交叉注意力条件于 φt。
    每本体一个状态/动作编码器 MLP → 共享嵌入；动作解码器 MLP → 本体动作。
    动作流匹配迭代去噪，输出闭环电机动作。

System 2：Eagle-2 视觉语言模型
    Eagle-2 在大规模互联网数据上预训练，由 SmolLM2 LLM + SigLIP-2 图像编码器微调而来。
    图像编码分辨率 224 × 224，经 pixel shuffle 得到每帧 64 个图像 token 嵌入。
    图像与文本在 LLM 中联合编码；训练时语言组件冻结，按视觉-语言的 chat 格式输入。
    关键发现：取 LLM 的中间层（第 12 层）而非最后一层特征，推理更快且下游策略成功率更高。
  输出 φt ∈ ℝB×L×d，供 System 1 的 DiT 交叉注意力使用。

System 1：DiT 与动作流匹配
  DiT：交替的交叉注意力（条件于 φt）与自注意力（作用于带噪动作与状态嵌入 qt）。
  对真值动作块 At、流时间 τ ∈ [0,1]、噪声 ε ~ N(0, I)，构造带噪动作：
  流匹配损失（拟合去噪向量场 ε − At）：
  Lfm(θ) = Eτ[ ‖ Vθ(φt, Atτ, qt) − (ε − At) ‖² ]   (Eq. 1)
   采样：p(τ) = Beta((s − τ)/s ; 1.5, 1)，s = 0.999。
  推理：K 步欧拉积分（K = 4）
  Atτ+1/K = Atτ + (1/K) · Vθ(φt, Atτ, qt)
  从 At0 ~ N(0, I) 出发迭代去噪；最后经本体动作解码器 MLP 输出电机动作。


数据金字塔与潜动作 / IDM

神经轨迹：视频生成扩充真机数据

仿真轨迹：DexMimicGen 自动生成
  动机：同时控制双臂 + 灵巧手的人形真机数据采集极贵；仿真生成是实用替代。
  流程：少量人类示范 → 分解为物体中心子任务 → 变换到新环境（对齐物体位姿）→ 插值执行 → 仅保留成功轨迹。
  规模：约 780,000 条仿真轨迹 ≈ 6,500 小时（约 9 个月）人类示范，仅用 11 小时生成。
  作用：以极低人力成本补足中层的合成数据，提升鲁棒性与覆盖。

训练：预训练 / 后训练 / 基础设施

总结与局限
  双系统VLA       数据金字塔     跨本体 + 开放

局限与未来工作
  当前聚焦短时程桌面操作；未来扩展长时程 loco-manipulation（需硬件/架构/数据共同进步）。
  更强 VLM 骨干可提升空间推理、语言理解与适应性。
  合成数据仍难兼顾多样性与物理真实；需改进视频生成/轨迹合成以丰富数据金字塔。
```

- Questions for AI
```
1. DiT + 动作流匹配(flow matching) 是否为目前主流
2. System2 图像224 x 224分辨率是不是太低了。另外每帧64个图像token意味着画面中的内容只有64维表示？
3. SmolLM2 + SigLIP-2 图像编码器 这里你觉得是否会影响下游微调做精细化操作？ 比如插钥匙到钥匙孔，如何精确定位钥匙孔？
4. DiT 流匹配 拟合去噪向量场,为什么是拟合？
5. GR00T N1的训练数据形式是怎么的？
6. 数据金字塔与潜动作/IDM 是啥？
7. 为什么要在全部 88 小时内部遥操数据上微调 image-to-video 生成模型，用已有初始帧 + 新语言提示生成视频？
8.为啥关键结果那一页仿真部分和真机GR-1部分对比的维度不同？另外为啥仿真下的平均成功率明显低于真机平均成功率。
9.与BC Transformer和Diffusion Policy对比时是怎么对比的？
```
