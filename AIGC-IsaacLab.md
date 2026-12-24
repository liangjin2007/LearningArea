# 目录

- [1.IsaacLab3_Basics](#1IsaacLab3_Basics)
- [2.Train_a_Robot_Arm](#2Train_a_Robot_Arm)
- [3.Transfer_Policies_From_Simulation_to_Reality](3.Transfer_Policies_From_Simulation_to_Reality)

## 1.IsaacLab3_Basics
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



## 2.Train_a_Robot_Arm
https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/index.html
<img width="332" height="282" alt="image" src="https://github.com/user-attachments/assets/dea54373-5290-4278-b475-971e6182c1fd" />
<img width="1100" height="370" alt="image" src="https://github.com/user-attachments/assets/303473aa-0513-45bc-9177-c31b379d475b" />

```
IsaacLab 3.1.0
SO101 Vial Pick-and-Place task
源码 https://github.com/isaac-sim/IsaacLabTutorial
branch learning-path 基础脚手架， 需要一步步把一些代码加上去
我还是直接选择 git checkout so101-reference 这个是已经把需要的代码加上了的branch。
uv run --extra video
uv run --extra ovrtx
uv run --extra wandb

```




## 3.Transfer_Policies_From_Simulation_to_Reality
- https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transfer-policies-from-simulation-to-reality/index.html
<img width="323" height="433" alt="image" src="https://github.com/user-attachments/assets/c2f1a1ee-36c8-4005-a030-4a741f7a4b19" />

- https://aws.amazon.com/cn/blogs/china/lerobot-robotic-arm-end-to-end-guide-from-data-collection-cloud-training-to-edge-inference/
- https://github.com/StoneT2000/lerobot-sim2real
- https://github.com/StoneT2000/lerobot-sim2real/blob/main/docs/zero_shot_rgb_sim2real.md
- https://develop.realman-robotics.com/robot/demo/python/simpleProcess/
