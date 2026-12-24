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
<img width="4096" height="2847" alt="image" src="https://github.com/user-attachments/assets/87120c46-e000-487a-b57b-750dd3eebb62" />


### Project Setup and SO-101 Robot
<details>
<summary>项目设置步骤</summary>    

```
环境：IsaacLab 3.1.0
任务： SO101 Vial Pick-and-Place task
源码： https://github.com/isaac-sim/IsaacLabTutorial

branch learning-path 基础脚手架， 需要一步步把一些代码加上去
branch so101-reference git checkout so101-reference 这个是已经把需要的代码加上了的branch。

// 安装extra包
uv run --extra video
uv run --extra ovrtx
uv run --extra wandb

// 缺scripts/list_envs.py:   cp ~/Desktop/IsaacTest/Test/scripts/list_envs.py ./scripts/list_envs.py
执行list_envs.py查询任务
uv run python scripts/list_envs.py --show_presets
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg:SO101VialEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.place_vial.config.so101.camera_env_cfg:SO101VialCameraEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:InspectEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:BaseEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:BalanceEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:BalanceHeadEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:TrackingEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:WalkEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:LessSlipEnvCfg
[INFO]: Parsing configuration from: isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:RoughEnvCfg
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
|                                                                                                     Available Environments in Isaac Lab                                                                                                      |
+--------+---------------------------------------+---------------------------------+--------------------------------------------------------------------------------------+--------------+-----------------------------------------------------+
| S. No. | Task Name                             | Entry Point                     | Config                                                                               | RL Libraries | Presets                                             |
+--------+---------------------------------------+---------------------------------+--------------------------------------------------------------------------------------+--------------+-----------------------------------------------------+
|   1    | IsaacTutorial-Place-Vial-SO101        | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg:SO101VialEnvCfg              | rsl_rl       | physics: newton_mjwarp, physx                       |
|        |                                       |                                 |                                                                                      |              | domain: newton_mjwarp, physx, sim2real              |
|   2    | IsaacTutorial-Place-Vial-SO101-Camera | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.place_vial.config.so101.camera_env_cfg:SO101VialCameraEnvCfg | rsl_rl       | physics: newton_mjwarp, physx                       |
|        |                                       |                                 |                                                                                      |              | renderer: isaacsim_rtx, newton_renderer, ovrtx, rtx |
|        |                                       |                                 |                                                                                      |              | domain: newton_mjwarp, physx, sim2real              |
|   3    | Course-Microduck-Inspect-v0           | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:InspectEnvCfg              | rsl_rl       | domain: backlash                                    |
|   4    | Course-Microduck-Passive-v0           | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:BaseEnvCfg                 | rsl_rl       | domain: backlash                                    |
|   5    | Course-Microduck-Balance-v0           | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:BalanceEnvCfg              | rsl_rl       | domain: backlash                                    |
|   6    | Course-Microduck-BalanceHead-v0       | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:BalanceHeadEnvCfg          | rsl_rl       | domain: backlash                                    |
|   7    | Course-Microduck-Track-v0             | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:TrackingEnvCfg             | rsl_rl       | domain: backlash                                    |
|   8    | Course-Microduck-Walk-v0              | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:WalkEnvCfg                 | rsl_rl       | domain: backlash                                    |
|   9    | Course-Microduck-LessSlip-v0          | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:LessSlipEnvCfg             | rsl_rl       | domain: backlash                                    |
|   10   | Course-Microduck-Rough-v0             | isaaclab.envs:ManagerBasedRLEnv | isaaclab_tutorial.tasks.velocity.config.microduck.env_cfg:RoughEnvCfg                | rsl_rl       | domain: backlash                                    |
+--------+---------------------------------------+---------------------------------+--------------------------------------------------------------------------------------+--------------+-----------------------------------------------------+


Inspect the Robot

    uv run --extra video isaaclab zero_agent \
      --task IsaacTutorial-Place-Vial-SO101 \
      --num_envs 1 \
      --max_steps 120 \
      --video --video_length 120 \
      --visualizer newton_gl \
      presets=newton_mjwarp
    结果:
    [INFO] Curriculum Manager:  <CurriculumManager> contains 0 active terms.
    +-------------------------+
    | Active Curriculum Terms |
    +-------------+-----------+
    |    Index    | Name      |
    +-------------+-----------+
    +-------------+-----------+
    
    [INFO]: Completed setting up the environment...
    [INFO]: Gym observation space: Dict('critic': Box(-inf, inf, (1, 63), float32), 'policy': Box(-inf, inf, (1, 60), float32))
    [INFO]: Gym action space: Box(-inf, inf, (1, 6), float32)
    [INFO] Zero agent is running, press Ctrl+C to exit...
    CUDA graph took: Last: 0.301612 s, Mean: 0.301612 s, Std: 0.000000 s, N: 1
    Warp CUDA error 304: OS call failed or operation not supported on this OS (in function wp_cuda_graphics_register_gl_buffer, /builds/omniverse/warp/warp/native/warp.cu:5777)
    Warp UserWarning: Could not register GL buffer since CUDA/OpenGL interoperability is not available. Falling back to copy operations between the Warp array and the OpenGL buffer.
    
    具体上面这些维度的具体解释：
        env.observation_space 打印的是 Gymnasium 的空间定义（space schema），不是实际观测值：
        Dict(
          'critic': Box(-inf, inf, (1, 63), float32),
          'policy': Box(-inf, inf, (1, 60), float32)
        )
        逐项解释：
        - Dict：任务在 ObservationsCfg 里定义了两个观测组：policy 和 critic，所以环境观测空间是字典。
        - policy：给 actor 用的观测。
        - critic：给训练时 critic 用的特权观测，比 policy 多一个 3 维的 jaw_contact_flags（夹爪接触标志），所以是 60 + 3 = 63 维。
        - Box(-inf, inf, (1, 60), float32)：表示每个观测组的观测是一个 60 维 float32 向量，取值范围未设上下界（Isaac Lab manager-based env 默认统一用 low=-inf, high=inf 的 Box）。
        - 开头的 1：来自 --num_envs 1。因为观测空间按 batch 维度打包，所以 shape 是 (num_envs, obs_dim) = (1, 60)。如果 --num_envs 1024，就会显示 (1024, 60)。
        - 为什么是 Box 而不是 Tensor：Gymnasium 观测空间只有 Box/Dict/Tuple/Discrete 等标准类型；连续向量观测总是用 Box 表示。真实跑起来 env.step() 返回的观测是对应形状的 PyTorch tensor，而不是空间对象。

  Video存哪去了。./logs/...
```



### Vial and Rack Scene
```
修改SO101SceneCfg来
    添加动态对象vial and rack
    添加静态对象desk
    添加contact sensors
添加启动startup事件，留着actions为空，下一课处理。
event -> 修改vial的质量，变化质量用来做domain randomization(Sim to Ready)
翻译成中文看起来更快
```
### Running Simple Agents （zero_agent和random_agent）
```
场景中现在有机器人、小瓶和试管架。在训练策略之前，我们先为机器人添加动作空间，并检查环境能否执行步进（step）和重置（reset）
我们会使用两个简单智能体：一个始终发送零动作，另一个发送随机动作。
```
<img width="640" height="1066" alt="image" src="https://github.com/user-attachments/assets/f019872d-8d83-4c78-b4ac-d5a7efa08ee1" />

</details>




### Train a Teacher Policy
<details>
<summary>训练教师步骤</summary>    

```
Teacher policy训练时好像没有玩不相机等数据吧？它的训练数据是怎么样的？
对，教师策略没有用相机图像，也没用本体感觉（proprioception）——它直接用仿真里的特权状态（privileged state）当输入。

教师观测（policy 组，共 60 个值，来自第 5 课）

joint_pos、joint_vel、joint_target：各 6 个关节值，单位弧度
previous_action：上一步的 6 维动作
end_effector：夹爪相对机器人基座的位姿与运动（13 个值）
vial：小瓶相对机器人基座的位姿与运动（13 个值）
vial_in_rack：小瓶在试管架坐标系中的 3 个位置坐标
placement：4 个量（到最近孔的水平距离、最低高度、直立度、线速度）
progress：3 个锁存的抓取/提起/插入标志
Critic 另有 contact 3 个夹爪接触标志（共 63 个值），只用于训练时的价值估计，不进入教师动作。

它的训练数据怎么来

完全是仿真自采数据：4096 个并行环境，PPO 在策略上采样，每个环境每次迭代采 64 步，最多 800 次迭代（约 4096×64×800 步的轨迹）。
起始状态来自重置数据集（经过物理验证的保存状态），训练时按 ALL_PHASES 在八个阶段（approach、pregrasp、grasp、lift、reorient、transport、insert、release）等概率采样，所以教师能从任务中途开始练习。
每次启动时随机化小瓶的摩擦、恢复系数和质量（质量 0.015–0.025 kg）。
反馈信号来自奖励函数（接近进度、持瓶目标、里程碑、成功、丢失小瓶、动作变化/关节速度/限位惩罚）和终止条件（成功、掉落、越界、机器人异常、超时）。
训练完成后，教师只作为“标签器”：在蒸馏时读取这些状态并输出目标动作，学生用腕部相机+关节状态去模仿它。
简言之：教师的训练数据是仿真生成的（状态、动作、奖励组成的轨迹），不含任何图像；相机数据只出现在学生阶段。
```

- 请问八个阶段是不是有文件来指定那个阶段的姿势或者轨迹？
```
有，但要分开看：八个阶段的名称和采样权重在代码里，具体姿势在数据集文件里，而生成这些姿势的轨迹脚本也在仓库里。

阶段定义：src/isaaclab_tutorial/tasks/place_vial/reset/dataset.py:16 的 PHASE_NAMES（approach/pregrasp/grasp/lift/reorient/transport/insert/release）。
采样权重：reset/curriculum.py:9 的 CANONICAL_START 和 :12 的 ALL_PHASES。
姿势/状态数据：src/isaaclab_tutorial/assets/reset_poses.pt（assets/__init__.py:10 的 RESET_DATASET）。它是 torch.save 的二进制数据集，不是文本文件。每行保存 joint_position(6)、joint_target(6)、vial_pose(7)、phase、difficulty、grasped、lifted；生成器默认每阶段 128 条，共 8×128=1024 条。
生成脚本：reset/generator.py。它从 home 出发在仿真里执行任务轨迹，按 difficulty = (phase + segment_fraction)/7 分段采样并做物理校验后保存。阶段 3–7 还参考了硬编码的“真实机器人成功片段”路点 WORKSHOP_TASK_WAYPOINTS（generator.py:119），再结合 IK 和插值执行。
读取使用：mdp/events.py:46 的 ResetFromDataset 在每个 reset 时按 phase_weights 选一行，恢复机器人关节位置/目标、小瓶位姿等。
所以数据集里没有完整轨迹，只有每个阶段的代表性起始状态；完整轨迹是 generator.py 生成时临时执行出来的。另外注意一个小不一致：curriculum.py 注释把 phase 0 叫 “home”，而 dataset.py 里叫 “approach”。
```

- 训练指令
```
uv run isaaclab train                   \
  --rl_library rsl_rl                   \
  --task IsaacTutorial-Place-Vial-SO101 \
  --num_envs 4096                       \
  --run_name state-teacher presets=newton_mjwarp
```
- View the Teacher Policy in Action
```
uv run --extra video                    \
  isaaclab play                         \
  --rl_library rsl_rl                   \
  --task IsaacTutorial-Place-Vial-SO101 \
  --num_envs 16                         \
  --seed 42                             \
  --checkpoint latest                   \
  --video --video_length 900            \
  --visualizer newton                   \
  presets=newton_mjwarp                 \
  env.sim.default_visualizer_cfg.eye='[2.5,-3.0,2.5]' \
  env.sim.default_visualizer_cfg.lookat='[0.19,0.02,0.075]'
```

- Evaluate the Teacher Policy
```
uv run isaaclab play                                                             \
  --rl_library rsl_rl                                                            \
  --task IsaacTutorial-Place-Vial-SO101                                          \
  --num_envs 1024 --seed 42                                                      \
  --checkpoint "$TEACHER_CHECKPOINT"                                             \
  --device cuda:0 --visualizer none                                              \
  --external_callback isaaclab_tutorial.utils.evaluation.install_episode_counter \
  presets=newton_mjwarp
```
</details>


### Train a Student Policy

<img width="1100" height="921" alt="image" src="https://github.com/user-attachments/assets/6149b9b4-4032-4394-8b7b-f191caa914dc" />

<details>
<summary> 训练学生策略步骤 </summary>

我们已经到了训练 SO-101 抓取小瓶并将其放入试管架的最终阶段。教师策略利用仿真中的**特权信息**学会了这项任务。**真实机器人无法直接从仿真器读取小瓶的位置**，因此我们来训练一个学生策略，它使用腕部相机图像和机器人的关节状态，这两者在 SO-101 上都 readily 可得。

```
为了蒸馏，一个单独的 teacher_state 观测组被添加到相机环境中。它让教师比学生看到更多信息，从而能为学生的训练状态打标签。在蒸馏中，我们训练学生匹配教师的行为。

识别可部署的学生输入

在训练之前，列出 wrist_rgb 和 proprioception 中学生能在真实 SO-101 上获得的输入。teacher_state 中哪些信息依赖于仿真？解释为什么 teacher_state 可以为学生的训练状态打标签，但不能作为硬件上的学生输入。

学生接收连续两帧 RGB 图像，从而获得较短的视觉历史。标称任务会施加图像和本体感觉噪声。可选的 sim2real 预设会增加相机安装、内参、外观和物理变化；请将其与在同一物理预设下训练的教师一起使用。

训练期间，学生在环境中采取动作。教师看到这些动作到达的状态，并提供它会选择的动作。学生使用配置中显示的均方误差损失（loss_type="mse"）学习匹配这些动作。
```
- 训练学生
```
TEACHER_CHECKPOINT=logs/rsl_rl/so101_vial_state/.../MODEL.pt

uv run isaaclab train                          \
  --rl_library rsl_rl                          \
  --task IsaacTutorial-Place-Vial-SO101-Camera \
  --num_envs 1024                              \
  --max_iterations 1600                        \
  --run_name distillation                      \
  --checkpoint "$TEACHER_CHECKPOINT"           \
  presets=newton_mjwarp,newton_renderer
```

- 查看学生策略
```
STUDENT_CHECKPOINT=logs/rsl_rl/so101_vial_camera_distillation/.../MODEL.pt
uv run --extra video                           \
  isaaclab play                                \
  --rl_library rsl_rl                          \
  --task IsaacTutorial-Place-Vial-SO101-Camera \
  --num_envs 16                                \
  --seed 42                                    \
  --checkpoint "$STUDENT_CHECKPOINT"           \
  --video --video_length 900                   \
  --visualizer newton                          \
  presets=newton_mjwarp,newton_renderer        \
  env.sim.default_visualizer_cfg.eye='[2.5,-3.0,2.5]' \
  env.sim.default_visualizer_cfg.lookat='[0.19,0.02,0.075]'
```

- 评估学生策略
1.运行评估
```
mkdir -p evaluation-results
set -o pipefail

uv run isaaclab play                                                             \
  --rl_library rsl_rl                                                            \
  --task IsaacTutorial-Place-Vial-SO101-Camera                                   \
  --num_envs 1024 --seed 42                                                      \
  --checkpoint "$STUDENT_CHECKPOINT"                                             \
  --device cuda:0 --visualizer none                                              \
  --external_callback isaaclab_tutorial.utils.evaluation.install_episode_counter \
  presets=newton_mjwarp,newton_renderer                                          \
  2>&1 | tee evaluation-results/student.log
```
2.回放结束后，在保存的终端日志中查找摘要：
```
grep '^SO101_EVAL_RESULT=' evaluation-results/student.log
```

- 分析学生的结果
```
此比较对两个策略都使用种子 42 和默认物理预设。学生在 1024 个环境下训练了 1600 次迭代，在 RTX PRO 6000 Blackwell Max-Q 上约耗时 28 分钟。它从教师的最终 model_799.pt 检查点学习。

提前提醒：你自己的结果可能会略有不同，这是正常的。训练涉及随机性。重要的是在相同的评估下比较你的教师和学生。记录每个策略的检查点路径、种子和项目提交号，以便之后追溯结果。

学生的 model_1599.pt 在 1,024 个回合中成功了 1,014 个，成功率为 99.02%。教师成功了 1,020 次，因此学生少完成了 6 次放置：在这对评估中差距为 0.59 个百分点。
```
</details>


## 3.Transfer_Policies_From_Simulation_to_Reality
IsaacLabTutorial文档只是介绍了sim2real的gap以及一般如何解决gap，没有具体的代码示例。

- https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transfer-policies-from-simulation-to-reality/index.html
<img width="323" height="433" alt="image" src="https://github.com/user-attachments/assets/c2f1a1ee-36c8-4005-a030-4a741f7a4b19" />

```
Training in Simulation vs Zero-Shot Deployment
```

Reality Gap 来源

减小Reality Gap的方法
```
Simulation Enhancement: These techniques focus on adjusting the fidelity of simulations to better-match real-world conditions. This includes methods like domain randomization and point cloud perturbations.

Real-World Data Integration: These methods incorporate real-world data into simulations to make them more accurate, such as actuator modeling or world models.

Policy Robustness: These methods aim to create policies that are more resilient to differences between simulation and reality. This includes techniques like regularization and leveraging privileged information.
```
<img width="279" height="619" alt="image" src="https://github.com/user-attachments/assets/0c4fdc7c-7550-43dd-990e-4b70f3a7159e" />




- https://aws.amazon.com/cn/blogs/china/lerobot-robotic-arm-end-to-end-guide-from-data-collection-cloud-training-to-edge-inference/
- https://github.com/StoneT2000/lerobot-sim2real
- https://github.com/StoneT2000/lerobot-sim2real/blob/main/docs/zero_shot_rgb_sim2real.md
- https://develop.realman-robotics.com/robot/demo/python/simpleProcess/
- https://www.csdn.net/detail/weixin_33309048/240309
