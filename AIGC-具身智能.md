## IsaacLab 3
- [Gettting Started With Isaac Lab 3](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/index.html)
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
### Forms of Learning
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

具体安装步骤：
    以管理员身份打开powershell

    Enable Windows long-path support before cloning. In an elevated PowerShell window, run:
        New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
    先装uv: 
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        这个命令把uv.exe装在了C:\Users\Administrator\.local\bin

    下载源码
        git clone git@github.com:isaac-sim/IsaacLab.git --branch main
        cd IsaacLab
        git checkout tags/v3.1.0
    
    :: Newton backend without Isaac Sim
        uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct physics=newton_mjwarp
        这个命令开始安装虚拟环境，具体日志如下：（大概需要5分钟以上）
            Creating virtual environment at: .venv                                                                                                                                                                                                                                                      Building isaaclab-assets @ file:///D:/IsaacLab/source/isaaclab_assets                                                                                                                                                                                                                       Building isaaclab @ file:///D:/IsaacLab/source/isaaclab                                                                                                                                                                                                                                     Building isaaclab-contrib @ file:///D:/IsaacLab/source/isaaclab_contrib                                                                                                                                                                                                                     Building isaaclab-experimental @ file:///D:/IsaacLab/source/isaaclab_experimental                                                                                                                                                                                                           Building isaaclab-newton @ file:///D:/IsaacLab/source/isaaclab_newton                                                                                                                                                                                                                       Building isaaclab-neural @ file:///D:/IsaacLab/source/isaaclab_neural                                                                                                                                                                                                                       Building isaaclab-isaacsim @ file:///D:/IsaacLab/source/isaaclab_isaacsim                                                                                                                                                                                                                   Building isaaclab-ov @ file:///D:/IsaacLab/source/isaaclab_ov                                                                                                                                                                                                                               Building isaaclab-ppisp @ file:///D:/IsaacLab/source/isaaclab_ppisp                                                                                                                                                                                                                         Building isaaclab-tasks @ file:///D:/IsaacLab/source/isaaclab_tasks                                                                                                                                                                                                                         Building isaaclab-rl @ file:///D:/IsaacLab/source/isaaclab_rl                                                                                                                                                                                                                               Building isaaclab-tasks-experimental @ file:///D:/IsaacLab/source/isaaclab_tasks_experimental                                                                                                                                                                                               Building isaaclab-visualizers @ file:///D:/IsaacLab/source/isaaclab_visualizers 
```




## IsaacLab-Arena v0.4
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


## VLA

- [1.GR00T-N1](#1GR00T-N1)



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
