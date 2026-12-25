# 目录

- [1.Lerobot](#1Lerobot)
- [2.Linker-Lerobot](#2Linker-Lerobot)
- [3.基于Lerobot的研发](#3基于Lerobot的研发)

## 1.Lerobot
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
**Lerobot数据集标签页** https://huggingface.co/datasets?other=LeRobot
```
LeRobotDataset v3.0 is a standardized format for robot learning data. It provides unified access to multi-modal time-series data, sensorimotor signals and multi‑camera video, as well as rich metadata for indexing, search, and visualization on the Hugging Face Hub.

可在huggingface网页上可视化，比如：https://huggingface.co/spaces/lerobot/visualize_dataset?path=/lerobot/svla_so101_pickplace/episode_0
```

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






</details>





## 2.Linker-Lerobot 

### 2.1. linker-lerobot与lerobotv0.6.1的对比
<details> 
<summary>linker-lerobot与lerobotv0.6.1对比</summary>summary>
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
</details>


### 2.2.linker-lerobot在wsl2上的安装
```
vscode安装wsl扩展，然后Ctrl+Shift+P选择connect to WSL，然后再Open Folder就会显示wsl2上的文件夹。
```

```
2. 执行 scripts/install_host_dependencies.sh 安装 ROS 2 Jazzy 和系统依赖。
bash scripts/install_host_dependencies.sh
3. 加载 ~/miniforge3 并执行 scripts/install.sh --profile full（或 core）。
4. 激活环境并运行自检。
5. 构建前端并启动 mock 工作台验证。
6. 有训练需求再安装 linker-lerobot-policy 环境。
7. 硬件/SDK/标定和站点配置放到最后，在仓库目录外保存站点与数据。
```







## 3.基于Lerobot的研发
- API https://huggingface.co/docs/lerobot/zh/api/robots
- 文档 https://huggingface.co/docs/lerobot/installation?create_venv=conda
- 数据集 https://huggingface.co/datasets/RealmanRobot/RealSource-World
- https://github.com/Humble2Full/lerobot-realman-vla
- https://github.com/linkerbot-org/linker-lerobot
### 睿尔曼机械臂  
- 机器人USD仓库 https://github.com/fiveages-sim/robot_usds.git
- Realman官方的 https://github.com/RealManRobot/rm_models.git










