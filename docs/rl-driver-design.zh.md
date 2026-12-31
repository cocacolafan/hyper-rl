# 同步 RL 训推解耦设计

**当前进度。** [Ray 主入口](../hyper_rl/ray/main.py)已接入资源分配、SGLang 服务启动、训练组初始化、集合通信检查及模型构建和卸载。尚未跑通真实 NPU 采样和训练。原 torchrun 入口保持不变，当前行为见[运行时架构](architecture.zh.md)。

![训推总览](ray-runtime.png)

![进程启动](ray-startup.png)

![分片传输](ray-handoff.png)

![策略版本控制](ray-policy.png)

建议用一个独立的 CPU 主进程（Driver）运行全局训练循环。它每步只调一次采样组，拿到完整批次后再调一次训练组，最后协调权重发布。两个组在作业开始时启动并常驻。训练由 Ray 按 rank 启动进程，推理可以继续用 vLLM，各自决定内部进程数。

最直接的验收标准是，**只启动采样组就能从模型生成一批轨迹，只启动训练组就能用保存的轨迹完成一次更新**。两者连起来时，只有 Driver 决定何时开始下一步。

## Ray 改造大纲

启动检查按顺序验证推理服务和训练模型加载。共卡时先关闭推理服务释放显存，尚未接入可恢复的休眠与唤醒。

| 阶段 | 工作范围 | 验收方式 |
| --- | --- | --- |
| 1. 训练通信组（待设备验证） | 独立的 ActorManager 复用 [rank 映射](../hyper_rl/ray/placement_group.py)，由训练 rank 0 提供独立初始化地址，并发初始化全部 ActorWorker 的 HCCL 通信组 | 单机再多机，各 rank 对自身编号加一后做求和，结果均为 N(N+1)/2，N 为训练进程数。任一 rank 失败时整组退出 |
| 2. 训练模型初始化 | 从 [训练构建逻辑](../hyper_rl/trainer/build.py) 提取训练侧初始化，复用 mesh、模型、优化器和学习率调度器。PPO 的 Critic 与 Actor 共卡，按配置加载参考模型 | 不启动推理服务即可加载训练状态并完成固定输入前向 |
| 3. 固定批次更新 | Driver 提交一次批次，ActorManager 按训练并行布局分发，复用同步训练的概率计算、优势估计和更新逻辑 | 与 torchrun 路径回放相同批次，对照 loss、梯度、更新后权重和步数 |
| 4. 训推联调 | 接入真实采样和评分，先分卡验证发布，再处理共卡显存切换 | 连跑两步，首步发生非零更新，全部副本确认发布后才允许下一步采样 |
| 5. 恢复与评估 | 接入检查点、数据游标和策略版本恢复，补齐评估 | 中断恢复后核对下一批样本和版本，发布失败时禁止继续采样 |

训练 rank、节点内物理卡号和进程内设备编号分别处理。单卡可见时进程使用逻辑设备 0。训练通信组只包含训练进程，与 SGLang 的初始化地址和通信组独立。

## Ray Actor 与 HyperParallel 训练设计（提案）

**设计决策。** Ray Driver 持有唯一的同步 RL 循环。ActorManager 是 独立的 CPU Ray Actor，管理一个长期存活的训练进程组。每个 ActorWorker 是一个 Ray Actor，负责一个训练 rank，进程内使用已安装的 HyperParallel 构建并行训练环境。HyperRL 的 Actor、Critic 和目标计算继续执行原有算法。推理服务由 RolloutManager 独立管理。

参考 Slime 的 [train.py](https://github.com/THUDM/slime/blob/main/train.py) 与 [RayTrainGroup](https://github.com/THUDM/slime/blob/main/slime/ray/actor_group.py)。前者安排生成、训练和权重发布，后者把组操作分发给训练进程。这里沿用这两层分工。Slime 可以独立调度 Critic 组，HyperRL 第一版让 PPO Critic 和 Actor 同进程、同卡，保留原更新顺序。

### 目录与进程边界

[ActorManager](../hyper_rl/ray/actor/manager.py) 管理训练组，[ActorWorker](../hyper_rl/ray/actor/worker.py) 在进程内初始化 [DistributedRuntime](../hyper_rl/ray/actor/distributed.py)。

```text
hyper_rl/ray/
├── main.py                  Driver，控制一步 RL 的阶段和版本
├── placement_group.py       资源预留和角色映射
├── rollout/                 独立的 SGLang 推理服务
└── actor/
    ├── manager.py           ActorManager，管理进程组和批次分发
    ├── worker.py            ActorWorker，提供单个 rank 的远程方法
    └── distributed.py       初始化训练通信组和共享 mesh
```

RolloutManager 需要持有 Router 子进程和多个独立副本。训练侧所有 rank 必须以相同顺序进入集合通信，由一个 Manager 直接调度整组即可。训练侧无需 Replica 层。Manager 不初始化设备，不持有模型，不参与 HCCL。

### PPO 与 OPD 的多模型管理

**按计算方式划分职责。** RolloutManager 负责生成和奖励，SGLang 负责自回归采样，保留采样时的 token、行为策略概率和版本。拿到完整上下文后，训练组用因果掩码一次前向计算各位置的预测，按响应掩码取值。多轮任务按每次调用的真实上下文对齐。需要另行生成评语的裁判仍需生成服务，不能当作标量打分模型。

| 角色 | 何时需要 | 执行位置与保留状态 |
| --- | --- | --- |
| Actor / Student | PPO、OPD | 计算更新前概率，执行带梯度的策略更新。持有模型、优化器、调度器，只有 Actor 权重发布给 SGLang |
| Critic | PPO | 独立模型和值头，先无梯度计算 values 和截断所需的 bootstrap，再用独立优化器更新。与 Actor 同 rank 共卡 |
| Reference | 算法要求参考概率时 | 冻结策略，返回响应 token 的参考 log-prob。独立于每步更新的 Actor，不能用旧策略概率代替 |
| Teacher | OPD | 按 teacher key 路由，计算实际采样 token 的 log-prob，恢复原样本顺序。校验 tokenizer、词表和位置对齐。冻结且无优化器 |
| Reward Model | 配置神经网络打分时 | RolloutManager 调用独立评分模型，按评分协议处理输入模板、分词和奖励粒度。序列分数不能直接当作每个 token 的奖励 |
| RLVR 函数 | 规则判分时 | RolloutManager 调度 CPU 评分函数按样本 ID 返回结果，每条轨迹只执行一次。无需模型、优化器或训练通信组 |

**组内管理。** ActorManager 根据算法需求和配置生成统一的角色执行顺序。每个 ActorWorker 的训练 runtime 管理本 rank 的模型对象和分片。角色只在初始化时构建，后续按阶段切换驻留状态。第一版共用训练资源，兼容性不足的角色明确报错，不能静默换模型或复用错误的分片。

- **PPO** 接收 Rollout 返回的规则奖励或 RM 分数，再按配置取得旧策略概率、参考概率、价值和 bootstrap，沿用现有优势与回报计算，依次更新 Actor、Critic。切换前保留与计算图分离的目标张量。
- **纯 OPD** 按路由分组完成 Teacher 前向，保留采样概率，并按现有 [TargetPreparer](../hyper_rl/workers/targets.py) 重算更新前 Actor 概率，执行概率检查和 [OPD 损失](../hyper_rl/algorithm/distillation.py)。不默认加载 Critic、Reference 或 RM。组合目标取实际需求的并集。
- 当前 [Teacher](../hyper_rl/distillation/teacher.py) 和 [RM](../hyper_rl/reward_model/client.py) 有服务调用路径。Ray 路径将 Teacher 前向放在训练侧，RM 由 Rollout 侧管理，分别对照原输出。保留已有入口，不让 Worker 隐式启动 vLLM。将目标计算中的角色调用接入驻留管理，避免外层预计算后内部重复前向。

[ModelManager](../hyper_rl/ray/actor/model_manager.py) 按算法需求注册 [训练角色](../hyper_rl/ray/actor/models/roles.py)。PPO 启用正 KL 系数时加载 actor、reference 和 critic。纯 OPD 沿用基础算法配置，设置 `distillation.enabled=true` 和 `distillation.loss.use_task_rewards=false`，加载 actor 和按键排序的 `teacher:<key>`。Ray 本地 Teacher 使用 `distillation.teachers.<key>.model_path` 和 `max_model_len`，可指定 `tokenizer_path`，无需 HTTP endpoint。沿用学生的模型构建配置和并行布局，要求兼容且 tokenizer 一致。原服务入口仍要求 endpoint。

#### 训练进程、通信组与模型的生命周期

- **进程级。** 每张训练卡一个 ActorWorker。每个 rank 只初始化一次默认进程组，训练 runtime 持有 mesh 和并行组。相同拓扑的角色复用同一套组。若模型需要不同 TP 或 DP，先验证 HyperParallel 是否支持同进程多套布局，再由所有 rank 按固定顺序建组并缓存。第一版只接受兼容布局。
- **角色级。** 每个 rank 按统一顺序逐个构建所需角色，完成分片和初始化后立即卸载暂不用的角色，再构建下一个。保留模型结构及其通信组引用。Actor 和 Critic 分别管理优化器与调度器，冻结角色只管理参数和缓冲区。每个 rank 只保存本地分片，复制参数按实际布局计入主机预算。
- **计算阶段。** 进入下一角色前，完成当前前反向及异步通信，按需重新分片，确认无待用梯度和未完成的权重读取，再卸载。切换只操作模型状态，保持通信组常驻。显存允许时保留高频角色，避免每次前向都搬运。对比首轮通信后、模型卸载后和恢复后的设备内存，单独核算通信及运行时开销。
- **整组休眠。** [Slime 的训练 Actor](https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py) 在训练整体休眠和唤醒时另行销毁与重建通信组，和角色切换分开。首版只在退出时销毁训练组。若共卡仍然内存不足，先验证目标 HCCL 版本的重建能力、跨进程同步、mesh 和分片引用有效性。不得将通信句柄当作权重复制到 CPU。
- **奖励边界。** RolloutManager 按配置选择规则函数、RM 或跳过评分。奖励在生成后按样本 ID 合并，随批次一次交付。共用推理卡时先排空生成并释放所需显存，再唤醒 RM。评分失败不向训练提交半成品。归属 Rollout 不要求 RM 与 SGLang 共进程。

#### 保留模型结构与切换权重

Slime 的 [Megatron Actor](https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py) 在同一个模型对象上切换 actor、ref 和本地 teacher 标签。[TensorBackuper](https://github.com/THUDM/slime/blob/main/slime/utils/tensor_backper.py) 把参数和缓冲区复制到锁页 CPU 内存，再原位恢复。该实现不能直接推导出不同结构的模型可以互换权重。

1. **先实现独立模型驻留。** 每个角色保留自己的结构。以 [TrainingResidency](../hyper_rl/workers/engine/residency.py) 和 [offload](../hyper_rl/workers/engine/offload.py) 为起点，验证 HyperParallel 分片卸载和恢复。区分训推共卡时整组休眠与训练组内部按角色切换。仅备份 CPU 副本不会释放原 NPU 存储。分别测量参数、梯度、优化器和主机内存峰值。
2. **再优化同构角色。** 仅当模型配置、参数及缓冲区名称、形状、精度、共享关系和本地分片布局一致时，才考虑让 Actor、Reference 和同构 Teacher 共享一个模型对象。Critic 和不同架构的 Teacher 保留独立结构。兼容性检查失败时回退独立模型，显存不足时明确报告。
3. **保证训练状态安全。** 仅在无未完成反向、集合通信和发布读取时切换。更新后的 Actor 快照按版本刷新，冻结角色的快照独立保存。原位恢复须保持参数对象、优化器引用和分片元数据有效。恢复 Actor 和训练模式后才可更新、发布或保存。切换失败时停止整组，禁止发布当前活动角色的权重。
4. **保持各 rank 顺序一致。** 同一通信组按一致的角色顺序执行，按批次聚合相同 Teacher 的请求，避免逐样本搬运权重。局部没有样本的 rank 仍按并行协议参与必要通信。目标只保留选中 token 的概率、价值或奖励，避免跨阶段保留整批词表 logits。

#### 全异步下的资源分配与验收

分卡时允许 Rollout 生成后续批次，同时训练组处理已生成批次。冻结角色可以提前评分，Actor 和 Critic 的计算必须绑定相应训练状态。保留真实行为策略版本，限制队列长度与版本滞后，不能将新 Actor 重算值写回行为策略概率。单个共享模型对象上不得并发执行权重切换、更新和发布。共卡时仍需按显存预算协调阶段。

先用固定批次比较常驻与切换两种模式的 log-prob、价值、奖励、loss、更新后权重和优化器状态。注入切换失败检查发布保护。再测生成吞吐、训练侧各角色耗时、搬运耗时、排队时间、版本滞后和端到端有效 token 吞吐，据此调整两组卡数。训练组成为瓶颈时优先减少搬运或让高频角色常驻。

### 从现有训练路径提取什么

[原构建器](../hyper_rl/trainer/build.py) 在每个 rank 执行配置解析、分布式初始化、数据与模型构建、推理服务和训练辅助组件组装。[同步循环](../hyper_rl/trainer/sync.py) 随后在每个 rank 驱动完整 RL 步骤。Ray 路径按以下边界拆分，保留 torchrun 入口供回归对照。

| 原路径 | Ray 路径的归属与复用方式 |
| --- | --- |
| `_TrainerBuilder._setup_runtime` | Worker 内复用 HyperParallel 的 `initialize_distributed`、`create_distributed_setup_from_config` 和配置归一化。保留 FSDP 策略、设备选择、DP 组及种子逻辑，隔离 vLLM 专用设置 |
| `_build_tokenizer_and_data` | Driver 决定样本顺序与游标。训练端只加载训练所需的 tokenizer 和元数据，避免每个 rank 自行推进数据集 |
| `_build_models_and_optimizers` | 提取训练专用构建函数，供两条入口复用。沿用 [角色模型](../hyper_rl/workers/engine/model.py) 与 [优化器](../hyper_rl/workers/engine/optimizer.py) 工厂，按配置构造 Actor、Reference、Critic 及各自需要的优化器和调度器 |
| `_build_rollout_runtime`、`_generate_training_rollout` | 由 Driver 调用 RolloutManager。训练进程不创建推理客户端，不把训练 mesh 传给 SGLang |
| `_train_step` 中的训练计算 | Worker 保留 DP 对齐、[目标准备](../hyper_rl/workers/targets.py)、[Actor 更新](../hyper_rl/workers/actor.py) 和可选的 [Critic 更新](../hyper_rl/workers/critic.py)。保持原本的概率来源、掩码、优势计算、梯度同步和优化器步进语义 |
| `publication.publish`、`_complete_step` | Driver 协调发布、指标、评估和检查点。训练进程执行分布式权重导出和状态保存，推理端确认加载版本 |

避免在 Worker 里调用 `build_trainer()` 或 `SyncTrainer.train()`，两者会重新带入采样和外层循环。提取共享函数时显式传入训练依赖，避免构造残缺的旧 Builder 或复制整套训练代码。

### 第一阶段接口与启动顺序

1. Driver 调用 `ActorManager.remote(config, placement.actor)`，通过 `ready.remote()` 等待通信检查和所有角色构建、卸载完成。训练独立验证时直接调用该对象，无需先启动 SGLang。当前 [main.py](../hyper_rl/ray/main.py) 仍先启动推理，尚需拆出独立验证路径。
2. ActorManager 在构造时按角色内 rank 绑定 bundle，核验节点和物理卡。训练进程数取自训练切片长度，不能用整个 PG 的大小。
3. 训练 rank 0 在自身节点选择可达的 `MASTER_ADDR` 和空闲的 `MASTER_PORT`。Manager 将同一地址和每个进程的 `RANK`、`WORLD_SIZE` 下发给全组。Ray 限制每个进程只看见一张卡时，设备索引用 `LOCAL_RANK=0`，另存节点内进程序号用于拓扑和日志。接入前核对所装 HyperParallel 对本地 rank 的使用。
4. Manager 一次提交所有 `worker.init_distributed.remote(...)`，再统一等待。Worker 先配置环境，再加载训练后端并初始化一次通信组，随后构建 mesh。返回全组求和结果。禁止逐个等待单个 rank 完成初始化。
5. 用全组求和验证通信，检查各 rank 返回值、设备和 mesh。此阶段不加载模型。正常关闭时各 rank 释放通信组，超时或部分初始化失败时 Manager 终止整组，由 Driver 最后释放 PG。
6. ActorManager 在构造时确认全组通信成功，再并发调用各 ActorWorker。每个 rank 的 ModelManager 按角色顺序构建模型和优化器并逐个卸载。全部 rank 返回一致的角色列表后才就绪。共卡部署须先落实显存交接，不能靠 Ray 的 0.5 NPU 配额保证两个模型同时驻留。

### Rollout 到 Actor 的批次传递

[Driver](../hyper_rl/ray/main.py) 先执行 `create_managers()`，再调用 `train()`。ActorManager 和 RolloutManager 各自从版本 0 开始。RolloutManager 在生成开始时记录本地版本。生成器只接收 prompts，评分完成后由 Manager 在构建 BatchShard 和 BatchRef 时写入批次号和记录的版本。后续由权重同步模块更新 Rollout 版本。当前接入单轮 SGLang 生成和 GSM8K 规则评分，数据集取样、共卡显存交接、训练计算和权重同步尚未接入。

1. 两个 Manager 各自从 `train.accelerator` 读取逻辑 DP 大小（`dp_replicate × dp_shard`）。[生产端](../hyper_rl/ray/data/batch_builder.py) 按候选组首次出现的顺序交错分配，组内保序。每个分片经 `ray.put` 写入对象存储。同步路径要求各分片行数相同且非空，拒绝重复样本、缺失奖励和未对齐的生成概率。
2. [BatchRef](../hyper_rl/ray/data/contracts.py) 包含批次号、策略版本、逻辑 DP 大小、总样本数和嵌套引用。ActorManager 只转交这个对象。每个 Worker 根据 `mesh.dp_rank` 读取对应的 `BatchShard`，在 `self.batch.samples` 保留变长样本。每条 `Sample` 包含完整 token、回答长度、回答逐 token 的 log-prob、截断标志、奖励和组内标识。回答正文仅用于评分，评分后清空。单轮训练可从回答长度推导 loss mask，张量化和 padding 留给训练阶段。
3. 同步模式一次只保留一个在途批次。训练成功后依次调用 `ActorManager.finish_batch()` 和 `RolloutManager.training_completed()`，先等待所有 Worker 清理本地批次，再通知 RolloutManager 释放引用。共卡时只关闭推理服务，保留对象所有者。消费确认不代表权重已发布或游标已持久化。

### 训练接入后的同步主循环

当前主循环的调用顺序如下，省略 Ray 调用和等待。恢复与游标提交仍需接入。

```python
rollout, actor = create_managers(...)
for batch_id in range(max_steps):
    batch = rollout.generate(batch_id)
    actor.train(batch)
    rollout.training_completed(batch_id)
```

- Driver 传递批次引用。Actor 要求版本落后量在 `[0, train.max_policy_lag_updates]` 内，默认上限为 0，训练成功后递增自身版本。RolloutManager 按配置的逻辑 DP 大小分片，同一逻辑 DP 分片的 TP/CP rank 使用相同样本，组内按原训练布局处理。大张量留在数据生产端和训练进程之间，Driver 只收摘要。
- Worker 持有本地训练状态。一次组调用内先准备旧策略概率、参考概率和可选的价值目标，再更新 Actor 和可选的 Critic。Manager 等待所有 rank 成功，按原指标归约规则汇总。部分 rank 已更新时禁止直接重试该步。
- 发布前暂停采样。共卡时按阶段卸载和恢复训练、推理状态。全部推理副本确认目标版本后才提交游标并开放下一轮采样。发布失败时禁止混用版本，按下文恢复协议处理。

## 现在哪里耦合

沿着 [CLI](../hyper_rl/cli.py) → [build.py](../hyper_rl/trainer/build.py) → [SyncTrainer](../hyper_rl/trainer/sync.py) 看，torchrun 启动的每个训练 rank 都会构造并执行训练循环。vLLM 已有独立 HTTP 服务，训练组仍参与以下决策。

| 位置 | 当前依赖 | 拆分后的归属 |
| --- | --- | --- |
| `_TrainerBuilder._build_tokenizer_and_data` | 训练 DP rank 决定读哪些 prompt | Driver 生成全局批次计划，保留逻辑 DP 分片 |
| `_configure_rollout_tensor_parallel` | 把训练 TP × CP 通信组交给推理引擎，选出请求提交者 | 采样组按请求 ID 执行一次，训练组内部共享结果 |
| [vLLM 引擎](../hyper_rl/rollout/vllm.py) | 服务启动、请求配额和错误同步依赖训练 rank | 采样组独立管理服务、并发和退出 |
| `SyncTrainer._train_step` | 每个 rank 依次调用生成、打分、计算目标、更新和发布 | Driver 排阶段，训练组执行目标计算和更新 |
| [PolicyPublication](../hyper_rl/weight_sync/publication.py) | 一个对象同时持有 Actor、训练驻留状态和推理引擎 | Driver 发起发布，训练端发送，推理端接收并报告可用版本 |

例如训练从 DP=2、TP=2 改为 DP=2、TP=4，同一批 prompt 的逻辑请求数应保持不变。新增的四个 rank 只参与训练组内部通信。推理侧无需知道训练 TP 的大小，也无需加入训练通信组。

## 进程与状态归属

```text
                       Driver（单进程，CPU）
                   数据游标、阶段、已确认版本
                 /                         \
        generate / quiesce              update / save
               /                             \
    RolloutGroup                          TrainGroup
    采样控制进程                           Ray 启动 N 个 rank
    RolloutManager + 环境                 TargetPreparer + Actor
    SGLang 服务及其 workers               Critic / Reference / Teacher
               ^                             |
               +------ full_gather ----------+
                       IPC 或 HCCL
```

- **Driver** 只解析和校验一次配置，生成各组的设备、端点和模型配置。它不初始化训练进程组、不占 NPU、不接收模型对象。训练 rank 0 只负责组内协调。外层入口若已被 torchrun 多次启动，应拒绝进入新模式，避免重复启动服务。
- **RolloutGroup** 独立加载 tokenizer 和生成所需的模型元数据，核对 EOS、PAD 和模型身份。它管理规则评分或 RM，持有 SGLang 服务、请求队列、环境和采样时实际可见的版本。推理 TP、DP、PCP 和并发限制由推理配置决定。一个逻辑请求只有一个环境执行者。
- **TrainGroup** 独占训练 mesh、模型、优化器、随机状态和训练驻留管理。组入口向所有 rank 下发同一序号的命令，再等待全组完成。涉及集合通信的调用必须先发给所有参与者，逐个发送并等待会死锁。按需构建 Critic、Reference 和 Teacher。
- **权重发布** 是两组之间唯一需要直接协调的模型数据通路。训练端保留必要的传输客户端和发送者映射，不能借此启动推理服务或提交生成请求。物理设备、接收者和通信参数在启动时核对，独立进程仍需遵守共卡显存和传输限制。

首轮训练验证采用单机分卡 SGLang，分别回放规则奖励 PPO 和单 Teacher OPD。先验证进程边界和一次真实的权重变化，再接共卡。其他组合继续走现有入口，新入口对未覆盖组合明确报错。两种异步循环保持独立。

## 一步怎样执行

以下是拟议的 Driver 伪代码。启动时先恢复训练状态和数据游标，确认推理端加载了同一模型、同一份权重和对应版本。恢复到较新 checkpoint 时，先完成发布再允许第一次采样。

```python
while state.step < max_steps:
    v = state.published_version
    plan = prompts.plan(state.cursor)
    batch = rollout.generate(plan, expected_version=v)
    validate_batch(plan, batch, expected_version=v)
    rollout.quiesce()
    result = train.update(batch, base_version=v)
    ready = publish(train, rollout, candidate=result.candidate_version)
    state.commit(plan.next_cursor, ready.version)
    evaluate_and_checkpoint_if_due(state, result.metrics)
```

| 拟议调用 | 成功返回的含义 |
| --- | --- |
| `generate` | 返回原始 prompt 记录、轨迹、采样概率和按需计算的奖励，所有预期组完整，附实际采样版本 |
| `quiesce` | 停止接单并排空在途请求，共卡时还须确认推理已按配置休眠 |
| `update` | 所有训练 rank 完成目标计算和本步更新，返回聚合指标与候选版本 `v+1` |
| `publish` | 预期接收者全部完成加载，缓存处理完毕，推理已能以 `v+1` 服务 |
| `state.commit` | Driver 同时推进内存中的步数、数据游标和已发布版本，持久化仍遵守 checkpoint 周期 |

用同一批数据举例。假设本步有 4 个 prompt，每个采样 2 次，训练 DP=2、TP=2，推理 TP=1。Driver 为本步安排 8 条候选，采样组可自由合批和乱序完成。若打乱后的 prompt 顺序为 A、B、C、D，按原有交错分片，逻辑 DP0 接收 A、C 的 4 条，DP1 接收 B、D 的 4 条。每个 DP 内两个 TP rank 共享同一份输入。全局统计仍然只有 8 条候选。

### 批次怎么交给训练

1. Driver 复用[采样器](../hyper_rl/data/prompts.py)的 seed、epoch、截尾和分片规则，按逻辑 DP 生成计划。每个请求带运行 ID、步号、样本位置、组 ID 和候选序号。仅用 prompt 文本去重会误删重复样本。任务标签留在可信评分路径。
2. 采样组复用 [RolloutManager](../hyper_rl/rollout/manager.py) 和[数据合同](../hyper_rl/data/contracts.py)。返回 `PromptRecord` 与采样阶段的 `ExperienceBatch`，保留实际 token、mask、采样概率、奖励、版本及适用的 episode、call、路由信息。按计划还原顺序，拒绝缺项、重复、错版本及基础设施失败。
3. 初版用 Ray ObjectRef 传 CPU 批次分片，最多保留一个在途训练批次。Driver 传递嵌套引用，各 Worker 根据自身逻辑 DP rank 读取对应分片。每个接收端校验命令序号和分片身份。记录每步字节数、序列化时间与主进程峰值内存，长轨迹需要时改传共享内存引用，等所有读者确认后释放。
4. 训练组复用 [TargetPreparer](../hyper_rl/workers/targets.py) 与现有算法，按 `old_log_prob_source` 区分采样概率和 Actor 重算值。缺失采样概率不能记为零偏差。保留原有组统计、DP 补齐零损失、优化器批次和行顺序恢复规则。Driver 不计算 advantage 或 loss。

### 发布完成才允许下一次采样

沿用[现有发布状态机](../hyper_rl/weight_sync/sync.py)的顺序。Driver 只发命令并核对结果，`PolicySnapshot.payload` 留在训练进程。训练端同步计算流、重新分片并释放临时存储，按配置流式执行 `full_gather`。传输失败直接报错，禁止静默切换策略。

- **分卡**沿用 HCCL 传输。接收端先就绪，再让发送端进入传输。需要双方同时参加的操作并发下发，等待两端完成。现有 `update_weights` 已包含分卡恢复服务的动作，适配时只能有一个恢复入口。
- **共卡**沿用 IPC 及物理卡映射。先确认训练可用的显存已释放，再加载训练状态。发布时先唤醒推理权重，收到拷贝确认后释放训练缓存并卸载训练状态，最后唤醒 KV、重置缓存、核对待发布版本并恢复服务。启动和保存 checkpoint 也要安排驻留顺序。
- **版本确认**由推理端报告实际 worker 版本。Driver 校验运行 ID、候选版本和接收者集合，确认成功才开放下一批。评估同样使用已发布版本，独立读取评估数据，不推进训练游标。

## 故障和恢复

每条命令携带运行 ID、步号、阶段、序号和超时。各组记录对应 rank 或 worker、版本、耗时和首个错误。Driver 独立监控子进程退出，不能只依赖失败 rank 参加下一次集合通信来报告错误。

| 故障 | Driver 的处理 |
| --- | --- |
| 采样组缺候选、版本漂移或环境基础设施失败 | 拒绝整步，禁止调用更新。后续接入 Agent 时保留可验证模型失败的原判定 |
| 某 rank 退出，或更新完成但回复丢失 | 停止两组，禁止重发可能已执行的优化器更新 |
| 部分权重已写入、确认丢失或唤醒失败 | 关闭采样入口，废弃状态不明的服务。旧版本号不能证明旧权重仍完整 |
| 主进程退出 | 通过父进程存活监测和进程组清理停止子进程，超时后回收服务及 IPC 资源 |

恢复以最近一次完整的 [checkpoint](../hyper_rl/trainer/checkpoint.py) 为准。Driver 提供已提交步号、epoch 和游标，训练组保存对应模型、优化器及各 rank 状态，全部成功后才将该快照标记为可恢复。若发布成功后尚未落盘就退出，恢复时回到上一个完整快照，重建推理服务并重新对齐版本。迁移前检查现有 schema 能否精确恢复下一批索引，不能无损映射时显式区分格式。

## 换成 Ray 时改什么

Role 表达业务职责，进程负责执行。一个训练 Role 可以跨多个进程，一个训练进程也可以持有多个模型角色。RL Actor 指可训练策略，[Ray Actor](https://docs.ray.io/en/latest/ray-core/actors.html) 指可通过句柄调用的有状态 worker。两者名称相同，职责不同。

| 边界 | 本机实现 | Ray 实现候选 |
| --- | --- | --- |
| Driver | 单个 Python 主进程 | Ray driver，保留同一同步循环 |
| RolloutGroup | 常驻采样进程管理 vLLM | 常驻 Ray Actor 管理推理实例，保留 vLLM 内部并行 |
| TrainGroup | torchrun 启动多个 rank | 每个 rank 对应一个常驻 Ray Actor，组句柄并发提交再统一等待 |
| 一次性 CPU 工作 | 本地函数 | 有并行收益的无状态工作可用 Ray Task |
| 批次 | 有界 IPC | 用 ObjectRef 传分片引用，Driver 只取校验摘要和指标 |
| 设备分配 | 显式设备列表 | 用 [Placement Group](https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html) 成组预留资源，另行核对实际 NPU 映射 |

Ray 可以接管进程调度、资源预留和远程调用。训练通信组初始化、同一组 rank 的调用顺序、共卡显存切换、权重直传和版本提交仍由 Hyper-RL 与底层引擎负责。更新和发布关闭自动重试，单个 worker 重启后不得直接加入旧步骤。直接使用 Ray 进程实现组接口，表中的本机方案仅用于说明职责映射。

## 实施顺序与验收

在已安装 Ray 和 sglang-router 且已识别 Ascend NPU 的环境中，用 Python 启动一次 [Ray 入口](../hyper_rl/ray/main.py)。沿用训练入口的 YAML 读取和严格参数覆盖，示例见 [PPO 配方](../hyper_rl/ray/qwen3_4b_gsm8k_ppo.yaml)。

```bash
python -m hyper_rl.ray.main hyper_rl/ray/qwen3_4b_gsm8k_ppo.yaml
python -m hyper_rl.ray.main hyper_rl/ray/qwen3_4b_gsm8k_ppo.yaml --ray.colocate=false
```

[资源配置](../hyper_rl/ray/config.py)只读取 `ray` 段。`actor_num_npus` 和 `rollout_num_npus` 分别指定训练和推理卡数。`colocate` 为真时两者共用同一组卡，卡数必须相等。为假时申请两者之和。当前分配阶段不校验训练和推理并行度。

[分配器](../hyper_rl/ray/placement_group.py)用 `PACK` 创建一个 placement group，优先集中部署，允许跨节点分配，每张卡预留一个含 1 CPU 和 1 NPU 的 bundle。Driver 在每个 bundle 上启动临时 `InfoActor`，收集节点 IP 和实际 NPU 编号后释放探测进程。按节点 IP 数值和节点内设备号升序排列后，两个 Manager 分别拿到 PG 句柄及各自的 `rank_to_node_ip`、`rank_to_bundle_id` 和 `rank_to_npu_id` 映射。分卡时前一段给 Actor，后一段给 Rollout。共卡时两者使用相同的索引。

[ActorManager](../hyper_rl/ray/actor/manager.py) 在独立进程内按训练 rank 启动每卡一个 ActorWorker，核对设备、建立训练 mesh 并验证全组求和后，按顺序创建和卸载训练角色。当前入口随后退出并清理资源。Critic 与 Actor 共进程、共卡。共卡时每个训练进程和每个节点级 Engine 各申请 0.5 CPU 和 0.5 NPU，这一比例只用于调度，不能隔离显存。

1. **拆分组装。** 在 [build.py](../hyper_rl/trainer/build.py) 分离配置解析、训练组和采样组的构造。移除采样侧对训练模型 EOS 和训练 mesh 的依赖。用独立进程验证无训练环境变量时可以采样，无 vLLM 服务时可以回放固定批次训练。
2. **再拆循环。** 在 [trainer](../hyper_rl/trainer/) 增加 Driver 和组命令入口，CLI 显式选择新路径。在 Ray worker 中复用原同步循环的阶段实现。用 CPU 替身验证请求计数、乱序恢复、版本拒绝、超时退出、重复更新拦截、断点前后下一批索引一致。
3. **打通分卡发布。** 拆分 [weight_sync](../hyper_rl/weight_sync/) 的服务控制和权重传输。NPU 上至少跑两步，确保第一步有非零更新，第二步用新版本采样。固定输入对照旧路径的目标、loss、梯度和更新后权重，核对各推理分片及新版本首个请求。注入接收端失败验证无混合版本采样。
4. **扩展覆盖面。** 依次验证共卡、评估与恢复、RM、Teacher、PPO 和多轮 Agent。共卡时 RM 在推理休眠后执行，评分完成后按显存预算卸载。外部程序每次调用保留真实上下文，按 episode 做 GRPO。覆盖现有配方后再替换旧同步入口。
5. **验收完整流程。** 以相同的批次回放、版本和故障测试验收 Ray 路径。异步模式另行处理样本滞后、组消费和恢复，不能直接复用同步版本假设。

CPU 测试只验证调度和数据合同。设备短流程、分布式数值对照、学习效果和性能分别验收。

## Ray Rollout 与 SGLang 的进程设计

**实现边界。** [RolloutManager](../hyper_rl/ray/rollout/manager.py) 已实现启动、就绪检查和关闭。单副本直连，多副本等待所有主节点在 Router 注册并通过健康检查。下图和接口表描述目标设计，采样、显存切换和权重发布仍待接入。

Ray 配方选择 `rollout.engine=sglang` 且有多个副本时，Manager 通过当前 Python 环境启动 [Router](../hyper_rl/ray/rollout/router.py)，监听 Manager 的 Ray 节点 IP。请在受信任的集群网络中使用。`rollout.router.port=0` 自动选端口，默认策略为 `cache_aware`。启动后最多等待 30 秒确认 `/workers` 返回注册表，空列表仅说明 Router 可访问。每个 Engine 在分配的设备集合中从本地设备 0 开始启动 SGLang，关闭 SGLang 内部 Ray 调度。Manager 等待所有副本通过 `/ready`，向 Router 注册并核对健康列表。Driver 验证完进程后关闭服务，尚无采样循环。

### Slime 的职责划分

[训练循环](https://github.com/THUDM/slime/blob/main/train.py) 按批调用远程 Manager。[启动代码](https://github.com/THUDM/slime/blob/main/slime/ray/placement_group.py) 给 Manager 配置一个 CPU、零 GPU，内部托管路径还创建独立的 ServingCluster，使采样控制进程重建时可以重新连接服务。[Manager](https://github.com/THUDM/slime/blob/main/slime/ray/rollout.py) 持有数据源和批次构建状态。[部署代码](https://github.com/THUDM/slime/blob/main/slime/backends/sglang_utils/deployment.py) 启动或复用 Router，按模型组织服务组。[Engine](https://github.com/THUDM/slime/blob/main/slime/backends/sglang_utils/sglang_engine.py) 启动 HTTP 服务并处理注册和权重管理。[采样代码](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py) 负责并发生成、评分和候选分组。

### HyperRL 第一版

当前路径使用一个常驻 CPU Ray Actor 作为 RolloutManager。Driver 传入已解析的配置和 rollout 的 RolePlacement。两个 Manager 各占 PG 外一个 CPU，合计两个 CPU，零 NPU。若集群 CPU 恰好全部被 PG 占用，启动前需额外规划控制进程资源。Manager 已持有 Router 子进程，通过逻辑副本持有 Engine 句柄，随作业退出。先不创建跨作业存活的 ServingCluster。

```text
Driver  ── generate(plan, version) ──> RolloutManager (CPU)
  │                                     │  轨迹执行器 + 可选评分
  │                                     ├── HTTP → Router → SGLang 服务副本
  │                                     └── Ray  → Engine 控制进程 → 管理服务
  └── update(batch_refs) ──> ActorManager ── 权重传输 → 各副本接收端
```

| 组件 | 管理的状态与接口 |
| --- | --- |
| Driver | 步号、已提交游标、已发布版本。每步只提交一次批次计划 |
| RolloutManager | 在途请求、候选组、服务句柄和采样准入。提供 start、generate、quiesce、resume、close |
| Router | 多副本共享的请求入口，负责分发和健康摘除。单副本可直连。多机使用可达地址，按服务实例注册 |
| Engine 控制进程 | 管理本地服务进程、设备可见性、端口、就绪探测、显存切换、权重接收确认和退出 |
| 采样客户端与轨迹执行器 | 复用现有任务和环境，按请求 ID 关联实际 token、mask、采样概率、版本和奖励，返回分片引用及摘要 |

**先按副本规划，再创建进程。** [SGLangReplica](../hyper_rl/ray/rollout/replica.py) 接收按副本卡数切出的连续 rank，再按节点 IP 分组。每个副本在每个参与节点启动一个 [SGLangEngine](../hyper_rl/ray/rollout/engine.py)。例如两台各八卡组成一个 TP16 副本，两个 Engine 共享主节点的 `dist_init_addr`，各自使用不同的 `node_rank`，只有主节点提供 HTTP 入口。跨机副本要求各节点卡数相等且 `dp_size=1`。

配置满足 `rollout.num_replicas × rollout.npus_per_replica = ray.rollout_num_npus`。每个副本运行一个 HTTP Server，普通并行模式下 `sglang.tp_size × sglang.dp_size = rollout.npus_per_replica`。单副本直接返回服务地址，多副本返回 Router 地址。

| 总卡数 | 副本数 | 每副本卡数 | TP | 内部 DP | HTTP 入口 |
| --- | --- | --- | --- | --- | --- |
| 4 | 1 | 4 | 2 | 2 | 直连 |
| 4 | 2 | 2 | 2 | 1 | Router |
| 4 | 4 | 1 | 1 | 1 | Router |

PG 预留全部卡，每个 Engine 仅绑定本副本在本节点的首个 bundle。Server 子进程在加载 SGLang 前设置本地可见卡表，使同机副本使用不同的卡。其余 bundle 的推理份额仍可调度，Driver 必须避免重复分配。PACK 不保证均匀分布，跨机副本分卡不均时会在启动前报错。

**一次同步更新。** Manager 等待所有预期副本就绪、注册和版本一致，再接受采样。请求可以乱序完成，返回前按计划恢复并检查组完整性。Driver 只取摘要和分片引用。训练组直接消费对应分片。共卡时必须排空请求并确认推理释放显存后才开始训练。发布通过独立管理通路逐副本确认，普通 Router 负载均衡无法保证覆盖所有副本。缓存失效、版本核验和恢复完成后才放行下一步。超时、缺少副本或版本不一致时拒绝提交。退出时停止接单、关闭自管服务和 Router，最后释放 PG。

**验证顺序。** 单卡直连验证原始 token 和概率，再做双副本路由、慢请求和故障注入，然后验证共卡显存切换及一次非零更新后的全副本发布。多卡 TP 和跨机流量独立验收。具体管理 API 与权重格式需按目标 SGLang、Router 和 Ascend 版本实测。
