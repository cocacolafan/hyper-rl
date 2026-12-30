# 同步 RL 训推解耦设计

**状态为分步实施。** [Ray 主入口](../hyper_rl/ray/main.py)已实现跨节点资源映射和进程启动，多机实测待完成，其余为设计提案。原 torchrun 入口和训练支持范围保持不变，当前行为见[运行时架构](architecture.zh.md)。

建议用一个独立的 CPU 主进程（Driver）运行全局训练循环。它每步只调一次采样组，拿到完整批次后再调一次训练组，最后协调权重发布。两个组在作业开始时启动并常驻。训练由 Ray 按 rank 启动进程，推理可以继续用 vLLM，各自决定内部进程数。

最直接的验收标准是，**只启动采样组就能从模型生成一批轨迹，只启动训练组就能用保存的轨迹完成一次更新**。两者连起来时，只有 Driver 决定何时开始下一步。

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
    vLLM 服务及其 workers                 可选 Reference / Critic
               ^                             |
               +------ full_gather ----------+
                       IPC 或 HCCL
```

- **Driver** 只解析和校验一次配置，生成各组的设备、端点和模型配置。它不初始化训练进程组、不占 NPU、不接收模型对象。训练 rank 0 只负责组内协调。外层入口若已被 torchrun 多次启动，应拒绝进入新模式，避免重复启动服务。
- **RolloutGroup** 独立加载 tokenizer 和生成所需的模型元数据，核对 EOS、PAD 和模型身份。它持有 vLLM 服务、请求队列、环境和采样时实际可见的版本。推理 TP、DP、PCP 和并发限制由推理配置决定。一个逻辑请求只有一个环境执行者。
- **TrainGroup** 独占训练 mesh、模型、优化器、随机状态和训练驻留管理。组入口向所有 rank 下发同一序号的命令，再等待全组完成。涉及集合通信的调用必须先发给所有参与者，逐个发送并等待会死锁。Reference、Critic 先按现有配置留在组内。
- **权重发布** 是两组之间唯一需要直接协调的模型数据通路。训练端保留必要的传输客户端和发送者映射，不能借此启动推理服务或提交生成请求。物理设备、接收者和通信参数在启动时核对，独立进程仍需遵守共卡显存和传输限制。

首轮训练验证采用单机、同步 GRPO、内置单轮任务、规则奖励、分卡 vLLM。先验证进程边界和一次真实的权重变化，再接共卡。其他组合继续走现有入口，新入口对未覆盖组合明确报错。两种异步循环保持独立。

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
| `generate` | 返回原始 prompt 记录、轨迹和任务奖励，所有预期组完整，附实际采样版本 |
| `quiesce` | 停止接单并排空在途请求，共卡时还须确认推理已按配置休眠 |
| `update` | 所有训练 rank 完成目标计算和本步更新，返回聚合指标与候选版本 `v+1` |
| `publish` | 预期接收者全部完成加载，缓存处理完毕，推理已能以 `v+1` 服务 |
| `state.commit` | Driver 同时推进内存中的步数、数据游标和已发布版本，持久化仍遵守 checkpoint 周期 |

用同一批数据举例。假设本步有 4 个 prompt，每个采样 2 次，训练 DP=2、TP=2，推理 TP=1。Driver 为本步安排 8 条候选，采样组可自由合批和乱序完成。若打乱后的 prompt 顺序为 A、B、C、D，按原有交错分片，逻辑 DP0 接收 A、C 的 4 条，DP1 接收 B、D 的 4 条。每个 DP 内两个 TP rank 共享同一份输入。全局统计仍然只有 8 条候选。

### 批次怎么交给训练

1. Driver 复用[采样器](../hyper_rl/data/prompts.py)的 seed、epoch、截尾和分片规则，按逻辑 DP 生成计划。每个请求带运行 ID、步号、样本位置、组 ID 和候选序号。仅用 prompt 文本去重会误删重复样本。任务标签留在可信评分路径。
2. 采样组复用 [RolloutManager](../hyper_rl/rollout/manager.py) 和[数据合同](../hyper_rl/data/contracts.py)。返回 `PromptRecord` 与采样阶段的 `ExperienceBatch`，保留实际 token、mask、采样概率、奖励、版本及适用的 episode、call、路由信息。按计划还原顺序，拒绝缺项、重复、错版本及基础设施失败。
3. 初版用 Ray ObjectRef 传 CPU 批次分片，最多保留一个在途训练批次。Driver 按逻辑 DP 将分片发给各自的输入负责人，组内再分发。每个接收端校验命令序号和分片身份。记录每步字节数、序列化时间与主进程峰值内存，长轨迹需要时改传共享内存引用，等所有读者确认后释放。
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

[RolloutManager](../hyper_rl/ray/rollout/manager.py) 和 [ActorManager](../hyper_rl/ray/actor_manager.py) 分别启动各自的常驻进程，按切片顺序从 rank 0 编号。Critic 预留在 Actor 进程内，无需额外 bundle。默认两卡共卡时，两组各启动两个进程，每个进程申请 0.5 CPU 和 0.5 NPU。该比例只用于调度，不能隔离显存。当前入口在推理服务注册和训练设备核验后退出，Driver 负责释放 PG 和进程。训练模型与训练通信组尚未初始化。

1. **拆分组装。** 在 [build.py](../hyper_rl/trainer/build.py) 分离配置解析、训练组和采样组的构造。移除采样侧对训练模型 EOS 和训练 mesh 的依赖。用独立进程验证无训练环境变量时可以采样，无 vLLM 服务时可以回放固定批次训练。
2. **再拆循环。** 在 [trainer](../hyper_rl/trainer/) 增加 Driver 和组命令入口，CLI 显式选择新路径。在 Ray worker 中复用原同步循环的阶段实现。用 CPU 替身验证请求计数、乱序恢复、版本拒绝、超时退出、重复更新拦截、断点前后下一批索引一致。
3. **打通分卡发布。** 拆分 [weight_sync](../hyper_rl/weight_sync/) 的服务控制和权重传输。NPU 上至少跑两步，确保第一步有非零更新，第二步用新版本采样。固定输入对照旧路径的目标、loss、梯度和更新后权重，核对各推理分片及新版本首个请求。注入接收端失败验证无混合版本采样。
4. **扩展覆盖面。** 依次验证共卡、评估与恢复、RM、Teacher、PPO 和多轮 Agent。RM 必须在推理休眠后唤醒，在训练和发布前休眠。外部程序每次调用保留真实上下文，按 episode 做 GRPO。覆盖现有配方后再替换旧同步入口。
5. **验收完整流程。** 以相同的批次回放、版本和故障测试验收 Ray 路径。异步模式另行处理样本滞后、组消费和恢复，不能直接复用同步版本假设。

CPU 测试只验证调度和数据合同。设备短流程、分布式数值对照、学习效果和性能分别验收。

## Ray Rollout 与 SGLang 的进程设计

**实现边界。** [现有 Manager](../hyper_rl/ray/rollout/manager.py) 作为独立 CPU Ray Actor 管理 Router 和 [SGLangEngine](../hyper_rl/ray/rollout/engine.py)。已接入按副本启动和注册，实际 NPU 推理尚未验证。现有 vLLM 配方与发布实现不能直接作为 SGLang 的支持证据。

Ray 配方选择 `rollout.engine=sglang` 且有多个副本时，Manager 通过当前 Python 环境启动 [Router](../hyper_rl/ray/rollout/router.py)，监听 Manager 的 Ray 节点 IP。请在受信任的集群网络中使用。`rollout.router.port=0` 自动选端口，默认策略为 `cache_aware`。启动后最多等待 30 秒确认 `/workers` 返回注册表，空列表仅说明 Router 可访问。每个 Engine 在分配的设备集合中从本地设备 0 开始启动 SGLang，关闭 SGLang 内部 Ray 调度。Manager 等待所有副本通过 `/ready`，向 Router 注册并核对健康列表。Driver 验证完进程后关闭服务，尚无采样循环。

### Slime 的职责划分

[训练循环](https://github.com/THUDM/slime/blob/main/train.py) 按批调用远程 Manager。[启动代码](https://github.com/THUDM/slime/blob/main/slime/ray/placement_group.py) 给 Manager 配置一个 CPU、零 GPU，内部托管路径还创建独立的 ServingCluster，使采样控制进程重建时可以重新连接服务。[Manager](https://github.com/THUDM/slime/blob/main/slime/ray/rollout.py) 持有数据源和批次构建状态。[部署代码](https://github.com/THUDM/slime/blob/main/slime/backends/sglang_utils/deployment.py) 启动或复用 Router，按模型组织服务组。[Engine](https://github.com/THUDM/slime/blob/main/slime/backends/sglang_utils/sglang_engine.py) 启动 HTTP 服务并处理注册和权重管理。[采样代码](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py) 负责并发生成、评分和候选分组。

### HyperRL 第一版

当前路径使用一个常驻 CPU Ray Actor 作为 RolloutManager。Driver 传入已解析的配置和 rollout 的 RolePlacement。Manager 使用 PG 外一个 CPU，零 NPU。若集群 CPU 恰好全部被 PG 占用，启动前需额外规划控制进程资源。Manager 已持有 Router 子进程，同时持有 Engine 句柄，随作业退出。先不创建跨作业存活的 ServingCluster。

```text
Driver  ── generate(plan, version) ──> RolloutManager (CPU)
  │                                     │  轨迹执行器 + 评分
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

**先按副本规划，再创建进程。** 第一版每个副本限制在同一节点，允许多个节点各自运行副本。以两台各四卡、TP=2、无其他并行轴为例，每台两副本，Router 看见四个服务端点。每个副本独占对应的两个设备位置，共卡时另与训练共享。按节点分组后切分，单节点剩余卡不够组成副本时明确报错。仅按 IP 和卡号排序不能保证设备互联拓扑合适。

配置满足 `rollout.num_replicas × rollout.npus_per_replica = ray.rollout_num_npus`。每个副本运行一个 HTTP Server，普通并行模式下 `sglang.tp_size × sglang.dp_size = rollout.npus_per_replica`。单副本直接返回服务地址，多副本返回 Router 地址。

| 总卡数 | 副本数 | 每副本卡数 | TP | 内部 DP | HTTP 入口 |
| --- | --- | --- | --- | --- | --- |
| 4 | 1 | 4 | 2 | 2 | 直连 |
| 4 | 2 | 2 | 2 | 1 | Router |
| 4 | 4 | 1 | 1 | 1 | Router |

Manager 只保存副本句柄。PG 预留全部卡，每个 Engine 仅绑定副本的首个 bundle，启动时核对节点和首卡。仅对 Engine 禁用 Ray 自动设置可见设备，Server 子进程在加载 SGLang 前显式设置副本的完整卡表。其他 bundle 的推理份额在 PG 内仍可调度，Driver 不得再将这些份额分给其他任务。PACK 不能保证每节点卡数整除副本宽度，切片跨节点时启动失败。

**一次同步更新。** Manager 等待所有预期副本就绪、注册和版本一致，再接受采样。请求可以乱序完成，返回前按计划恢复并检查组完整性。Driver 只取摘要和分片引用。训练组直接消费对应分片。共卡时必须排空请求并确认推理释放显存后才开始训练。发布通过独立管理通路逐副本确认，普通 Router 负载均衡无法保证覆盖所有副本。缓存失效、版本核验和恢复完成后才放行下一步。超时、缺少副本或版本不一致时拒绝提交。退出时停止接单、关闭自管服务和 Router，最后释放 PG。

**验证顺序。** 单卡直连验证原始 token 和概率，再做双副本路由、慢请求和故障注入，然后验证共卡显存切换及一次非零更新后的全副本发布。多卡 TP 和跨机流量独立验收。具体管理 API 与权重格式需按目标 SGLang、Router 和 Ascend 版本实测。
