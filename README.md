# verl-architecture

# verl 项目架构分析

## 一、项目概述

**verl** (Volcano Engine Reinforcement Learning) 是一个用于大语言模型（LLM）的强化学习训练库，由字节跳动 Seed 团队发起并维护。它是论文 [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256v2) 的开源实现。

### 核心定位
- **灵活的 RL 算法扩展**：支持 PPO、GRPO、GSPO、ReMax、REINFORCE++、RLOO、PRIME、DAPO 等多种算法
- **无缝集成现有 LLM 基础设施**：支持 FSDP、FSDP2、Megatron-LM、vLLM、SGLang 等框架
- **高效的设备映射**：支持灵活的模型放置策略，实现高效的资源利用和可扩展性

---

## 二、核心架构设计：HybridFlow

### 2.1 设计理念

verl 采用 **HybridFlow** 架构，核心思想是**分离控制流（Control Flow）和计算流（Computation Flow）**：

```
┌─────────────────────────────────────────────────────────┐
│                   控制流 (单进程)                        │
│  - 定义 RL 算法的执行逻辑                                │
│  - 管理训练循环、数据流                                 │
│  - 协调各个 Worker 组                                   │
└─────────────────────────────────────────────────────────┘
                        ↓ ↑
             数据传递 (DataProto)
                        ↓ ↑
┌─────────────────────────────────────────────────────────┐
│                   计算流 (多进程)                        │
│  - Actor Worker Group (策略模型)                         │
│  - Critic Worker Group (价值模型)                        │
│  - Rollout Worker Group (生成推理)                       │
│  - Reward Model Worker Group (奖励模型)                  │
└─────────────────────────────────────────────────────────┘
```

### 2.2 架构优势

**优势：**
1. **代码复用性强**：计算流（如 FSDP、Megatron）可以独立实现和复用
2. **算法扩展简单**：控制流在单进程中实现，易于编写新的 RL 算法
3. **解耦设计**：计算和控制的解耦使得系统更加模块化

**权衡：**
- 需要额外的数据通信开销（控制器与计算进程之间的数据传输）

---

## 三、核心组件架构

### 3.1 目录结构

```
verl/
├── protocol.py              # 数据协议核心：DataProto
├── base_config.py           # 配置基类
├── trainer/                  # 训练器模块
│   ├── main_ppo.py          # PPO 入口函数
│   ├── ppo/
│   │   └── ray_trainer.py   # Ray 分布式 PPO 训练器
│   └── config/              # 配置文件（YAML）
├── workers/                  # Worker 实现
│   ├── actor/               # Actor（策略模型）Worker
│   ├── critic/              # Critic（价值模型）Worker
│   ├── rollout/             # Rollout（生成）Worker
│   ├── reward_model/        # Reward Model Worker
│   ├── fsdp_workers.py      # FSDP 后端 Worker
│   └── megatron_workers.py  # Megatron 后端 Worker
├── single_controller/        # 单控制器架构
│   ├── base/
│   │   ├── worker.py        # Worker 基类
│   │   └── worker_group.py  # WorkerGroup 基类
│   └── ray/
│       └── base.py          # Ray WorkerGroup 实现
├── models/                   # 模型支持
│   ├── transformers/        # HuggingFace Transformers
│   ├── mcore/               # Megatron-Core 支持
│   └── registry.py          # 模型注册表
└── utils/                    # 工具函数
    ├── dataset/             # 数据集处理
    ├── reward_score/        # 奖励函数
    └── ...
```

### 3.2 数据协议：DataProto

**位置**：`verl/protocol.py`

`DataProto` 是 verl 中**数据交换的标准协议**，用于在控制器和 Worker 之间传递数据。

**核心结构**：
```python
@dataclass
class DataProto:
    batch: TensorDict              # 张量数据（torch.Tensor）
    non_tensor_batch: dict         # 非张量数据（numpy.ndarray）
    meta_info: dict                # 元信息
```

**关键特性**：
- 支持序列化/反序列化（用于 Ray 跨进程传输）
- 支持切片、索引、拼接等操作
- 支持设备迁移（CPU ↔ GPU）
- 支持批处理操作（chunk、split、concat）

**使用场景**：
- Rollout 生成的数据 → 控制器
- 控制器 → Actor/Critic 训练数据
- 奖励计算结果的传递

### 3.3 训练器架构：RayPPOTrainer

**位置**：`verl/trainer/ppo/ray_trainer.py`

**核心职责**：
1. **Worker Group 管理**：创建和管理各个角色的 Worker Group
2. **训练循环**：实现 PPO 算法的训练流程
3. **资源管理**：通过 ResourcePoolManager 管理 GPU 资源

**训练流程**（简化版）：
```python
class RayPPOTrainer:
    def fit(self):
        # 1. 初始化 Worker Groups
        self._init_worker_groups()
        
        # 2. 训练循环
        for epoch in range(num_epochs):
            # 2.1 Rollout：生成样本
            rollout_data = self.rollout_wg.generate(prompts)
            
            # 2.2 计算奖励
            reward_data = self.reward_fn(rollout_data)
            
            # 2.3 计算优势（如果需要 Critic）
            if self.use_critic:
                advantage_data = self.critic_wg.compute_advantage(reward_data)
            
            # 2.4 Actor 训练
            self.actor_wg.train(advantage_data)
            
            # 2.5 Critic 训练（可选）
            if self.use_critic:
                self.critic_wg.train(advantage_data)
```

### 3.4 Worker Group 架构

**位置**：`verl/single_controller/ray/base.py`

**核心概念**：

1. **Worker**：单个计算进程，运行在特定 GPU 上
   - 例如：一个 Actor Worker 负责策略模型的前向/反向传播

2. **WorkerGroup**：一组 Worker 的集合，作为控制器与 Worker 之间的代理
   - 提供统一接口调用多个 Worker
   - 处理数据分发（dispatch）和收集（collect）

3. **ResourcePool**：资源池，定义一组 GPU 资源
   - 支持跨节点资源分配
   - 支持 Worker 的并置（colocation）策略

**WorkerGroup 的关键方法**：
```python
class RayWorkerGroup:
    def spawn(self):              # 创建 Worker 实例
    def dispatch(self, data):      # 分发数据到各个 Worker
    def collect(self, futures):    # 收集各个 Worker 的结果
    def call_method(self, method, *args):  # 调用 Worker 方法
```

### 3.5 Worker 实现

#### 3.5.1 Actor Worker
**位置**：`verl/workers/actor/`

**职责**：
- 策略模型的前向传播（计算 log_probs）
- 策略模型的训练（PPO loss 计算和反向传播）
- 支持 FSDP 和 Megatron 两种后端

**关键方法**：
- `forward()`: 前向传播
- `train()`: 训练更新
- `get_actor_weights()`: 获取模型权重（用于同步到 Rollout）

#### 3.5.2 Critic Worker
**位置**：`verl/workers/critic/`

**职责**：
- 价值模型的前向传播（计算 value）
- 价值模型的训练
- 优势估计（GAE）

#### 3.5.3 Rollout Worker
**位置**：`verl/workers/rollout/`

**职责**：
- 使用策略模型生成文本序列
- 支持多种推理后端：
  - **vLLM**：高性能推理引擎
  - **SGLang**：结构化生成语言
  - **HuggingFace Transformers**：标准实现

**关键特性**：
- 异步推理支持
- 多轮对话支持
- 工具调用支持

#### 3.5.4 Reward Model Worker
**位置**：`verl/workers/reward_model/`

**职责**：
- 计算模型奖励（model-based reward）
- 支持 Megatron 后端的大规模奖励模型

### 3.6 模型支持架构

**位置**：`verl/models/`

**支持的模型架构**：
1. **Transformers**（`verl/models/transformers/`）
   - 基于 HuggingFace Transformers
   - 支持：Llama、Qwen、Gemma、DeepSeek 等

2. **Megatron-Core**（`verl/models/mcore/`）
   - 支持 3D 并行（数据并行、张量并行、流水线并行）
   - 支持 MoE（Mixture of Experts）模型
   - 支持大规模模型（如 671B）

**模型注册机制**：
- `verl/models/registry.py` 提供模型注册表
- 支持动态加载和扩展新模型

---

## 四、执行流程

### 4.1 初始化阶段

```
1. 创建 ResourcePoolManager
   └─> 定义各个角色的 GPU 资源分配

2. 创建 WorkerGroup
   ├─> ActorRolloutRefWorkerGroup (策略模型 + 生成)
   ├─> CriticWorkerGroup (价值模型)
   └─> RewardModelWorkerGroup (奖励模型)

3. 初始化模型
   └─> 加载预训练权重、配置分布式环境
```

### 4.2 训练阶段（PPO 示例）

```
┌─────────────────────────────────────────────────────────┐
│ 1. Rollout 阶段                                         │
│    Controller → RolloutWorkerGroup                      │
│    - 输入：prompts (DataProto)                          │
│    - 输出：generated sequences (DataProto)              │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 2. 奖励计算阶段                                          │
│    Controller → RewardManager                           │
│    - 输入：generated sequences                          │
│    - 输出：rewards (DataProto)                          │
│    - 支持：函数奖励（如 GSM8K 验证）、模型奖励          │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 3. 优势估计阶段（如果使用 Critic）                       │
│    Controller → CriticWorkerGroup                       │
│    - 输入：rewards + generated sequences                │
│    - 输出：advantages (DataProto)                       │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 4. Actor 训练阶段                                        │
│    Controller → ActorWorkerGroup                        │
│    - 输入：advantages + generated sequences             │
│    - 计算：PPO loss、KL penalty                          │
│    - 输出：训练指标                                      │
└─────────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────────┐
│ 5. Critic 训练阶段（可选）                               │
│    Controller → CriticWorkerGroup                       │
│    - 输入：rewards + generated sequences                │
│    - 计算：value loss                                    │
└─────────────────────────────────────────────────────────┘
```

### 4.3 数据流示例

```python
# 1. Rollout
prompts = DataProto.from_dict(tensors={"input_ids": ...})
rollout_data = rollout_wg.generate(prompts)  # DataProto

# 2. 奖励计算
rewards = reward_fn(rollout_data)  # DataProto

# 3. 优势估计
advantages = critic_wg.compute_advantage(rewards)  # DataProto

# 4. Actor 训练
actor_wg.train(advantages)  # 返回训练指标
```

---

## 五、关键技术特性

### 5.1 3D-HybridEngine

**问题**：在训练和生成阶段之间切换时，需要重新分片（resharding）模型，导致内存冗余和通信开销。

**解决方案**：3D-HybridEngine
- 消除内存冗余
- 显著减少通信开销
- 支持高效的模型权重同步

**位置**：`verl/workers/sharding_manager/`

### 5.2 灵活的并行策略

**支持的后端**：
1. **FSDP / FSDP2**
   - 数据并行 + 模型分片
   - 支持 CPU offloading
   - 支持 LoRA

2. **Megatron-LM**
   - 3D 并行（数据并行、张量并行、流水线并行）
   - 支持 MoE 模型
   - 支持专家并行

3. **推理后端**
   - vLLM：高性能推理
   - SGLang：结构化生成、多轮对话
   - HuggingFace Transformers：标准实现

### 5.3 多算法支持

**已实现的算法**：
- **PPO**：Proximal Policy Optimization
- **GRPO**：Group Relative Policy Optimization
- **GSPO**：Group-wise Supervised Policy Optimization
- **ReMax**：Reward Maximization
- **REINFORCE++**：改进的 REINFORCE
- **RLOO**：Reward-weighted Log-likelihood Optimization
- **PRIME**：Process Reinforcement through Implicit Rewards
- **DAPO**：Data-Augmented Policy Optimization

**扩展机制**：
- 通过继承 `RayPPOTrainer` 实现新算法
- 自定义训练循环和数据处理逻辑

### 5.4 奖励机制

**支持的奖励类型**：
1. **函数奖励**（Function-based Reward）
   - 可验证奖励（如数学题验证、代码执行）
   - 位置：`verl/utils/reward_score/`

2. **模型奖励**（Model-based Reward）
   - 奖励模型（Reward Model）
   - 支持大规模奖励模型（Megatron 后端）

3. **混合奖励**
   - 可以组合多种奖励源

---

## 六、扩展性设计

### 6.1 添加新算法

**步骤**：
1. 继承 `RayPPOTrainer`
2. 重写 `fit()` 方法实现训练循环
3. 定义所需的数据处理逻辑
4. 配置 Worker Group 和资源分配

**示例**：见 `recipe/` 目录下的各种算法实现

### 6.2 添加新模型

**步骤**：
1. 在 `verl/models/` 下实现模型类
2. 注册到 `verl/models/registry.py`
3. 实现对应的 Worker（如果需要特殊处理）

### 6.3 添加新后端

**步骤**：
1. 实现对应的 Worker 类（继承基类）
2. 实现模型初始化和训练逻辑
3. 配置资源分配策略

---

## 七、性能优化

### 7.1 序列长度平衡

**位置**：`verl/utils/seqlen_balancing.py`

**功能**：
- 根据序列长度动态分配工作负载
- 减少 padding 开销
- 提高 GPU 利用率

### 7.2 激活值卸载

**位置**：`verl/utils/activation_offload.py`

**功能**：
- 将激活值卸载到 CPU
- 减少 GPU 内存占用

### 7.3 异步执行

**特性**：
- 支持异步 Rollout（`verl/workers/rollout/sglang_rollout/async_sglang_server.py`）
- 支持异步奖励计算
- 提高整体吞吐量

---

## 八、总结

### 8.1 架构优势

1. **模块化设计**：控制流和计算流分离，易于扩展和维护
2. **灵活的后端支持**：支持多种训练和推理后端
3. **高效的资源利用**：3D-HybridEngine 等技术优化内存和通信
4. **易于扩展**：清晰的接口设计，便于添加新算法和模型

### 8.2 适用场景

- **大规模 LLM 的 RLHF 训练**
- **多算法研究和实验**
- **生产环境的 RL 训练**
- **需要灵活资源分配的场景**

### 8.3 技术栈

- **分布式框架**：Ray
- **深度学习框架**：PyTorch
- **数据处理**：TensorDict
- **配置管理**：Hydra (OmegaConf)
- **模型支持**：HuggingFace Transformers, Megatron-LM
- **推理引擎**：vLLM, SGLang

---

## 九、第三方库依赖

verl 项目依赖大量第三方库来实现其功能。以下是按功能分类的主要第三方库：

### 9.1 核心框架库

| 库名 | 版本要求 | 说明 |
|------|---------|------|
| **ray[default]** | >=2.41.0 | 分布式计算框架，用于多进程 Worker 管理和任务调度 |
| **torch** | - | PyTorch 深度学习框架（通过 CUDA/NPU 环境提供） |
| **transformers** | - | HuggingFace Transformers，提供预训练模型和工具 |
| **tensordict** | >=0.8.0,<=0.10.0,!=0.9.0 | 张量字典库，用于批量张量数据管理，是 DataProto 的核心依赖 |

### 9.2 分布式训练与优化

| 库名 | 说明 |
|------|------|
| **accelerate** | HuggingFace 的分布式训练加速库，简化多 GPU/多节点训练 |
| **peft** | Parameter-Efficient Fine-Tuning，支持 LoRA 等高效微调方法 |
| **flash-attn** | Flash Attention 实现，优化注意力计算的内存和速度 |
| **liger-kernel** | 高性能 CUDA 内核库，用于优化计算 |

### 9.3 推理引擎（可选）

| 库名 | 版本要求 | 说明 |
|------|---------|------|
| **vllm** | >=0.8.5,<=0.11.0 | 高性能 LLM 推理引擎，支持 PagedAttention 和连续批处理 |
| **sglang[srt,openai]** | ==0.5.5 | 结构化生成语言框架，支持多轮对话和工具调用 |
| **mbridge** | - | Megatron-Core 桥接库，用于 Megatron 后端支持 |

### 9.4 数据处理

| 库名 | 版本要求 | 说明 |
|------|---------|------|
| **datasets** | - | HuggingFace Datasets，用于数据集加载和处理 |
| **pandas** | - | 数据分析和处理库 |
| **numpy** | <2.0.0 | 数值计算库 |
| **pyarrow** | >=19.0.0 | Apache Arrow Python 绑定，用于高效数据序列化 |
| **torchdata** | - | PyTorch 数据加载和预处理工具 |
| **dill** | - | 增强版 pickle，支持序列化更多 Python 对象 |

### 9.5 配置与工具

| 库名 | 说明 |
|------|------|
| **hydra-core** | 配置管理框架，支持 YAML 配置和命令行覆盖 |
| **packaging** | >=20.0 | 版本解析和比较工具 |
| **codetiming** | 代码执行时间测量工具 |
| **pybind11** | C++/Python 绑定工具，用于 C++ 扩展 |

### 9.6 实验跟踪与可视化

| 库名 | 说明 |
|------|------|
| **wandb** | Weights & Biases，实验跟踪和可视化平台 |
| **tensorboard** | TensorFlow 的可视化工具，用于训练指标可视化 |

### 9.7 奖励计算相关（可选）

| 库名 | 说明 |
|------|------|
| **math-verify** | 数学验证库，用于数学题的奖励计算 |
| **latex2sympy2_extended** | LaTeX 到 SymPy 转换，用于数学表达式解析 |
| **mathruler** | 数学规则验证库（地理相关） |
| **qwen_vl_utils** | Qwen 视觉语言模型工具（多模态支持） |

### 9.8 Web 服务（可选）

| 库名 | 说明 |
|------|------|
| **fastapi** | 现代 Web API 框架，用于异步推理服务 |
| **uvicorn** | ASGI 服务器，用于运行 FastAPI 应用 |

### 9.9 其他工具库

| 库名 | 说明 |
|------|------|
| **pylatexenc** | LaTeX 编码处理工具 |
| **trl** | <=0.9.6 | Transformers Reinforcement Learning 库（可选） |
| **TransferQueue** | ==0.1.2.dev0 | 数据传输队列库（可选） |
| **pyext** | Python 扩展工具（PRIME 算法需要） |

### 9.10 测试相关（开发依赖）

| 库名 | 说明 |
|------|------|
| **pytest** | Python 测试框架 |
| **pytest-asyncio** | pytest 的异步支持插件 |
| **pytest-rerunfailures** | pytest 重试失败测试的插件 |
| **pre-commit** | Git 提交前钩子工具 |
| **py-spy** | Python 性能分析工具 |

### 9.11 依赖安装方式

项目支持通过 `extras_require` 安装可选依赖：

```bash
# 基础安装
pip install verl

# 安装特定后端支持
pip install verl[vllm]      # vLLM 推理后端
pip install verl[sglang]    # SGLang 推理后端
pip install verl[mcore]     # Megatron-Core 后端
pip install verl[gpu]        # GPU 优化库（flash-attn, liger-kernel）
pip install verl[math]       # 数学验证库
pip install verl[geo]        # 地理相关工具
pip install verl[prime]      # PRIME 算法支持
pip install verl[transferqueue]  # TransferQueue 支持
pip install verl[test]       # 测试工具
```

### 9.12 关键依赖说明

**核心依赖（必须）**：
- **Ray**：分布式执行的核心，所有 Worker 都通过 Ray 进行管理和通信
- **TensorDict**：数据协议的基础，所有 Worker 间的数据交换都使用 TensorDict
- **Transformers**：模型加载和基础操作的标准库
- **PyTorch**：深度学习计算的基础框架

**重要可选依赖**：
- **vLLM / SGLang**：高性能推理引擎，大幅提升生成速度
- **Megatron-Core (mbridge)**：支持超大规模模型（如 671B）的训练
- **Flash Attention**：优化注意力计算，减少内存占用和提高速度

---

## 十、参考资料

- [HybridFlow 论文](https://arxiv.org/abs/2409.19256v2)
- [verl 文档](https://verl.readthedocs.io/)
- [GitHub 仓库](https://github.com/volcengine/verl)

