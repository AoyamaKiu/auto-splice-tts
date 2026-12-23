# 多智能体协作构建工作流

本项目工程实现与音库构建流程基于 **AGY（Antigravity）** 的 `/swarm` 多智能体协作机制，将任务调度、音频听写、本地对齐与独立验收拆分为职责隔离的角色。

## 编排架构

下图展示 `/swarm` 多智能体协作拓扑与共享消息板通信方式：

```mermaid
flowchart LR
    C["Coordinator (统筹规划与验收)"]
    M["Stall Monitor (卡顿巡检)"]
    subgraph L["多模态听写池"]
        L1["Listener-1 (并行音频听写)"]
        L2["Listener-2 (并行音频听写)"]
    end
    subgraph E["工程与对齐节点"]
        W1["Preprocess Worker (分离与压缩)"]
        W2["Align & App Worker (对齐与合成)"]
    end
    V["Verifier (独立契约联调验收)"]

    C -->|"任务分片与配额控制"| L
    C -->|"工程指派与接口契约"| E
    M -.->|"超时告警"| C
    L -->|"JSON 标注产物"| W2
    W1 -->|"分段 OGG 清单"| L
    W2 -->|"构建产物与接口"| V
    V -->|"验收报告或缺陷单"| C
```

## 角色分工

| 角色 | 核心职责 | 独占边界 |
| :--- | :--- | :--- |
| `Coordinator` | 需求拆解、任务分片、进度巡检、配额断点控制与最终收口 | 消息板全局调度 |
| `Listener`（多实例并发） | 读取分段音频，输出逐字转录、实际读音拼音与质量标记 | 指定分片的标注 JSON |
| `Preprocess Worker` | 执行 UVR5（人声分离工具）干声分离、静音切段与 OGG 压缩 | `src/preprocess/`、分段清单 |
| `Align & App Worker` | 执行 GPU 强制对齐、索引构建、合成引擎与桌面端开发 | `src/aligner/`、`src/huozi/` |
| `Verifier` | 独立执行接口契约测试、音频可播放性校验与端到端联调 | 只读验证与测试报告 |
| `Stall Monitor` | 定时巡检长时间无响应节点并上报阻塞告警 | 仅在检测到卡顿时发帖 |

## 核心工具链

整套流水线将「重型建库阶段」与「轻量运行阶段」解耦，各环节使用的核心工具如下：

| 环节 | 工具与库 | 用途说明 |
| :--- | :--- | :--- |
| 多智能体编排 | `AGY（Antigravity）/swarm` | 提供共享消息板、角色隔离、并行派发与卡顿监控 |
| 多模态听写 | 原生多模态大模型（如 Gemini Helium） | 直接读取分段音频输出带实际读音的 JSON 标注，替代易错的传统 ASR（自动语音识别） |
| 人声分离 | `UVR5`（`audio-separator` + `UVR-MDX-NET-Inst_HQ_3.onnx`） | 从含背景音乐与游戏音效的原始视频中提取干净人声 |
| 音频处理与压缩 | `FFmpeg`、`soundfile`、`numpy` | 执行静音切段、44.1kHz 单声道 OGG/Vorbis（`-q:a 4.0`）压缩与毫秒级动态切片 |
| 强制对齐与拼音 | `PyTorch`、`torchaudio`（`MMS_FA`）、`pypinyin` | 在本地 GPU（CUDA）上计算字级起止时间戳，配合能量梯度精修边界 |
| 桌面端与打包 | `PyWebView`、`PyInstaller` | 提供独立桌面窗口与开放 REST API，打包时剥离 `torch` 仅保留轻量运行时依赖 |

## 五阶段音库流水线

整套音库构建流程按 5 个阶段递进流转：

```mermaid
flowchart TD
    S1["阶段 1: 人声分离与静音切段 (UVR5 + OGG 44.1kHz)"]
    S2["阶段 2: 多模态并发听写与 Schema 校验"]
    S3["阶段 3: GPU 强制对齐与边界精修 (MMS_FA)"]
    S4["阶段 4: 双层索引构建 (单字 + 2-4 字词组)"]
    S5["阶段 5: 桌面端微调与社区补丁合入"]

    S1 --> S2 --> S3 --> S4 --> S5
    S5 -.->|"反馈新切片与裁切修正"| S4
```

### 人声分离与静音切段

调用 UVR5（`UVR-MDX-NET-Inst_HQ_3.onnx`）从原始音轨分离干声，按停顿切分为 10–25 秒短句。

随后使用 OGG/Vorbis 44.1kHz 单声道格式压缩落盘，并增量写入分段清单 JSON，供后续听写与动态切片直接读取。

### 多模态并发听写与校验

多名 `Listener` 并行读取分段音频，严格按 `data/annotation_schema.json` 输出逐字纯中文文本、无调拼音序列与可用性标识。

落盘前执行 Schema 字段校验；遇到音频读取不可用（`unavailable`）时严禁推测补全，必须标记为 `usable: false` 并上报重听。

### GPU 强制对齐与边界精修

加载 `torchaudio.pipelines.MMS_FA`（多语言强制对齐模型）在本地 GPU 上计算字级起止时间戳。

随后结合短时能量梯度修正声韵母切点，并对片段尾音施加平滑淡出，抑制拼接爆音与低能量拖尾。

### 双层索引构建

基于精修切片分别生成带调单字索引与 2–4 字纯拼音连续词组索引，同时写入以下检索能力：

- **情绪打分**：结合音高起伏与能量特征计算夸张度，支持「夸张」与「平稳」风格切换。
- **语气词通配**：对高频语气助词单独归档，避免生硬切音破坏语流。
- **声韵实时拼装**：接入 `src/huozi/syllable_splicer.py`，按四呼一致原则选取声母并匹配同调韵母，优先于模糊音执行兜底。
- **模糊音映射**：建立方言模糊音兜底表，缓解精确音节缺失问题。
- **英文自然拼读**：接入 `src/huozi/en_phonics.py`，实现热词直通、缩写拼读与 Phonics 兜底。

### 桌面端微调与补丁闭环

构建完成的索引与 OGG 音频打包为外挂语音包，载入 `auto-splice-tts` 桌面端试听与微调。

用户可在「词库微调」「拼装字」与「新增与导出」页签完成裁切、改拼音、权重调整、4 槽位音素拼装与新增切片；所有修改写入独立补丁层并可通过 `.huozi-patch.zip` 导出。维护者经 `scripts/merge_patch.py --apply` 合入后，直接运行 `src/huozi/pack_voicepack.py` 即可自动将社区补丁与拼装音节固化至新版本语音包。

## 仓库初始化与建库步骤

复现本工作流或基于自有合法素材构建新语音包时，可按以下步骤初始化仓库并推进流程。

### 初始化代码仓库

1. 克隆本仓库作为模板，或在本地新建空仓库并复制 `src/`、`scripts/`、`data/` 与配置文件：

   ```powershell
   git clone https://github.com/AoyamaKiu/auto-splice-tts.git
   cd auto-splice-tts
   ```

2. 核对 `.gitignore`，确保以下目录与文件类型始终处于忽略状态，防止原始音视频、模型缓存与语音包误提交至 Git：
   - 运行与构建目录：`.venv/`、`.cache/`、`work/`、`output/`、`voicepacks/`、`dist/`、`build/`
   - 媒体与模型权重：`*.mp4`、`*.wav`、`*.ogg`、`*.mp3`、`*.flac`、`*.zip`、`*.onnx`、`*.pth`

3. 将待处理的原始视频或干声文件放在仓库外的独立素材目录，保持代码仓库精简。

### 配置建库与分离环境

1. 创建虚拟环境并安装完整建库依赖（仅运行桌面端时安装 `requirements-runtime.txt` 即可）：

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. 确保系统 `PATH` 中包含 `ffmpeg`，并准备 `UVR5` 分离环境（`audio-separator` 与 `UVR-MDX-NET-Inst_HQ_3.onnx` 模型）。
3. 通过环境变量注入本地素材与模型路径，避免在脚本中硬编码本机绝对路径：

   ```powershell
   $env:HUOZI_SOURCE_DIR = "D:\path\to\raw_videos"
   $env:UVR_BRIDGE_DIR   = "D:\path\to\uvr_env"
   $env:UVR_MODEL_DIR    = "D:\path\to\uvr_models"
   ```

### 执行五阶段构建流程

1. **预处理与压缩**：依次执行人声提取、静音切段与 OGG 压缩，生成分段清单：

   ```powershell
   .\.venv\Scripts\python.exe -m src.preprocess.extract_vocals
   .\.venv\Scripts\python.exe -m src.preprocess.segment_audio
   .\.venv\Scripts\python.exe -m src.preprocess.compress_segments
   ```

2. **多模态并发听写**：在 AGY 中通过 `/swarm` 启动多实例听写节点，按分段清单并行读取 OGG 音频，输出符合 `data/annotation_schema.json` 规范的标注 JSON 至 `work/annotations/`。
3. **强制对齐与建库**：在本地 GPU 上执行强制对齐，并构建单字与连续词组索引：

   ```powershell
   .\.venv\Scripts\python.exe -m src.aligner.slice_aligner --no-write-wav
   .\.venv\Scripts\python.exe -m src.huozi.build_tonal_bank
   .\.venv\Scripts\python.exe -m src.huozi.build_phrase_bank
   ```

4. **打包外挂语音包**：将过滤黑名单、固化裁切后的索引与引用到的 OGG 打包为标准语音包：

   ```powershell
   .\.venv\Scripts\python.exe -m src.huozi.pack_voicepack --pack-id my_voice_v1
   ```

   预期结果：在 `voicepacks/my_voice_v1/` 生成本地可用目录，并在 `dist/voicepacks/my_voice_v1.huozi.zip` 生成可独立分享的压缩包。

## 轻量模型工程约束

大规模并发听写与辅助编码阶段常使用轻量模型（如 Flash 档的 Gemini Helium）。为降低幻觉与跨文件冲突，协作过程执行 5 项硬约束：

1. **文件所有权隔离**：每名 Worker 仅允许读写被分配的目录或分片文件，严禁跨界修改其他成员负责的模块。
2. **显式契约约束**：模块交互与接口字段统一以 JSON Schema 或 OpenAPI 3.0 规范固定，禁止各节点自行变更字段命名。
3. **禁止越权红线**：遇权限受限、素材缺失或环境依赖异常时直接上报 `Coordinator`，禁止绕过校验或伪造结果。
4. **独立验收闭环**：代码与构建产物须由非作者角色的 `Verifier` 执行独立校验，报告缺陷后由原模块作者修复。
5. **上下文与配额控制**：单节点处理固定批次后主动切换全新短上下文 Worker，避免长对话触发音频丢失；低配额告警时立即停止派发新批次并固化当前可运行产物。
