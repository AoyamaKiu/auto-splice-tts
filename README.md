# auto-splice-tts

> **AI 辅助制作声明**：本仓库代码与文档由 AI 辅助制作，经维护者审校后发布。

`auto-splice-tts`（自动切片活字印刷 TTS 工具箱）面向中文人力语音合成场景，提供音库构建流水线、本地桌面端与 REST API（表述性状态转移应用程序编程接口）。

工具从外部语音包按音节与连续词组动态切片拼接，无需加载本地 PyTorch 等大型推理框架即可运行。

- **作者**：青山奇宇（AoyamaKiu）
- **仓库地址**：`https://github.com/AoyamaKiu/auto-splice-tts`
- **开源协议**：[MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc)

> [!WARNING]
> **语音素材版权及免责声明**：本仓库仅开源工具程序、桌面端界面与构建工作流，不包含任何受版权保护的第三方音视频素材、干声文件或预制语音包。使用者须自行准备合法授权的素材，并对合成内容与分发行为承担全部法律责任。

## 核心特性

- **双层音库检索**：支持带声调单字索引与 2–4 字纯拼音连续词组贪心匹配，兼顾连读自然度与单字覆盖率。
- **四呼一致声韵拼装**：纯 `numpy` 实时截取声母与同调韵母交叉淡化拼装，匹配优先级高于方言模糊音，小素材库亦可逼近 412 音节全覆盖。
- **可视化拼装字工坊**：提供「拼装字」三栏 4 槽位界面（声母 / 介音 / 元音 / 韵尾），支持波形拖拽调长短与显式插入来源，保存即写入补丁层热生效。
- **英文自然拼读谐音**：内置热词直通、缩写逐字拼读与 Phonics 兜底规则，自动将英文词转换为中文拼音序列。
- **方言模糊音兜底**：精确音节与拼装均不可用时，按前后鼻音、平翘舌等方言模糊音规则回退匹配。
- **动态切片拼接**：基于 44.1kHz 单声道 OGG/Vorbis（开源有损音频格式）音频按毫秒级起止点动态裁切，支持交叉淡化与语速调节。
- **双模式运行入口**：内置 PyWebView 独立桌面窗口与本地开放 REST API；桌面窗口启动异常时自动清理 `:Zone.Identifier` 并无感回退至系统 Edge/Chrome `--app` 独立窗口。
- **非破坏式补丁闭环**：通过「词库微调」（含音节分类、多关键词检索与快捷键）与「新增与导出」保存裁切、拼音覆盖、权重调节、拼装字及新增语音，导出 `.huozi-patch.zip` 供社区共享与一键合入打包。

## 语音包构建工作流

本项目不仅包含轻量化桌面合成程序，还沉淀了一套基于 **AGY（Antigravity）`/swarm`** 多智能体协作机制的语音包自动化构建流水线，用于将大量原始视频切片转化为低体积、高覆盖率的带调音库：

```mermaid
flowchart LR
    S1["1. 人声分离与切段<br/>UVR5 + 44.1kHz OGG"] --> S2["2. 多模态并发听写<br/>多 Worker 并行转写"]
    S2 --> S3["3. GPU 强制对齐<br/>MMS_FA + 边界精修"]
    S3 --> S4["4. 索引与词组构建<br/>带调单字 + 2-4字词组"]
    S4 --> S5["5. 人工微调与合入<br/>补丁导出 + 社区共创"]
```

- **角色分工机制**：由统筹节点（Coordinator）负责任务拆分、契约制定与终审；多个轻量多模态节点并发完成音频听写与前端/脚本模块开发；对齐节点在本地 GPU 上执行毫秒级边界精修；独立验收节点（Verifier）负责端到端接口与数据核查。
- **核心工程收益**：用原生多模态听写替代易错的传统 ASR（自动语音识别），结合 44.1kHz OGG/Vorbis 动态切片，可将小时级干声音库体积压缩近 10 倍，并通过前端补丁闭环持续迭代语音质量。

完整的角色编排、五阶段命令与轻量模型防跑偏约束，见 [多智能体协作构建工作流（WORKFLOW.md）](WORKFLOW.md)。

## 快速上手

### 安装运行依赖

运行桌面端与本地 API 仅需轻量依赖（`numpy`、`soundfile`、`pypinyin`、`pywebview`），无需安装 GPU 驱动或深度学习框架。

1. 克隆仓库并进入根目录：

   ```powershell
   git clone https://github.com/AoyamaKiu/auto-splice-tts.git
   cd auto-splice-tts
   ```

2. 创建虚拟环境并安装运行时依赖：

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
   ```

   预期结果：终端无报错，完成 `numpy`、`soundfile`、`pypinyin` 与 `pywebview` 安装。

### 导入外挂语音包

将语音包压缩包（如 `zimin_v1.1.huozi.zip`）放入 `voicepacks/` 目录，或启动应用后直接拖入桌面窗口。

应用启动时自动扫描 `voicepacks/` 并加载可用语音包，不修改原始包体。

#### 示例语音包获取（外部网盘）

- **籽岷示例语音包（Google Drive）**：<https://drive.google.com/drive/folders/1c0ca-MoTuG5wNaFLGGsIJbVykwR9ikhm?usp=sharing>

> [!NOTE]
> 该外部语音包由作者基于公开切片二次剪辑整理，仅限粉丝同好非商用学习与娱乐交流，不随本仓库代码分发。若涉及原声权利人权益，请通过 GitHub Issue 联系，确认后立即移除链接。

### 启动桌面窗口

执行以下命令启动独立桌面应用：

```powershell
.\.venv\Scripts\python.exe -m src.huozi.desktop_app
```

预期结果：弹出 `auto-splice-tts` 桌面窗口，同时在本地 `http://127.0.0.1:8765` 启动 REST API。如需改用系统浏览器访问，可追加 `--browser` 参数。

### 启动无界面服务

仅需接口调用时，使用 `--headless` 参数启动后台 API 服务：

```powershell
.\.venv\Scripts\python.exe -m src.huozi.desktop_app --headless --port 8765
```

完整接口定义可通过 `GET http://127.0.0.1:8765/api/openapi.json` 获取。

### 打包便携版本

使用 PyInstaller 构建免安装 Windows 目录版：

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe scripts/build_portable.py
```

预期结果：在 `dist/portable/AutoSpliceTTS/` 生成 `AutoSpliceTTS.exe`、`AutoSpliceTTS.exe.config`、空 `voicepacks/` 目录与启动说明文件，并自动尝试将目录完整性重置为 Medium。追加 `--dry-run` 可仅预览打包命令。

## 目录结构

```text
auto-splice-tts/
├── data/                    # 标准音节表与标注 Schema
├── scripts/
│   ├── build_portable.py    # Windows 便携版打包脚本
│   ├── merge_patch.py       # 社区补丁预览与合入工具
│   └── portable_entry.py    # PyInstaller 独立启动入口
├── site/
│   └── index.html           # GitHub Pages 静态试听展示页骨架
├── src/
│   ├── aligner/             # 强制对齐、边界精修与覆盖率统计
│   ├── huozi/               # 合成引擎、桌面端、补丁管理与语音包加载器
│   │   └── ui/              # 桌面端前端静态页面
│   └── preprocess/          # 音轨提取、UVR5 人声分离、分段与 OGG 压缩
├── voicepacks/              # 外挂语音包目录（Git 忽略）
├── CONTRIBUTING.md          # 社区补丁提交与维护合入指南
├── WORKFLOW.md              # 多智能体协作构建工作流说明
├── pyproject.toml           # 项目元信息与可选构建依赖
├── requirements-runtime.txt # 桌面端与 API 轻量运行时依赖
└── README.md                # 项目主说明文档
```

## 文档导航

- [多智能体协作构建工作流（WORKFLOW.md）](WORKFLOW.md)：记录 AGY `/swarm` 编排架构、五阶段音库流水线与轻量模型工程约束。
- [社区贡献与补丁合入指南（CONTRIBUTING.md）](CONTRIBUTING.md)：说明 `.huozi-patch.zip` 导出步骤与维护者合入命令。
- [静态试听展示页骨架（site/index.html）](site/index.html)：面向 GitHub Pages 的零外部依赖浅色展示页模板。
