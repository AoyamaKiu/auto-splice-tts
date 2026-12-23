# 社区贡献与补丁合入指南

本指南说明语音包使用者的补丁导出流程，以及仓库维护者将社区补丁合入开发库的校验与执行方式。

## 非破坏式补丁机制

桌面端不会直接修改原始语音包。所有人工微调均保存在独立的补丁层中，覆盖以下 4 类修改：

| 修改类别 | 补丁字段 | 作用说明 |
| :--- | :--- | :--- |
| 边界裁切 | `trims` | 覆盖切片的起止毫秒点（`start_ms` / `end_ms`） |
| 拼音与权重覆盖 | `overrides` | 修正 `pinyin_tone`、`pinyin_seq` 或调整 `weight_boost` |
| 切片禁用 | `overrides.*.disabled` | 将低质量单字或词组标记为禁用，合入时写入黑名单 |
| 新增自定义与拼装语音 | `custom_clips` | 记录新增短语或「拼装字」工坊制作的 4 槽位拼装音节元数据（含 `splice_recipe` 配方）及 `clips/*.ogg` 压缩音频 |

## 导出社区补丁

普通用户完成试听校对后，可按以下顺序生成可提交的补丁包：

1. 启动 `auto-splice-tts` 桌面端，加载待校对的语音包。
2. 切换至**词库微调**页签，使用多关键词检索、按音节分类或快捷键（`Space` / `C` / `S` / `D` / `←` `→` / `R`）快速裁切边界、修正拼音与权重或禁用异常切片。
3. 切换至**拼装字**页签，对缺失音节从右侧音节来源显式插入声母、介音、元音与韵尾，拖拽波形长度并保存至词库。
4. 切换至**新增与导出**页签，可上传合规自录或授权音频并裁切注册为自定义切片。
5. 单击**导出修改补丁 (.huozi-patch.zip)**，保存补丁压缩包。

   预期结果：压缩包根目录包含 `patch.json`；若存在新增或拼装切片，同时包含 `clips/*.ogg` 音频文件。

6. 将补丁包附带修改说明提交至仓库 Issue 或 Pull Request。

> [!IMPORTANT]
> 提交新增音频前，须确认相应素材具备合法授权，不含受版权保护的未授权第三方音视频片段。

## 合入社区补丁

维护者收到 `.huozi-patch.zip` 后，使用 `scripts/merge_patch.py` 先预览再合入，脚本内置 Zip Slip 路径穿越校验。

### 执行只读预览

默认运行 `--dry-run` 模式，仅解析补丁内容与统计信息，不修改任何本地文件：

```powershell
.\.venv\Scripts\python.exe scripts/merge_patch.py path/to/contrib.huozi-patch.zip --dry-run
```

预期结果：终端输出 `schema_version`、`base_pack_id`，以及裁切、覆盖、禁用和新增音频的逐条清单与文件状态（`OK` 或 `MISSING`）。

### 执行备份合入

确认预览内容无误后，追加 `--apply` 执行备份并写入开发库。可通过 `--tag` 指定新增音频归档目录名：

```powershell
.\.venv\Scripts\python.exe scripts/merge_patch.py path/to/contrib.huozi-patch.zip --apply --tag contributor_01
```

合入操作自动执行以下步骤：

1. 将现有 `custom_trims.json`、`blacklist.json` 与 `community_overrides.json` 备份至 `work/patch_backups/<UTC时间戳>/`。
2. 增量合并裁切范围至 `output/huozi_bank/custom_trims.json`。
3. 增量合并禁用 ID 至 `output/huozi_bank/blacklist.json`（按 `phr_` 前缀区分词组与单字）。
4. 增量合并拼音与权重覆盖至 `output/huozi_bank/community_overrides.json`。
5. 将新增与拼装音频拷贝至 `work/segments_ogg/COMMUNITY_<tag>/`，并生成 `output/huozi_bank/community_merge_<tag>.json` 合并清单。

合入完成后，执行以下命令即可自动读取 `custom_trims.json`、`blacklist.json`、`community_overrides.json` 与 `community_merge_*.json`，生成包含全部社区修改的新版本语音包：

```powershell
.\.venv\Scripts\python.exe -m src.huozi.pack_voicepack --pack-id zimin_v1.1 --version 1.1.0
```

### 合入命令参数

| 参数名 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `patch_zip` | string | 是 | 待合入的 `.huozi-patch.zip` 文件路径 |
| `--dry-run` | flag | 否 | 只读预览补丁变更摘要（默认模式） |
| `--apply` | flag | 否 | 执行备份并合入开发库（与 `--dry-run` 互斥） |
| `--tag` | string | 否 | `COMMUNITY_<tag>` 目录标签，默认由文件名推导 |
| `--bank-dir` | string | 否 | 开发音库索引目录，默认 `output/huozi_bank` |
| `--ogg-root` | string | 否 | 分段 OGG 根目录，默认 `work/segments_ogg` |
| `--backup-root` | string | 否 | 变更前备份根目录，默认 `work/patch_backups` |
