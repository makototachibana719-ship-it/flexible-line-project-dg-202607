# DG-202607 多工艺柔性产线项目

本仓库是 `flexible_line_project` 的 GitHub 源码快照，面向代码审查、协作开发和系统复现。

## 项目组成

- `configs/`：Cable Routing、Object Grasping、Peg Insertion 及训练/评测配置。
- `training/`：三工艺训练、恢复、检查点适配和运行时封装。
- `evaluation/`：单技能验证与评测入口。
- `scripts/`：数据审计、训练、诊断、验收及交付脚本。
- `external/serl/`：项目当前使用的 SERL 源码快照。
- `external/packages/`：三个工艺包中的源码、MuJoCo XML 与运行必需资产。
- `experiments/`：当前实验实现。
- `docs/`：架构、实验、交付、变更记录及历史状态文档。
- `deliverables/`：GPU 训练交接说明和验证入口。
- `SERL_PAPER_*`、`HIL_SERL_*`：论文一致性与专家干预实验的轻量源码和报告。

## 实验结果与桌面材料归档

WSL 工程原路径下的 `results/` 已按一级目录制作独立归档，解压后仍是原来的 `results/...` 路径。归档说明、分卷索引和恢复命令见 [`archives/wsl/results/2026-12-27/README.md`](archives/wsl/results/2026-12-27/README.md)。桌面“小挑”中尚未被仓库或 WSL 精确覆盖的文件另见 [`archives/desktop/xiaotiao/2026-12-27/README.md`](archives/desktop/xiaotiao/2026-12-27/README.md)。大型二进制归档存放在 GitHub Release 附件中，避免改动现有源码目录结构。

## 未纳入 Git 的资产

Checkpoint、Demo、Replay Buffer、训练数据集、W&B 运行目录、视频、压缩归档和大型临时复现目录没有作为普通 Git 文件提交。原因包括 GitHub 单文件大小限制和仓库可维护性。归档的范围和恢复方式见上方归档说明。

未纳入普通 Git 的资产及恢复原则见 [`docs/storage/EXCLUDED_ASSETS.md`](docs/storage/EXCLUDED_ASSETS.md)。原工程路径为：

```text
/home/makoto/flexible_line_project
```

## 当前状态

请先阅读：

1. `AGENTS.md`
2. `PROJECT_STATUS.md`
3. `TASKS.md`
4. `docs/change_log.md`

仓库中的训练完成状态不等价于模型通过独立评测。任何 Success Rate、Checkpoint 或 Demo 结论都应以相应报告和原始资产为准。

## 安全说明

- 不要将密钥、令牌、`.env` 或本机绝对路径提交到仓库。
- 不要覆盖唯一可运行的 Checkpoint、Demo 或 MuJoCo 资产。
- 大型资产按归档说明从 Release 附件恢复，并在使用前校验 SHA-256。


