# WSL `results/` 快照（2026-12-27）

来源：`/home/makoto/flexible_line_project/results/`。目录按第一级分类打包为 GitHub Release 附件 `results_<分类>.tar.gz`。每个 tar 内保留 `results/<分类>/...` 原路径、时间戳、权限和符号链接。超过单附件上限的压缩包按顺序拆为 `.part-000` 等分卷。

Release：[results-archive-2026-12-27](https://github.com/makototachibana719-ship-it/flexible-line-project-dg-202607/releases/tag/results-archive-2026-12-27)

## 清单

- `RESULTS_SHA256SUMS.txt`：源文件逐项 SHA-256，路径相对于工程根目录。
- `RESULTS_SYMLINKS.txt`：符号链接及目标。
- `ARCHIVE_SHA256SUMS.txt`：所有归档附件和清单文件的 SHA-256。

| 分类包 | 压缩字节 | 文件数 | SHA-256 |
|---|---:|---:|---|
| `results_ablation.tar.gz` | 703,193,056 | 813 | `c967ca48ab9ca78b531190fdc521d504eee9862ccc4eec0e327dbc4117cee992` |
| `results_cable_demo.tar.gz` | 466,786,699 | 10 | `c79da6364da3aea24c26e7e693ebf3edd66b39f5718b2d087359a9b0db891baa` |
| `results_checkpoints.tar.gz` | 295,327,944 | 50 | `fd4fc7ca318747af39d27a3b507e2d8f1f99cacd0a70cb4ba3fb58b93e314c7a` |
| `results_closure.tar.gz` | 87,090,775 | 147 | `92f1d280effbd588d7857a84e81cf7ae186265e3371351c920803c90f9f1854e` |
| `results_coordination.tar.gz` | 1,754 | 3 | `0e10ea825b159fb6f37e83198d3a2a393cd933403a755dce646710204d4e13c0` |
| `results_datasets.tar.gz` | 48,596,268 | 45 | `0d9d3f72a3c4ff362f1c29432e928f289f63bc9243cd39e6fa9a9bdfbd9f75ba` |
| `results_demos.tar.gz` | 87,246,844 | 45 | `60e6fe6eaa0e9cba494e4408392a4884775992ca2e2a4657afd55d3e056624c6` |
| `results_diagnostics.tar.gz` | 367,041,116 | 3,269 | `c8f092b55ff7906616367bd1a602b9c80600803374fd11883937521a35de5fcb` |
| `results_evaluation.tar.gz` | 5,303 | 4 | `2379ec87e04eeaf9132da0ec1e8fa567589dba3fff251cfa1ab2e4ab8fc23f22` |
| `results_final_packages.tar.gz` | 569,968,774 | 1,451 | `dc8bf3ec7013be35011fe445cbe7d656f5c6f043c2a86288c7745e2b79871d2c` |
| `results_formal.tar.gz` | 77,661,267 | 35 | `0b6ec179cb80102f3345c03fea7152b312ce613549e2557fcee5accd79cf8b59` |
| `results_formal_candidate.tar.gz` | 616 | 2 | `7335aae5f62b7f893507d90638ce9cf85123d1fb474b22764b4b48a7609c7429` |
| `results_independent_retraining.tar.gz` | 170,661,742 | 120 | `80828dbb36b2eb5f8dd68a52c7f29d30490d5afe3faa61a8d25e1b5d7d45f4d3` |
| `results_logs.tar.gz` | 2,002,214 | 223 | `d9d132438f058fc3b8d62606cc63a12c845a2f7265d49ead766150fed168bb6e` |
| `results_object_m1d_b.tar.gz` | 3,993 | 5 | `db674c631170704edc880d837b5f352d10db26092a0908f863cfb7e8b337a85b` |
| `results_object_m1d_b2.tar.gz` | 1,590 | 3 | `f1a22bc3c8fc4b841d0eaec21582037db94d5d702d45f57b83b953095b00f486` |
| `results_object_m1d_b3.tar.gz` | 3,948 | 6 | `d9c0b7b320e00714c31f76628077022bb30a26d40f600659aac4899471695a1c` |
| `results_object_m1d_b4.tar.gz` | 4,947 | 8 | `52571d540eff6e4a3b20e09b6466310f1a152c3065c78faccffb5d4cb2e98955` |
| `results_preflight.tar.gz` | 894,029 | 84 | `41085817ed8ae202533357d0694730cadaf75226d237d069db07271650305e77` |
| `results_release_validation.tar.gz` | 62,807,724 | 587 | `8acd03e82677fb1a9be653d202102c3ee4cd3bde775d6c7ec7b082b7f650545d` |
| `results_reproduction.tar.gz` | 54,944,709 | 57 | `37b474c110f1e75854bc4461b543f0013217361901482ea39f188c301861c504` |
| `results_training.tar.gz` | 1,020,924,340 | 517 | `6c54797a9a18c620e84c5638dc90aaf908207c630d0d943235661f9c2fd2e835` |
| `results_validation.tar.gz` | 103,446,766 | 615 | `141ab4f8a8b957fe7b8304bbfae923caaf5baa5a45d3bdc2f74e51cb82122c4e` |

源文件数：`8,099`；源文件总大小：`9,854,997,036` 字节。归档范围在生成清单时固定；之后新增的实验结果不在此快照内。

## 恢复

下载 Release 的全部附件。其中两个附件为避免 GitHub 上传时的同名处理错误，使用了日期后缀：`results_cable_demo_20261227.tar.gz` 和 `results_diagnostics_20261227.tar.gz`。它们的 SHA-256 与上表及 `ARCHIVE_SHA256SUMS.txt` 中相应原文件名的值完全相同，包内路径也不变。校验前先将下载文件改回原名：

```bash
mv results_cable_demo_20261227.tar.gz results_cable_demo.tar.gz
mv results_diagnostics_20261227.tar.gz results_diagnostics.tar.gz
sha256sum -c ARCHIVE_SHA256SUMS.txt
```

有分卷的分类先按编号拼接，例如：

```bash
cat results_training.tar.gz.part-* > results_training.tar.gz
```

在空的恢复目录解压各 `results_*.tar.gz`，例如：

```bash
mkdir -p /path/to/restore
tar -xzf results_training.tar.gz -C /path/to/restore
```

恢复后在该目录执行 `sha256sum -c RESULTS_SHA256SUMS.txt`。确认所有文件校验通过，再按需要复制到工程路径。请勿直接覆盖已有实验结果；存在 Checkpoint 不代表模型已通过独立评测。

