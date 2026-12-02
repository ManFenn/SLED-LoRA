# [AAAI 2027] SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models

[English](README.md) | 简体中文 | [论文 PDF](assets/SLED-LoRA-arXiv-Preprint.pdf)

SLED-LoRA 面向无任务元数据的持续适配，从冻结的骨干模型特征中发现和路由 LoRA 专家，不依赖任务或类别 ID，也无需训练路由器。

![SLED-LoRA 方法总览：BTD-WR 数据流、冻结特征提取、R-MED 专家发现、LoRA 训练与单专家推理](assets/sled-lora-overview.png)

**我们的 PPT 也开源啦！** [SLED-LoRA 框架图 / SLED-LoRA Framework（可编辑 PPTX）](assets/SLED-LoRA%E6%A1%86%E6%9E%B6%E5%9B%BE-SLED-LoRA-Framework.pptx)

这张是我们的漫画风大图，纯手绘，没怎么用AI。喜欢的话欢迎 follow 我们的模板，直接拿去复用或者改造都行。用上了的话，球球 citation 一下我们的文章！

顺便说一句，SLED-LoRA 是聚类-based，[超参](https://github.com/ManFenn/SLED-LoRA/blob/main/configs/sled_lora/qwen3_4b.yaml)比较敏感。想要什么分数，自己调哈。

R-MED 复用已有的合适专家，在未覆盖样本提供足够证据时新增专家，并让相邻专家共同学习难以归属的边界样本。推理时每个样本只使用一个适配器。

## 安装

使用 Python 3.10 或更新版本。默认的 Qwen3-4B 实验需要支持 BF16 的 CUDA GPU，以及兼容的 PyTorch 版本。在仓库根目录运行：

```bash
python -m pip install -e '.[data,model]'
```

如果只构建数据流，安装 `.[data]` 即可，不需要 GPU。

## 快速开始

### 1. 构建数据流

```bash
btd-rw --config configs/stream/b3t2.yaml --output runs/b3t2
```

BTD-WR 生成器汇集 MMLU-Pro 和 CMMLU 的可用数据，再按类别分层，重新划分成 **80% 训练、10% 验证、10% 测试**。默认 B3T2 数据流含 19 类、19 个阶段。数据流种子同时控制样本划分和流顺序，与训练种子独立。

### 2. 训练并测试 SLED-LoRA

```bash
sled-extract --config configs/sled_lora/qwen3_4b.yaml \
  --stream-root runs/b3t2 --output runs/features --split all

sled-cluster --config configs/sled_lora/qwen3_4b.yaml \
  --stream-root runs/b3t2 --feature-root runs/features --output runs/cluster

sled-train --config configs/sled_lora/qwen3_4b.yaml \
  --assignments runs/cluster/assignments --cluster runs/cluster \
  --stream-root runs/b3t2 --feature-root runs/features --output runs/final_test
```

聚类只使用训练集特征。各阶段训练结束后，`sled-train` 直接用最终路由器和适配器评测**完整测试集**。按样本统计的准确率写入 `runs/final_test/overall_metrics.json`，同时输出分阶段和分类别的指标以及训练摘要。**默认不保存检查点、模型权重或优化器状态。** 该模式中断后不能续跑。

## 配置

| 文件 | 默认设置 |
| --- | --- |
| [`configs/stream/b3t2.yaml`](configs/stream/b3t2.yaml) | B3T2，数据流种子 `0` |
| [`configs/sled_lora/qwen3_4b.yaml`](configs/sled_lora/qwen3_4b.yaml) | Qwen3-4B，旁路第 `29` 个块（从 `0` 编号），训练种子 `0`，学习率 `1e-4`，batch size `8`，梯度累积 `1`，每阶段对各专家训练一轮 |

专家数量由 R-MED 根据数据流决定，**不固定 K**。如果已有本地骨干模型，可将 SLED-LoRA 配置中的 `model` 改为模型目录。

## 讨论

SLED-LoRA 的各项设计并非在所有数据流上都有收益。欢迎在自己的数据流上做减法，比如关闭边界复制、去掉规模感知分配，或用固定半径替代自适应半径，只保留对当前场景有帮助的组件。

## 引用

<!-- 论文公开后补充链接与 BibTeX。 -->

## 许可证

[MIT](LICENSE)
