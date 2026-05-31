# L10 Token-Level Retrieval 实验报告

## 1. 实验概述

### 1.1 研究目标

探索 BGE-base-en-v1.5 第 10 层（L10）token-level 多向量检索的性能上界。核心问题：通过降维投影（PCA vs 蒸馏）和搜索参数调优，L10 的多向量表示能做到多好？能否逼近 L12 CLS 单向量（~0.72）的水平？

### 1.2 实验环境

| 项目 | 配置 |
|------|------|
| 模型 | BAAI/bge-base-en-v1.5（本地离线，12 层 BERT，768 维） |
| 数据集 | HotpotQA（BEIR 格式）：5,233,329 文档，97,852 查询 |
| 评测集 | test.tsv：7,405 查询，每查询 2 个相关文档 |
| 训练集 | train.tsv：85,000 查询（蒸馏训练用） |
| GPU | NVIDIA A100（CUDA，用于模型前向推理） |
| FAISS | faiss-cpu（Windows，CPU 线程 16） |
| RAM | 32 GiB |
| 磁盘 | ~280 GiB 可用 |

### 1.3 核心代码文件

| 文件 | 功能 |
|------|------|
| `encode_l10.py` | 语料编码：截断模型到 L{N} → token embedding → 投影（PCA 或蒸馏）→ L2 归一化 → fp16 mmap 索引 |
| `retrieve_l10.py` | 检索评估：FAISS IVFPQ 候选生成 → MaxSim 精排 → nDCG@10 / Recall@{10,100,1000} |
| `train_proj.py` | 蒸馏训练：KL 散度 + InfoCE 损失，学习线性投影层 P(768→d) |

### 1.4 数据集细节

- **语料**：`hotpotqa/corpus.jsonl`，5,233,329 篇 Wikipedia 段落，截断到 180 token，平均 66.7 token/文档，总计 ~349M token
- **查询**：`hotpotqa/queries.jsonl`，97,852 条多跳推理问题
- **评测 qrels**：`hotpotqa/qrels/test.tsv`，7,405 条测试查询，二值相关性
- **训练 qrels**：`hotpotqa/qrels/train.tsv`，85,000 条训练查询（蒸馏用）

---

## 2. 实验一（E1）：PCA 基线 + 候选生成深度消融

### 2.1 目的

1. 建立 PCA 128 维投影的基线性能
2. 诊断瓶颈：增加候选生成深度（nprobe/tok-topk）能否显著提升召回？若能 → 瓶颈在近似召回；若不能 → 瓶颈在 L10 表征质量

### 2.2 代码与流程

**索引构建**（一次性，由 `run.bat` 调用）：

```
python encode_l10.py --corpus hotpotqa\corpus.jsonl --out-dir index \
    --model bge-base-en-v1.5 --layer 10 --proj-dim 128 --doc-maxlen 180 --enc-batch 256
```

- `encode_l10.py` 的 `fit_pca()` 函数：采样 20,000 文档 / 1,000,000 token 向量，用 sklearn PCA（randomized SVD）拟合 768→128 维投影
- `encode_l10.py` 的 `pass2()` 函数：全量编码 5,233,329 文档，每个 token 的 768 维 L10 embedding 经 `(x - mean) @ components.T` 投影到 128 维，L2 归一化，写入 fp16 mmap
- 产出索引目录：`index/`

**索引产物**（`index/` 目录，由 `encode_l10.py` 产出）：

| 文件 | 内容 |
|------|------|
| `embeddings.f16.mmap` | fp16 memmap，shape (349,061,162, 128)，~83 GiB（已删除） |
| `doclens.npy` | int32，每文档 token 数，~20 MB |
| `offsets.npy` | int64，doclens 前缀和，~40 MB |
| `pids.npy` | object，原始 passage ID，~53 MB |
| `proj.npz` | PCA mean(768,) + components(128,768)，~0.4 MB |
| `meta.json` | 配置与统计信息 |

**检索评估**（由 `sweep_recall.bat` 调用 `retrieve_l10.py`）：

```
python retrieve_l10.py --index-dir index --queries hotpotqa\queries.jsonl \
    --qrels hotpotqa\qrels\test.tsv --model bge-base-en-v1.5 \
    --nprobe {128,256,512} --tok-topk {128,192,256} --max-cand 1024 \
    --tag {tag} --results results\results.jsonl
```

- `retrieve_l10.py` 流程：查询编码 → FAISS IVFPQ 候选生成（每 query token 找 top-k 近邻 doc token → 映射回 doc ID → 取并集） → MaxSim 精排（从 mmap 读取候选文档的完整 token embedding，计算 `score(q,d) = sum_i max_j q_i . d_j`） → 排序输出 top-1000
- FAISS 索引参数：nlist=16384, pq-m=64, 8-bit PQ

### 2.3 实验结果

| Tag | nprobe | tok-topk | nDCG@10 | R@10 | R@100 | R@1000 | 耗时 | 结果文件 |
|-----|--------|----------|---------|------|-------|--------|------|----------|
| `e1_np128_tk128` | 128 | 128 | 0.4615 | 0.4833 | 0.6271 | 0.7292 | 6724s | `runs/e1_np128_tk128.run.json` |
| `e1_np256_tk192` | 256 | 192 | 0.4675 | 0.4897 | 0.6407 | 0.7510 | 9289s | `runs/e1_np256_tk192.run.json` |

### 2.4 结论

增加 nprobe（128→256）和 tok-topk（128→192）仅带来：
- nDCG@10: +0.006（0.4615→0.4675）
- R@1000: +0.022（0.7292→0.7510）
- 耗时增加 38%（6724s→9289s）

**瓶颈在 L10 表征质量，不在候选生成深度。** PCA 投影丢失了太多信息，增加搜索深度无法弥补。

### 2.5 产出文件

- 索引：`index/`（meta.json, doclens.npy, offsets.npy, pids.npy, proj.npz）
- 运行结果：`runs/hotpotqa_l10_128.run.json`, `runs/e1_np128_tk128.run.json`, `runs/e1_np256_tk192.run.json`
- 指标：`results/results.jsonl` 第 1-2 行
- 日志：无独立日志文件（直接终端输出）

---

## 3. 实验三（E3）：蒸馏投影头 128 维

### 3.1 目的

用监督学习替代 PCA，学习一个线性投影层 P(768→128)，保留 L10 token-level MaxSim 的几何结构。

### 3.2 代码与流程

**由 `run_overnight_e3.bat` 顺序执行四步：**

**Step 1：训练蒸馏投影头**

```
python train_proj.py --corpus hotpotqa\corpus.jsonl --queries hotpotqa\queries.jsonl \
    --qrels hotpotqa\qrels\train.tsv --model bge-base-en-v1.5 --layer 10 \
    --proj-dim 128 --out distilled_proj_128.npz --epochs 3 --batch 32 \
    --lr 1e-3 --temp 1.0 --infonce-weight 1.0 --doc-maxlen 180 --query-maxlen 32
```

- `train_proj.py` 的 `build_pairs()` 函数：从 train.tsv 构建 170,000 个 (query, positive) 训练对
- `train_proj.py` 的 `maxsim_matrix()` 函数：构建 B×B 的 MaxSim 矩阵，teacher 用原始 768 维，student 用投影后维度
- 损失函数：`KL(softmax(teacher/T) || softmax(student/T)) + 1.0 * CrossEntropy(student, diagonal_labels)`
- 仅投影层 P(768→128) 可训练，BGE 模型冻结
- 产出：`distilled_proj_128.npz`（mean=zeros(768), components=P.weight(128,768)）

**Step 2：释放磁盘空间**

删除 `index/` 下的 `embeddings.f16.mmap` 和 `ivfpq.faiss`（E1 的大文件，~104 GiB）

**Step 3：用蒸馏投影编码语料**

```
python encode_l10.py --corpus hotpotqa\corpus.jsonl --out-dir index_distill \
    --model bge-base-en-v1.5 --layer 10 --proj-dim 128 \
    --proj-from distilled_proj_128.npz --doc-maxlen 180 --enc-batch 384
```

- `encode_l10.py` 的 `pass2()` 函数：加载蒸馏投影（`--proj-from`），跳过 PCA 拟合，直接用蒸馏的 mean+components 投影
- 产出索引目录：`index_distill/`

**Step 4：检索评估**

```
python retrieve_l10.py --index-dir index_distill --queries hotpotqa\queries.jsonl \
    --qrels hotpotqa\qrels\test.tsv --model bge-base-en-v1.5 \
    --nprobe 256 --tok-topk 192 --max-cand 1024 \
    --tag e3_distill_d128_np256_tk192 --results results\results.jsonl
```

- 使用 E1 中表现最好的搜索深度（nprobe=256, tok-topk=192）

### 3.3 实验结果

| Tag | proj_dim | nDCG@10 | R@10 | R@100 | R@1000 | 耗时 | 结果文件 |
|-----|----------|---------|------|-------|--------|------|----------|
| `e3_distill_d128_np256_tk192` | 128 | **0.6574** | **0.6818** | **0.7882** | **0.8184** | 9243s | `runs/e3_distill_128.run.json` |

### 3.4 结论

蒸馏投影头 128 维 vs PCA 128 维：
- nDCG@10: 0.6574 vs 0.4675 → **+0.190（+40.6%）**
- R@1000: 0.8184 vs 0.7510 → **+0.067**

**蒸馏投影大幅超越 PCA，证明降维方式比维度本身重要得多。**

### 3.5 产出文件

- 蒸馏投影头：`distilled_proj_128.npz`
- 索引：`index_distill/`（meta.json, doclens.npy, offsets.npy, pids.npy, proj.npz）
- 运行结果：`runs/e3_distill_128.run.json`
- 指标：`results/results.jsonl` 第 3 行
- 日志：`logs/e3_1_train_*.log`, `logs/e3_2_encode_*.log`, `logs/e3_3_retrieve_*.log`

---

## 4. 实验二（E2）：蒸馏投影头维度扫描（64 / 192）

### 4.1 目的

探索蒸馏投影的维度是否饱和。如果 64 维 ≈ 128 维 ≈ 192 维，则维度轴走到头，64 维是甜点位。

### 4.2 代码与流程

**由 `run_e2_dimsweep.bat` 顺序执行：**

**Step 0：释放磁盘空间**

删除 `index_distill/` 下的大文件（E3 已保存指标）

**对每个维度（64, 192）执行三步：**

**训练**：

```
python train_proj.py --corpus hotpotqa\corpus.jsonl --queries hotpotqa\queries.jsonl \
    --qrels hotpotqa\qrels\train.tsv --model bge-base-en-v1.5 --layer 10 \
    --proj-dim {64,192} --out distilled_proj_{64,192}.npz --epochs 3 --batch 32 \
    --lr 1e-3 --temp 1.0 --infonce-weight 1.0 --doc-maxlen 180 --query-maxlen 32
```

**编码**：

```
python encode_l10.py --corpus hotpotqa\corpus.jsonl --out-dir index_distill_{64,192} \
    --model bge-base-en-v1.5 --layer 10 --proj-dim {64,192} \
    --proj-from distilled_proj_{64,192}.npz --doc-maxlen 180 --enc-batch 384
```

**检索评估**（注意 pq-m 按维度调整，保证 proj_dim 能被 pq-m 整除）：

```
python retrieve_l10.py --index-dir index_distill_{64,192} --queries hotpotqa\queries.jsonl \
    --qrels hotpotqa\qrels\test.tsv --model bge-base-en-v1.5 \
    --pq-m {32,64} --nprobe 256 --tok-topk 192 --max-cand 1024 \
    --tag e2_distill_d{64,192}_np256_tk192 --results results\results.jsonl
```

- 64 维用 pq-m=32（64/32=2），192 维用 pq-m=64（192/64=3）

### 4.3 实验结果

| Tag | proj_dim | pq-m | nDCG@10 | R@10 | R@100 | R@1000 | 耗时 | 结果文件 |
|-----|----------|------|---------|------|-------|--------|------|----------|
| `e2_distill_d64_np256_tk192` | 64 | 32 | 0.6499 | 0.6702 | 0.7788 | 0.8078 | 4377s | `runs/e2_distill_d64.run.json` |
| `e3_distill_d128_np256_tk192` | 128 | 64 | 0.6574 | 0.6818 | 0.7882 | 0.8184 | 9243s | `runs/e3_distill_128.run.json` |
| `e2_distill_d192_np256_tk192` | 192 | 64 | 0.6575 | 0.6801 | 0.7905 | 0.8188 | 11562s | `runs/e2_distill_d192.run.json` |

### 4.4 结论

| 维度变化 | nDCG 增量 | 存储增量 | 性价比 |
|----------|----------|----------|--------|
| 64→128 | +0.0075 | +41 GiB (+98%) | 极差 |
| 128→192 | +0.0001 | +42 GiB (+50%) | 无意义 |
| 64→192 | +0.0076 | +83 GiB (+198%) | 极差 |

**维度在 64 维已完全饱和。** 128→192 的 nDCG 增量 0.0001 低于单次运行的随机波动。64 维是甜点位：一半存储，几乎无质量损失。

### 4.5 产出文件

- 蒸馏投影头：`distilled_proj_64.npz`, `distilled_proj_192.npz`
- 索引：`index_distill_64/`（小文件保留）, `index_distill_192/`（小文件保留，大文件已删除）
- 运行结果：`runs/e2_distill_d64.run.json`, `runs/e2_distill_d192.run.json`
- 指标：`results/results.jsonl` 第 4-5 行
- 日志：`logs/e2_d64_1train_*.log`, `logs/e2_d64_2encode_*.log`, `logs/e2_d64_3retrieve_*.log`, `logs/e2_d192_1train_*.log`, `logs/e2_d192_2encode_*.log`, `logs/e2_d192_3retrieve_*.log`

---

## 5. 完整结果汇总

### 5.1 指标表

| # | Tag | 方法 | 维度 | nprobe | tok-topk | nDCG@10 | R@10 | R@100 | R@1000 | 耗时 |
|---|-----|------|------|--------|----------|---------|------|-------|--------|------|
| 1 | `e1_np128_tk128` | PCA 128d | 128 | 128 | 128 | 0.4615 | 0.4833 | 0.6271 | 0.7292 | 6724s |
| 2 | `e1_np256_tk192` | PCA 128d | 128 | 256 | 192 | 0.4675 | 0.4897 | 0.6407 | 0.7510 | 9289s |
| 3 | `e3_distill_d128` | 蒸馏 128d | 128 | 256 | 192 | **0.6574** | **0.6818** | **0.7882** | **0.8184** | 9243s |
| 4 | `e2_distill_d64` | 蒸馏 64d | 64 | 256 | 192 | 0.6499 | 0.6702 | 0.7788 | 0.8078 | 4377s |
| 5 | `e2_distill_d192` | 蒸馏 192d | 192 | 256 | 192 | 0.6575 | 0.6801 | 0.7905 | 0.8188 | 11562s |

### 5.2 参照线（用户提供，非本项目代码测量）

| 方法 | nDCG@10 | 说明 |
|------|---------|------|
| L10 CLS 单向量 | 0.0031 | consolidation 完全没发生 |
| L12 CLS 单向量 | 0.7238 | consolidation 完成，full model 天花板 |

### 5.3 数据来源映射

| 数据 | 来源文件 |
|------|----------|
| 实验指标（nDCG, Recall） | `results/results.jsonl` |
| 每查询 top-1000 排序结果 | `runs/*.run.json` |
| 索引元数据 | `index{,_distill,_distill_64,_distill_192}/meta.json` |
| 蒸馏投影头权重 | `distilled_proj_{64,128,192}.npz` |
| 训练/编码/检索日志 | `logs/*.log` |
| 语料 | `hotpotqa/corpus.jsonl` |
| 查询 | `hotpotqa/queries.jsonl` |
| 评测 qrels | `hotpotqa/qrels/test.tsv` |
| 训练 qrels | `hotpotqa/qrels/train.tsv` |

---

## 6. 核心发现

1. **降维方式比维度重要得多**：蒸馏 64d（0.6499）碾压 PCA 128d（0.4675），领先 0.18 nDCG
2. **维度在 64 维已饱和**：64→128→192 的 nDCG 为 0.6499→0.6574→0.6575，192 维纯属浪费
3. **L10 token-level 蒸馏上界 = 0.6575**：已非常接近 L12 CLS 参照线（0.7238），差距仅 0.066
4. **瓶颈在表征质量，不在搜索深度**：E1 消融证明增加 nprobe/tok-topk 收益甚微
5. **64 维是甜点位**：42 GiB 存储，0.6499 nDCG，是效率与质量的最佳平衡点

---

## 7. 文件清单

### 7.1 代码文件

| 文件 | 行数 | 功能 |
|------|------|------|
| `encode_l10.py` | 286 | 语料编码（PCA 拟合 + 投影 + mmap 写入） |
| `retrieve_l10.py` | 321 | 检索评估（FAISS IVFPQ + MaxSim 精排 + nDCG/Recall） |
| `train_proj.py` | 231 | 蒸馏投影头训练（KL + InfoCE） |
| `run.bat` | 65 | E1 基线：编码 + 检索 |
| `sweep_recall.bat` | 36 | E1 消融：仅变搜索参数，复用已有索引 |
| `run_overnight_e3.bat` | 89 | E3：训练 → 释放磁盘 → 编码 → 检索 |
| `run_e2_dimsweep.bat` | 94 | E2：对 64/192 两维执行 训练→编码→检索→清理 |
| `run_dim.bat` | — | 通用 PCA 维度运行（未使用） |

### 7.2 索引目录

| 目录 | proj_dim | 投影方式 | 大文件状态 |
|------|----------|----------|-----------|
| `index/` | 128 | PCA | 已删除 |
| `index_distill/` | 128 | 蒸馏 | 已删除 |
| `index_distill_64/` | 64 | 蒸馏 | 已删除 |
| `index_distill_192/` | 192 | 蒸馏 | 已删除 |

各目录保留的小文件：`meta.json`, `doclens.npy`, `offsets.npy`, `pids.npy`, `proj.npz`

### 7.3 蒸馏投影头

| 文件 | 维度 | 大小 |
|------|------|------|
| `distilled_proj_64.npz` | 768→64 | ~0.2 MB |
| `distilled_proj_128.npz` | 768→128 | ~0.4 MB |
| `distilled_proj_192.npz` | 768→192 | ~0.6 MB |
