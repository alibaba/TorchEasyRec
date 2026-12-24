# 将排序模型的检查点迁移到 DlrmHSTU

新增历史序列和候选序列时，可以复用原排序模型学到的 ID 向量。工具根据两份训练配置构建模型，查找实际的 EmbeddingBagCollection 和 EmbeddingCollection，处理池化方式变化带来的参数改名。同一个源表可以初始化多个目标表。

## 先检查映射

准备生成源检查点时使用的配置、目标配置和已写完的检查点目录。以下命令在单进程中运行，路径应为本地目录或挂载目录。审计和正式转换各自使用一个新目录，均须位于源检查点之外。

```bash
python -m tzrec.tools.checkpoint.dlrm_to_hstu \
  --base-config configs/dlrm.config \
  --hstu-config configs/dlrm_hstu.config \
  --source experiments/base/model.ckpt-1000 \
  --output experiments/hstu_audit --audit
```

审计只写入 `coverage.json`。先检查 `ready`，再确认关键表是否出现在 `tables` 中。部分表可迁移时，`ready` 也可能为真。

| 字段                            | 含义                                                                             |
| ------------------------------- | -------------------------------------------------------------------------------- |
| `matched` / `target_tables`     | 已匹配的目标物理表数和目标物理表总数，含静态表和动态表                           |
| `tables`                        | 各表的源参数名、目标参数名、行数和维度                                           |
| `fresh` / `fresh_dense`         | 使用目标模型初始值的表和其他参数                                                 |
| `blocked`                       | 存在多个可用来源，或特征标识、编码、形状、类型、动态表策略不兼容。正式转换会失败 |
| `unused_source`                 | 未被使用的源表                                                                   |
| `dynamic_rows` / `counter_rows` | 按目标表累计的向量行数和准入计数行数。一张源表拆到两张目标表时会计两次           |

工具优先匹配物理表名，找不到同名表时再按特征名和表达式匹配。需自行确认上游 ID 含义、外部词表内容和哈希规则一致。审计检查元数据和动态表分片大小，不读取静态表的向量值。

## 指定映射

自动匹配满足要求时可以省略 `--mapping`。需要改名、指定来源或跳过表时，创建 JSON 文件，并在审计和转换时传入同一个 `--mapping mapping.json`。映射方向为**目标到源**。

```json
{
  "tables": {
    "uih_seq_video": "video_id_emb",
    "cand_seq_video": "video_id_emb"
  },
  "fresh": ["new_context_emb"],
  "dense": {}
}
```

- `tables` 和 `fresh` 使用报告中的表标识。遇到重名时使用完整参数名。显式映射允许更换特征名和表达式，仍会检查编码、形状、类型和动态表策略。
- `dense` 只迁移显式列出的完整参数名，要求形状和类型一致。请确认输入列顺序和业务含义一致。工具不会重排或扩展 PLE 的输入权重。
- 使用以下命令查看源检查点的 DCP 参数名和形状。原来的 `tzrec.tools.list_distcp_param` 已移至 `tzrec.tools.checkpoint`。

```bash
python -m tzrec.tools.checkpoint.list_distcp_param \
  --checkpoint_path experiments/base/model.ckpt-1000
```

## 转换并启动训练

```bash
python -m tzrec.tools.checkpoint.dlrm_to_hstu \
  --base-config configs/dlrm.config \
  --hstu-config configs/dlrm_hstu.config \
  --source experiments/base/model.ckpt-1000 \
  --output experiments/hstu_seed

torchrun --standalone --nproc_per_node=1 -m tzrec.train_eval \
  --pipeline_config_path configs/dlrm_hstu.config \
  --fine_tune_checkpoint experiments/hstu_seed \
  --model_dir experiments/hstu_train
```

训练使用新的模型目录。转换结果仅用于初始化模型，优化器、训练步数和数据读取进度从头开始。日志中跳过未映射的 HSTU 层是预期行为。

- 静态表和显式指定的稠密参数会载入主机内存。请按匹配的源参数总大小预留内存，并为读写缓冲区留出余量。
- 动态表支持原生 FP32、STEP 格式，保留 ID、向量、分数和频次准入计数。缺失或截断的分片会导致转换失败。一拆多会为每张目标表写入独立副本，请预留磁盘空间。
- 不支持 RocksDB、托管碰撞表（MCH）、静态表与动态表互转或改变向量维度。需要改变 ID 编码时，请将相应目标表加入 `fresh`。
