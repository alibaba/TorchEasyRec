# 加权 GAUC

二分类排序模型可以在模型或多任务的 `task_towers` 中同时配置训练和评测指标：

```protobuf
train_metrics {
    weighted_gauc {
        grouping_key: "user_id"
    }
}
metrics {
    weighted_gauc {
        grouping_key: "user_id"
    }
}
```

先计算每个用户的 AUC，再按该用户的样本数加权：

`weighted_gauc = sum(用户AUC × 用户样本数) / sum(有效用户样本数)`

仅含正样本或仅含负样本的用户不参与分子、分母。预测值相同时按平均秩计算，全部预测值相同的有效用户 AUC 为 0.5。权重使用样本条数，与模型的 `sample_weight` 无关。原有 `grouped_auc` 仍为用户 AUC 的等权平均。

`grouping_key` 必须是已配置的单值稀疏 ID 特征，复用现有 GAUC 的编码后 ID；若 ID 哈希有冲突，对应用户会被合并。需要按真实用户统计时，应使用足够大的、能保留用户区分度的 ID 编码。

## 训练

逐 batch 累计当前 epoch 的预测、标签和用户 ID，在每个 epoch 结束时跨 rank 合并同一用户的全部样本，计算、输出并清空。

结果写入训练日志、模型目录的 `train_epoch_result.jsonl`，以及 TensorBoard 的 `epoch_metric/weighted_gauc`。多任务名称带塔名后缀，例如 `weighted_gauc_click`。额外输出 `_valid_groups` 和 `_valid_samples`，分别表示有效用户数、有效样本数。JSON 中的 `global_epoch` 和 `global_step` 均从 0 开始。

这个指标不使用训练指标的衰减机制，请勿显式设置 `decay_rate` 或 `decay_step`；配置冲突会在指标初始化时报错。普通训练 AUC 的统计方式保持不变。输出不依赖 checkpoint 的保存或评测频率，包括最后一个 epoch。

训练指标使用每个 batch 当时的模型预测，并非最终模型对训练集重新推理的结果。若 `num_steps` 提前结束，最后一次结果仅覆盖实际训练的部分 epoch；中途恢复 checkpoint 后，未持久化的指标样本不会恢复，结果仅覆盖恢复后读取的样本。

## 评测

训练内评测和独立 eval 共用相同实现，在本次评测结束时汇总并清空。输出沿用现有评测日志、评测 JSON 和 TensorBoard 的 `metric/weighted_gauc`。若设置 `eval_config.num_steps`，仅统计实际评测的数据。

没有有效用户时，指标张量为 NaN，JSON 写入 `null`，TensorBoard 跳过该分数；有效用户数和样本数仍输出为 0。

## 资源与分布式

累计样本保存在 CPU 内存中，不保留梯度图。每个样本、每个任务的原始累计数据约占 24 字节，epoch 末排序和跨 rank 汇总还需要额外临时内存。精确 GAUC 的内存用量随本次累计样本数增长，启用前应按单 epoch 数据量和任务数预留内存。

batch 更新阶段没有额外通信，汇总时按用户 ID 分配到 rank 后计算，最后合并加权和与计数。支持 Gloo 和 NCCL；所有 rank 必须按相同顺序进入指标汇总。
