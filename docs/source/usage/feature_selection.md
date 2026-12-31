# 特征选择

变分 dropout 为每个特征学习一个参数 `feature_p`。同一特征的所有维度共用一个门控，丢弃概率为 `sigmoid(feature_p)`。概率越低，模型越倾向于保留该特征。

## 训练

在训练配置的 `model_config` 中加入以下字段。

```protobuf
variational_dropout {
    regularization_lambda: 0.01
    initialization: "zero"
}
```

- `regularization_lambda` 控制保留特征的正则化代价，默认为 0.01。
- `initialization` 是字符串。省略时使用 `"normal"`，从标准正态分布初始化。设为 `"zero"` 时所有参数从 0 开始，初始丢弃概率均为 0.5，训练时仍会随机采样。恢复已有参数时以 checkpoint 为准。

默认输入层为包含多个特征的普通特征组分别创建变分 dropout。组内的序列编码器输出按整体计分，例如 `deep_seq_encoder_0`。独立的 `SEQUENCE` 和 `JAGGED_SEQUENCE` 组不会自动对原始序列字段加门控。

## 查看特征重要性

以 `examples/dbmtl_taobao_seq.config` 为例，先在配置中加入上面的 `variational_dropout` 并完成训练。分析时使用训练目录中自动保存的 `pipeline.config` 和训练时的模型代码。以下命令只生成报告。

```bash
MODEL_DIR=experiments/taobao/dbmtl_seq

torchrun --standalone --nproc-per-node=1 \
    -m tzrec.tools.feature_selection \
    --pipeline_config_path "$MODEL_DIR/pipeline.config" \
    --model_dir "$MODEL_DIR" \
    --output_dir "$MODEL_DIR/importance" \
    --analysis_only
```

请保持每个门控的特征名称和拼接顺序与训练时一致。工具按位置将 `feature_p` 映射到特征名。即使特征数量相同，改变顺序也可能导致报告中的丢弃概率与特征名错位。

`--model_dir` 可指定模型目录或某个 `model.ckpt-<step>`。省略时使用配置中的模型目录。传入目录时自动选取最新 checkpoint。比较多个训练阶段时，请为每次分析指定不同的输出目录。

- `feature_dropout_ratio_<组名>.csv` 保留每组的特征名和丢弃概率。多个模块同名时，文件名改用完整模块路径。
- `feature_importance.csv` 汇总所有模块。每行用 `module_name`、`group_name`、`feature_name` 标识一个门控，记录维度 `feature_dim` 和丢弃概率 `mean_drop_p`。`group_rank` 在模块内排名，`global_rank` 在所有模块中排名。两者均按丢弃概率升序，从 1 开始，相同概率并列。
- `--visualize` 额外生成各组的丢弃概率图，需安装 matplotlib。

跨组排名适合在同一模型、相同正则强度和相同训练条件下筛选候选项。输入尺度、特征相关性以及门控位置都会影响概率。删除特征前，建议在相同验证集上做消融实验。

## 生成裁剪配置

对标准输入组，将上例的 `--analysis_only` 替换为 `--topk 100 --clear_variational_dropout`，即可在输出目录生成同名配置。每组独立选取前 100 项，保留未参与评分的输入组和序列依赖。`--clear_variational_dropout` 会移除新配置中的变分 dropout 设置。存在自定义门控或重复组名时，工具只输出报告，避免误删模型输入。

## 自定义模型

在 `RankModel` 子类中，可为不同位置注册独立的 `VariationalDropout` 实例。工具会按模块类型发现它们。以下示例假设 `history` 是独立序列组，池化只沿时间维聚合，保留每个字段的宽度和顺序。

```python
from tzrec.modules.variational_dropout import VariationalDropout
from tzrec.utils.config_util import config_to_kwargs

# In __init__, after self.init_input()
self.history_dropout = None
if self._base_model_config.HasField("variational_dropout"):
    self.history_dropout = VariationalDropout(
        self.embedding_group.group_feature_dims("history.sequence"),
        "history_pool",
        **config_to_kwargs(self._base_model_config.variational_dropout),
    )

# In predict, after pooling to [batch_size, sum(feature_dims)]
if self.history_dropout is not None:
    pooled, penalty = self.history_dropout(pooled)
    self._loss_collection["history_pool_feature_p_loss"] = penalty
```

后续网络使用门控后的 `pooled`。每个实例的正则项使用独立的 loss 名称。`group_feature_dims("history.query")` 可以获取查询字段的维度。如果编码器已混合不同字段，可传入 `{"history_encoder": output_dim}` 给整个输出打分，此时无法区分编码器内部各字段的贡献。
