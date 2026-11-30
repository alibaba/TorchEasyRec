# GenRec

## 简介

GenRec 是以大语言模型（LLM）为底座的生成式召回模型。它将用户画像、SID、行为历史序列和文本等特征按 Prompt 模板组合，使用自回归模型直接生成下一个物品的语义 ID（Semantic ID，简称 SID），再通过 SID 到物品的映射表得到召回结果。

![GenRec 模型结构](../../images/models/genrec.png)

当前模型配置为 `genrec_causal_lm_model`，骨干模型使用 `hf_model_name_or_path` 指定，支持 Qwen2.5/3 等 Decoder-Only 模型。 物品 SID 可以由 [SID RQVAE](sid_rqvae.md) 或 [SID RQKMeans](sid_rqkmeans.md) 生成。

GenRec 将 `prompt_config` 用于模板、槽位和 SID 空间配置，`model_config` 用于 LM 参数和解码参数。

## 配置说明

下面展示文本、单值及多值稀疏、数值、历史 SID 与标签序列、多特征组合的关键配置，字段与样本说明见<a href="#genrec-sample-data">数据说明</a>。

```
feature_configs {
    tokenize_feature {
        feature_name: "query"
        expression: "user:query"
        tokens_as_sequence: true
        sequence_length: 32
    }
}
feature_configs {
    id_feature {
        feature_name: "recent_item"
        expression: "user:recent_item_id"
        hash_bucket_size: 16384
        embedding_dim: 16
    }
}
feature_configs {
    id_feature {
        feature_name: "title_words"
        expression: "user:recent_title_words"
        hash_bucket_size: 8192
        embedding_dim: 16
        value_dim: 0
        pooling: "mean"
    }
}
feature_configs {
    raw_feature {
        feature_name: "history_count"
        expression: "user:history_count"
        value_dim: 1
    }
}
feature_configs {
    sequence_feature {
        sequence_name: "hist"
        sequence_length: 50
        sequence_delim: ";"
        features {
            id_feature {
                feature_name: "sid"
                expression: "item:sid_codes"
                value_dim: 3
                num_buckets: 24576
            }
        }
        features {
            id_feature {
                feature_name: "tag"
                expression: "item:tag_ids"
                embedding_dim: 32
                hash_bucket_size: 10000
                value_dim: 0
                pooling: "mean"
                default_value: "__missing_tag__"
            }
        }
    }
}
prompt_config {
    tokenizer_path: "data/genrec/backbone/tokenizer.json"
    prompt: "根据搜索词和历史行为预测下一个物品。\n搜索词：{{query}}；最近物品：{{recent_item}}；标题词：{{title_words}}；历史条数：{{history_count}}；\n物品组合：{{recent_meta}}；历史 SID：{{hist__sid}}；对应的历史物品标签：{{history_tags}}。请生成三个语义编码。"
    response: "{{answer}}"
    slots {
        name: "recent_meta"
        feature_names: "recent_item"
        feature_names: "title_words"
        projection {
            mlp { hidden_units: 64 }
        }
    }
    slots {
        name: "history_tags"
        feature_names: "hist__tag"
        projection {
            mlp { hidden_units: 128 }
            bias: true
        }
    }
    sid_space {
        codebook: 8192
        codebook: 8192
        codebook: 8192
    }
    max_length: 512
}
model_config {
    genrec_causal_lm_model {
        hf_model_name_or_path: "Qwen/Qwen2.5-0.5B"
        common {
            lm_parameter_dtype: FP32
            attn_kernel: "sdpa"
            beam_widths: 10
            beam_widths: 20
            beam_widths: 5
        }
    }
}
```

### prompt_config

| 参数                      | 说明                                                                                                       |
| ------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `tokenizer_path`          | 必填，基础 tokenizer JSON 文件的本地路径。使用未扩展 SID token 的词表，并与骨干模型对应                    |
| `prompt`                  | 必填，输入模板，使用 `{{name}}` 引用特征或槽位；需要的提示文本直接写入模板                                 |
| `response`                | 必填，监督目标模板，示例为 `{{answer}}`，其中的占位符引用 `data_config.label_fields`；预测时也必须保留配置 |
| `slots`                   | 可选，配置模板中槽位的名称、所引用的特征及投影方式                                                         |
| `sid_space.codebook`      | 必填，每层的码本大小，各项必须为正数；列表长度决定生成 SID 的层数                                          |
| `sid_space.token_format`  | 可选，SID token 的文本格式，默认 `<\|sid_{i}\|>`，必须包含 `{i}`；`i` 是按层偏移后的编码                   |
| `sid_space.manifest_path` | 可选，SID 冲突后处理产出的 manifest JSON 文件本地路径，其中的码本大小须与 `sid_space.codebook` 一致        |
| `max_length`              | 可选，配置校验时的总长度上限，默认 `0`。计算范围包含 Prompt 和 response；不用于自动截断输入                |

`sid_space.codebook` 应与生成样本 SID 时使用的各层码本大小一致；使用冲突后处理结果时，应与工具的 `--codebook` 一致。

#### 模板与槽位

直接引用单个特征时，可在模板中使用其特征名，例如 `{{hist__sid}}`。组合多个特征或配置投影时，在 `slots` 中声明，例如上面的 `{{recent_meta}}`。`slots.name` 须与模板中的占位符一致，声明的槽位必须在模板中使用。

#### 特征填充方式

填充方式由特征配置自动确定，无需单独指定：

- **INLINE**：将 SID 或文本分词 ID 直接填入 Prompt。单个序列特征的 `id_feature`、`tokenize_feature` 省略 `embedding_dim` 时使用此方式，不配置 `projection`。
- **PROJECTED**：用于需要 embedding 或数值处理的特征。可通过 `projection.mlp.hidden_units` 配置 MLP；省略 `projection` 时使用默认的线性投影。

本例的 `query` 和 `hist__sid` 使用 INLINE，SID 的 `value_dim: 3` 表示三层编码。`recent_item`、`title_words` 和 `history_count` 使用 PROJECTED；`title_words` 通过 `pooling: "mean"` 聚合多个标题词，`value_dim: 0` 允许词数不同。组合槽位 `recent_meta` 复用 `recent_item` 和 `title_words`，通过 `projection.mlp.hidden_units` 配置投影。

`hist__tag` 保留每个历史物品的标签，经 `pooling: "mean"` 聚合后，使用 `history_tags` 槽位逐项投影；SID 与 tag 历史须逐项对应且长度一致。

同一槽位组合多个特征时，成员必须同为标量或同为序列；序列须逐项对应且长度一致。

`response` 指定监督目标；预测时仅使用 Prompt 中的输入特征。本例中的最近物品及其标题词均来自保留的历史行为。

#### 多目标 SID 训练

同一份 Prompt 对应多个目标物品时，可以在一行样本中保存全部目标 SID，无需复制样本。多目标训练要求 `response` 只包含一个目标 SID 占位符，例如 `response: "{{answer}}"`，占位符前后不要添加其他文字或槽位。

`answer` 按目标依次展平各层编码，长度须为码本层数的整数倍。例如三层 8192 码本下的两个目标：

```text
answer = [1, 8194, 16387, 4, 8197, 16390]
```

每个样本的损失取其各目标损失的平均，不同样本可以包含不同数量的目标。

`answer` 长度不是码本层数整数倍的样本不参与损失计算；若整批没有有效的 SID 目标，则报错。

#### 长度配置

通过 `sequence_length` 设置历史序列长度，SID 特征的 `value_dim` 须与码本层数一致。

`max_length` 在配置校验时按单个目标 SID 计算目标长度，不会在运行时检查或自动截断多目标样本。使用多目标时，需按“Prompt 长度 + 目标数 × 码本层数”预估实际输入长度和显存用量。

### genrec_causal_lm_model

| 参数                        | 说明                                                                                                                  |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `hf_model_name_or_path`     | 可选，预训练骨干模型的 HuggingFace 模型 ID 或本地目录，默认 `Qwen/Qwen2.5-0.5B`                                       |
| `lm_backend`                | 可选，默认 `HUGGING_FACE`；`MEGATRON_CORE` 使用 MCore 执行稠密 Qwen2.5/3 训练，稀疏特征及优化器仍由 TorchEasyRec 管理 |
| `mcore_fused_rope`          | 可选，默认 `false`；在 MCore 后端中使用 FA2 的融合旋转位置编码，保留多目标共享前缀的位置语义                          |
| `common.lm_parameter_dtype` | 可选，LM 参数精度，`FP32`、`BF16` 或 `FP16`，默认 `FP32`；计算的混合精度由 `train_config.mixed_precision` 控制        |
| `common.attn_kernel`        | 可选，注意力计算方式，默认 `"sdpa"`；MCore 支持 `"flash_attention_2"` 和 `"flash_attention_3"`                        |
| `common.beam_widths`        | 必填，长度等于码本层数，各项至少为 `1`；每层均为全局保留数，末层决定返回的 SID 数量；候选不足时返回现有候选           |
| `common.generated_sids_key` | 可选，预测输出列名，默认 `"generated_sids"`                                                                           |

`hf_model_name_or_path` 指定模型 ID 时，所需配置和预训练权重会自动下载并缓存。

示例使用 FP32 参数，并通过 `train_config.mixed_precision: "BF16"` 开启混合精度计算。使用 `flash_attention_2` 时，需要 NVIDIA GPU、与项目环境匹配的 FlashAttention 依赖，并将混合精度设置为 BF16 或 FP16。

使用 `MEGATRON_CORE` 时，还需在项目环境中提供匹配的 Megatron Core 和 Transformer Engine，并选择 FA2 或 FA3。FA3 还需提供与当前 Torch/CUDA 匹配的 `flash_attn_3`，模型的 `attention_dropout` 必须为 0；实际支持的 GPU 和 head dimension 由该扩展的构建决定。缺少扩展时会报错，不会自动回退到 FA2。

在 `genrec_causal_lm_model` 中设置 `mcore_fused_rope: true` 可启用 FA2 提供的融合 RoPE，与 FA2/FA3 attention 均可组合；它保持模型参数和 checkpoint 权重布局不变。MCore 用于联合训练与损失评估，生成 SID 前需将权重导出为 Hugging Face 格式。`train_config.dense_optimizer` 继续控制稠密优化器，切换 attention 或融合 RoPE 不会切换优化器。

MCore 接入复用 TorchRec 的稀疏参数管理和训练流水线，稀疏嵌入、投影及稠密骨干在同一计算图中联合更新。当前接入固定 TP/PP/CP 为 1，支持 dense Qwen2/2.5/3，不支持 sliding-window attention；更大模型的分片和流水线并行留待后续评估。Megatron Core、Transformer Engine 及 FlashAttention 均为外部依赖，本仓库不包含 Megatron-LM 或 opt 源码。

在现有配置中修改以下字段即可启用 MCore；保留原有 prompt、特征和优化器配置：

```protobuf
genrec_causal_lm_model {
  lm_backend: MEGATRON_CORE
  mcore_fused_rope: true
  common {
    lm_parameter_dtype: FP32
    attn_kernel: "flash_attention_2"
  }
}
```

上述为字段片段，合入原有 `model_config`，并设置 `train_config.mixed_precision: "BF16"`。验证 FA3 依赖可用后，可将 `attn_kernel` 改为 `"flash_attention_3"`。融合 RoPE 仍依赖 FA2 的 rotary 扩展，即使 attention 选择 FA3 也需保留该依赖。HF 和 MCore 均可通过现有 dense optimizer 的 Adam 配置启用 `fused`，无需使用 Megatron 优化器。训练 checkpoint 的骨干参数布局随后端变化，切换后端时应通过现有 `dcp_to_hf` 导出再加载；不应直接将另一后端的 optimizer 状态当作续训状态。

### MCore 紧凑计算与长度均衡

在已有 MCore 配置上可按需开启以下选项，默认均为 `false`：

| 参数                       | 作用                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| `mcore_share_batch_prefix` | 在当前 batch 内复用 prompt 的静态前缀，重复 K/V 的梯度使用 FP32 累加；不跨参数更新缓存           |
| `mcore_prune_final_layer`  | 末层仅计算监督位置的 attention 输出及 MLP，保留必要 K/V、全部 SID 标签及多目标权重               |
| `mcore_fused_norm`         | 保留 Transformer Engine 的 RMSNorm 前向与统计量，直接输出计算 dtype，并调用 FA2 反向算子减少转换 |
| `mcore_fused_residual`     | 启用 MCore 自带的 bias/dropout/residual 融合                                                     |

前两项要求 `lm_backend: MEGATRON_CORE` 和 `common.attn_kernel: "flash_attention_3"`，作用于纯 SID response 的单目标和多目标 packed 路径；普通文本 response 沿用完整计算。Norm 融合使用外部库的内部接口，已验证 MCore 0.21、Transformer Engine 2.21、FA2 2.8.3；更新依赖后应重新运行数值回归。以上选项保持参数名称、形状及 HF 导出映射，稀疏参数和 dense optimizer 仍由框架管理。建议保持 FP32 参数和 BF16 混合精度，先验证业务效果再用于长期训练。

对于长度差异较大的 Parquet 训练数据，可预生成固定样本数的跨 rank 均衡计划。准备一个 NPY 数组，每个值为对应父样本的估计计算成本（例如 prompt、历史及标签的逻辑 token 数）。数组顺序必须与 `list_input_files` 返回的文件顺序及文件内部行顺序一致。然后在项目 Docker 环境中运行：

```bash
python -m tzrec.tools.create_parquet_row_plan \
  --input_path 'data/train/*.parquet' \
  --cost_file data/train_costs.npy \
  --batch_size 80 --world_size 16 --num_workers 8 \
  --output_path data/train_row_plan.npz
```

在原 `data_config` 中设置 `parquet_row_plan_path: "data/train_row_plan.npz"`，保持 `shuffle: false`、`shuffle_mode: "BATCH"`、`in_order: true`，保持 `min_batch_size: 0`、`drop_remainder: false`，不启用 `batch_cost_size`。该计划只用于训练；评估保持原 reader。原 Parquet 文件不重写，读取仍在训练过程中执行。计划生成时间属于独立准备成本。

计划在每个原始全局微步内均衡成本，保持该步的父样本集合和每 rank 样本数，尾批沿用原分配。断点恢复要求源数据、计划、batch、卡数和 worker 数保持不变；不要覆盖源文件。改变这些条件需生成新计划并开始新的数据遍历，不支持按旧数据位置弹性恢复。计划生成器采用内存中的逐行索引，适合能容纳该索引的数据规模；ODPS 直读尚未接入。

模型自动计算交叉熵损失 `ce_loss`，并在评估时输出同名指标，无需额外声明 `model_config.losses` 或 `metrics`。召回的 HitRate、Recall 等指标需将预测 SID 映射为物品后，与真实物品另行计算。

### 实验性 MLP FP8

在 `genrec_causal_lm_model` 中设置 `mcore_mlp_fp8: true`，可仅对 MCore MLP 的两个线性层使用 Transformer Engine 的 E4M3 current scaling FP8。默认关闭；使用时保持 `train_config.mixed_precision: "BF16"`。注意力、Norm、参数 dtype、稀疏参数和框架优化器仍沿用原配置，支持与上述紧凑计算选项组合。该选项使用 Transformer Engine 2.21 的接口，要求设备支持 FP8。

FP8 会引入量化偏差，并非无损加速。量化缩放依赖当前线性层输入，batch 组成可能影响数值；多目标 attention 的边界和标签不变。开启前需单独验证 loss、梯度和业务指标，短期吞吐提升不能证明训练效果一致。checkpoint 参数名称、形状以及 HF 权重导出映射不变；关闭此选项可恢复原有 BF16 计算路径。

## 模型输出

默认输出列 `generated_sids` 的每行形状为 `(实际返回数量, 码本层数)`，实际返回数量不超过末层配置宽度和候选池容量，各 SID 按预测得分从高到低排列。例如 `[[3, 5, 7], [8, 4, 12], ...]`。**输出是每层从 0 开始的编码**，应与最终 SID 映射表的 `codebook` 列对齐；若使用 `offset_codebook` 做关联，需先加回层偏移。

生成 SID 的层数与码本层数一致。召回时需查询 SID 到物品的映射表，过滤没有对应物品的 SID，并展开同一 SID 对应的物品列表。

## 运行示例

环境准备与启动方式请参考 [Local Tutorial](../quick_start/local_tutorial.md) 和 [DLC Tutorial](../quick_start/dlc_tutorial.md)；训练、评估、离线预测和模型导出流程分别参见 [训练](../usage/train.md)、[评估](../usage/eval.md)、[Checkpoint 预测](../usage/predict.md) 和 [导出](../usage/export.md)。

完整示例配置：[genrec.config](https://tzrec.oss-cn-beijing.aliyuncs.com/config/models/genrec.config)。

<a id="genrec-sample-data"></a>

### 数据说明

#### SID 编码

使用 [SID 冲突后处理工具](../usage/sid_collision.md) 生成物品 SID 后，按 `item_id` 关联同一代结果中的 `item_to_sid` 产物，直接使用 **`offset_codebook` 列**构建 GenRec 样本：

- 历史物品：按行为序列的顺序组合各物品的 `offset_codebook`，作为历史 SID 序列输入。
- 目标物品：使用目标物品的 `offset_codebook` 作为标签。

样本直接使用 `offset_codebook`，**无需再次添加层偏移或 LM 词表偏移**。

物品映射、历史、标签和可选的 SID manifest 应来自同一代后处理结果。

#### 示例数据

示例数据来自 [FORGE](https://github.com/selous123/al_sid) 开源数据集，抽样并整理为 Parquet 格式：

- 训练数据：[genrec_train.parquet](https://tzrec.oss-cn-beijing.aliyuncs.com/data/models/genrec_train.parquet)（1800 行）。
- 评估数据：[genrec_eval.parquet](https://tzrec.oss-cn-beijing.aliyuncs.com/data/models/genrec_eval.parquet)（200 行）。

训练和评估文件的字段如下：

| 列名                 | 类型                   | 说明                                      |
| -------------------- | ---------------------- | ----------------------------------------- |
| `sample_id`          | string                 | 样本标识，不作为模型输入                  |
| `query`              | string                 | 搜索词                                    |
| `recent_item_id`     | string                 | 最近一条保留历史行为的物品 ID             |
| `recent_title_words` | array\<string>         | 最近保留物品的标题词列表                  |
| `history_count`      | int64                  | 过滤和截断之前的原始历史行为条数          |
| `hist__sid_codes`    | array\<array\<int64>>  | 历史物品的 `offset_codebook` 序列         |
| `hist__tag_ids`      | array\<array\<string>> | 与 SID 历史逐项对应的物品脱敏 tag ID 列表 |
| `answer`             | array\<int64>          | 目标物品的 `offset_codebook`              |

示例使用三层码本 `[8192, 8192, 8192]`，保留有 SID 映射的最近最多 50 条历史行为，并同步保留对应的 tag。`history_count` 记录原始历史长度，可能大于保留的历史条数。组合槽位 `recent_meta` 由特征配置生成，无需在数据中增加同名列。

训练和评估样本分别抽取自 FORGE 的公开搜索行为训练集和测试集，用于演示配置和运行流程。

常见问题请参见 [FAQ](../faq.md)。
