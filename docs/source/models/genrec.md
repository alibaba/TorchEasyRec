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

| 参数                      | 说明                                                                                                                                                                       |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tokenizer_path`          | 必填，基础 tokenizer JSON 文件的本地路径。使用未扩展 SID token 的词表，并与骨干模型对应                                                                                    |
| `prompt`                  | 必填，输入模板，使用 `{{name}}` 引用特征或槽位；需要的提示文本直接写入模板                                                                                                 |
| `response`                | 必填，监督目标模板，占位符引用 `data_config.label_fields` 或 `feature_configs` 中的 INLINE 特征；预测时也必须保留配置。框架不会自动追加 EOS，静态文本按 tokenizer 原样分词 |
| `slots`                   | 可选，配置模板中槽位的名称、所引用的特征及投影方式                                                                                                                         |
| `slots[].input_type`      | 可选，INLINE 槽位的取值语义，默认 `"SID_CODES"`；设为 `"TOKEN_IDS"` 时序列值直接作为最终 LM token id，不再叠加词表偏移                                                     |
| `slots[].reverse_items`   | 可选，默认 `false`。仅用于输入序列。设为 `true` 时逐样本反转物品顺序，保留物品内的编码和词序                                                                               |
| `sid_space.codebook`      | 必填，每层的码本大小，各项必须为正数；列表长度决定生成 SID 的层数                                                                                                          |
| `sid_space.token_format`  | 可选，SID token 的文本格式，默认 `<\|sid_{i}\|>`，必须包含 `{i}`；`i` 是按层偏移后的编码                                                                                   |
| `sid_space.manifest_path` | 可选，SID 冲突后处理产出的 manifest JSON 文件本地路径，其中的码本大小须与 `sid_space.codebook` 一致                                                                        |
| `response_type`           | 可选，`response` 的语义，默认 `"SID_CODES"`（按层偏移的 SID 编码）；引用 INLINE 特征时自动按 token 序列监督，无需配置，显式设为 `"SID_CODES"` 会报错                       |
| `response_max_length`     | 仅当 `response` 引用 `data_config.label_fields` 且 `response_type` 为 `"TOKEN_IDS"` 时必填且须大于 `0`；引用特征的 response 长度上限由特征和静态文本自动求和               |
| `max_length`              | 可选，配置校验时的总长度上限，默认 `0`。计算范围包含 Prompt 和 response；不用于自动截断输入                                                                                |

`sid_space.codebook` 应与生成样本 SID 时使用的各层码本大小一致；使用冲突后处理结果时，应与工具的 `--codebook` 一致。

#### 模板与槽位

直接引用单个特征时，可在模板中使用其特征名，例如 `{{hist__sid}}`。组合多个特征或配置投影时，在 `slots` 中声明，例如上面的 `{{recent_meta}}`。`slots.name` 须与模板中的占位符一致，声明的槽位必须在模板中使用。

若历史从新到旧排列，可在 `prompt_config` 中添加 `slots { name: "hist__sid" feature_names: "hist__sid" reverse_items: true }`，并在已有的 `history_tags` 槽位中设置 `reverse_items: true`。同一 `sequence_name` 下的槽位须使用相同的设置。其他序列可独立配置，未设置的槽位保持原序。修改后需重新导出线上模型。

#### 特征填充方式

填充方式由特征配置自动确定，无需单独指定：

- **INLINE**：将 SID 或文本分词 ID 直接填入 Prompt。单个 `id_feature`、`tokenize_feature` 省略 `embedding_dim` 时使用此方式，标量透传特征也可使用；不配置 `projection`。
- **PROJECTED**：用于需要 embedding 或数值处理的特征。可通过 `projection.mlp.hidden_units` 配置 MLP；省略 `projection` 时使用默认的线性投影。

本例的 `query` 和 `hist__sid` 使用 INLINE，SID 的 `value_dim: 3` 表示三层编码。`recent_item`、`title_words` 和 `history_count` 使用 PROJECTED；`title_words` 通过 `pooling: "mean"` 聚合多个标题词，`value_dim: 0` 允许词数不同。组合槽位 `recent_meta` 复用 `recent_item` 和 `title_words`，通过 `projection.mlp.hidden_units` 配置投影。

透传特征（省略 `embedding_dim` 的 `id_feature`、`tokenize_feature`）未配置 `default_value` 时保持空默认值：空文本或空列表在 Prompt 中产出 0 个 token，不会注入占位 ID。带 `embedding_dim` 的序列特征仍按原逻辑将空默认值重置为 `"0"`。

`hist__tag` 保留每个历史物品的标签，经 `pooling: "mean"` 聚合后，使用 `history_tags` 槽位逐项投影；SID 与 tag 历史须逐项对应且长度一致。

同一槽位组合多个特征时，成员必须同为标量或同为序列；序列须逐项对应且长度一致。

单个序列 `id_feature` 还可声明 `input_type: "TOKEN_IDS"`，由离线脚本直接喂入预分词好的最终 LM token id。该槽位须为 `FG_NONE` 下的 INLINE 序列，`sequence_length` 大于 `0`、`value_dim` 为 `1`，且不配置 `embedding_dim`、投影、bucketize 或词表；数据列为 `list<int>`，可混合自然语言词表 id 与 SID atom id，流程不会再叠加 `base_vocab_size` 偏移。

`response` 指定监督目标；预测时仅使用 Prompt 中的输入特征。本例中的最近物品及其标题词均来自保留的历史行为。

#### 多目标 SID 训练

同一份 Prompt 对应多个目标物品时，可以在一行样本中保存全部目标 SID，无需复制样本。多目标训练要求 `response` 只包含一个目标 SID 占位符，例如 `response: "{{answer}}"`，占位符前后不要添加其他文字或槽位。

`answer` 按目标依次展平各层编码，长度须为码本层数的整数倍。例如三层 8192 码本下的两个目标：

```text
answer = [1, 8194, 16387, 4, 8197, 16390]
```

每个样本的损失取其各目标损失的平均，不同样本可以包含不同数量的目标。

`answer` 长度不是码本层数整数倍的样本不参与损失计算；若整批没有有效的 SID 目标，则报错。

#### Token 序列监督

`response_type: "TOKEN_IDS"` 将 `response` 声明为变长的 LM token id 序列，可混合自然语言 token、SID token 与静态文本；每个 response token 由它前一个位置的 token 预测，同一 response 内的 token 互相可见。

`response_max_length` 须大于 `0`，超过该值、或出现非法 token id 时报错。每个 token 的损失等权平均。

`response_type: "TOKEN_IDS"` 当前仅支持训练与评估，预测/导出阶段不支持 token 生成。

#### 特征响应与五任务混训

`response` 也可以直接引用 `feature_configs` 中的 INLINE 特征，例如 `response: "{{answer_sid}}{{answer_text}}"`。此时编译器自动推导为自回归 token 序列监督，无需配置 `response_type: "TOKEN_IDS"` 或 `response_max_length`（显式配置 `response_type: "SID_CODES"` 会报错），长度上限由各特征的 `value_dim`、`sequence_length` 与静态文本自动求和。框架不会自动追加 EOS，也不要求在模板中配置 EOS；如业务需要结束符，可在模板中显式写入静态文本，或在构造数据时为非空的 `answer_text` 追加 `<|im_end|>`。

同一个 `response` 中不能混用 `data_config.label_fields` 与 `feature_configs`；响应槽位只能引用 INLINE 特征，不能使用 PROJECTED 特征或 `reverse_items`。SID 槽位（`id_shift > 0`）要求每行长度为 `0` 或码本层数的整数倍；所有 response token 须落在有效内容词表内。

SID 直接使用 `offset_codebook` 编码列表（Parquet 为整型数组，CSV/ODPS 为 `"1,8194,16387"`），无需拼接 `<|sid_...|>` 字符串，也无需预分词或扩展词表；不使用的位置填空字符串或空数组即可产出 0 个 token。以下同一套模板可在一个 batch 内混训五种 CPT 任务：

```protobuf
feature_configs {
    tokenize_feature {
        feature_name: "prefix_text"
        expression: "user:prefix_text"
        tokens_as_sequence: true
        sequence_length: 256
    }
}
feature_configs {
    sequence_feature {
        sequence_name: "hist"
        sequence_length: 100
        sequence_delim: ";"
        features {
            id_feature {
                feature_name: "sid"
                expression: "item:sid_codes"
                separator: ","
                value_dim: 3
                num_buckets: 24576
            }
        }
    }
}
feature_configs {
    tokenize_feature {
        feature_name: "suffix_text"
        expression: "user:suffix_text"
        tokens_as_sequence: true
        sequence_length: 64
    }
}
feature_configs {
    id_feature {
        feature_name: "answer_sid"
        expression: "user:answer_sid"
        separator: ","
        value_dim: 3
        num_buckets: 24576
    }
}
feature_configs {
    tokenize_feature {
        feature_name: "answer_text"
        expression: "user:answer_text"
        tokens_as_sequence: true
        sequence_length: 64
    }
}
prompt_config {
    tokenizer_path: "/models/tokenizer.json"
    prompt: "{{prefix_text}}{{hist__sid}}{{suffix_text}}"
    response: "{{answer_sid}}{{answer_text}}"
    sid_space {
        codebook: 8192
        codebook: 8192
        codebook: 8192
    }
}
```

| 任务       | `prefix_text`                    | `hist__sid` 的 `sid_codes`             | `suffix_text`            | `answer_sid`       | `answer_text` | 监督的 Response 序列 |
| ---------- | -------------------------------- | -------------------------------------- | ------------------------ | ------------------ | ------------- | -------------------- |
| NLP2SID    | `"预测商品SID：华为手机"`        | 空                                     | 空                       | `[1, 8194, 16387]` | 空            | SID(A)               |
| SID2NLP    | `"写出商品标题："`               | `[[1, 8194, 16387]]`                   | 空                       | 空                 | `"华为手机"`  | 分词(`"华为手机"`)   |
| SIDSeq2SID | `"历史购买商品："`               | `[[1, 8194, 16387], [4, 8197, 16390]]` | `"，预测下一商品SID："`  | `[7, 8200, 16393]` | 空            | SID(C)               |
| SIDSeq2NLP | `"历史购买商品："`               | `[[1, 8194, 16387], [4, 8197, 16390]]` | `"，预测下一商品标题："` | 空                 | `"苹果耳机"`  | 分词(`"苹果耳机"`)   |
| NLPSeq2SID | `"历史购买：华为手机、小米电脑"` | 空                                     | `"，预测下一商品SID："`  | `[7, 8200, 16393]` | 空            | SID(C)               |

特征响应当前仅支持训练与评估，预测/导出阶段会直接报错。

#### 预分词输入与多任务混训

`slots[].input_type: "TOKEN_IDS"` 与 `response_type: "TOKEN_IDS"` 可以组合出统一的 `{prompt_ids, answer}` 样本结构，在同一个 batch 中混训多种 CPT / SFT 任务（自然语言到 SID、SID 到自然语言、SID 序列到 SID 等）。例如：

```protobuf
feature_configs {
    sequence_id_feature {
        feature_name: "prompt_ids"
        expression: "user:prompt_ids"
        sequence_length: 1024
    }
}
data_config {
    fg_mode: FG_NONE
    label_fields: "answer"
}
prompt_config {
    tokenizer_path: "data/genrec/backbone/tokenizer.json"
    prompt: "{{prompt_ids}}"
    response: "{{answer}}"
    response_type: "TOKEN_IDS"
    response_max_length: 512
    slots {
        name: "prompt_ids"
        feature_names: "prompt_ids"
        input_type: "TOKEN_IDS"
    }
    sid_space {
        codebook: 8192
        codebook: 8192
        codebook: 8192
    }
}
model_config {
    genrec_causal_lm_model {
        common {
            lm_train_mode: NEW_TOKENS_ONLY
            beam_widths: 10
            beam_widths: 20
            beam_widths: 5
        }
    }
}
```

离线预分词时，SID atom 的起始 id 必须以基础 tokenizer 的 `get_vocab_size(with_added_tokens=True)` 为准（即追加 SID token 之前的大小），不要使用骨干模型的 `config.vocab_size`；Qwen 系列两者可能相差数百，偏移取错会让整段 token 落到错误的词表行。`prompt_ids` 为空的样本没有前驱 token，其 response 无法被监督，会被静默跳过；每条样本至少应包含一个 prompt token（例如 BOS）。

`input_type: "TOKEN_IDS"` 仅在 `FG_NONE` 数据上支持训练与评估；与 `response_type: "TOKEN_IDS"` 一样，预测/导出阶段会直接报错（服务链路不会再次校验预分词的越界 id）。需要在线服务时，请改用常规 FG 特征槽位。

#### 新增词表训练与阶段切换

`common.lm_train_mode` 控制 LM 参数的更新范围：`FULL`（默认）更新全部参数；`NEW_TOKENS_ONLY` 冻结 LM 骨干，并把输入 embedding 与输出 lm_head 的旧词表行 `[0, base_vocab_size)` 拆成独立冻结参数、新 token 行 `[base_vocab_size, target_vocab_size)` 拆成可训练参数。只有新增行产生梯度、进入 DDP 同步、优化器和 EMA 状态；序列化仍按标准 `weight` 键拼接，checkpoint 与 HF 布局一致。投影层与稀疏 embedding 不受影响，仍正常训练。

该模式不保留旧词表的梯度、优化器两份状态和 DDP bucket，因此 Qwen 7B/8B 级别可省下约 10–20GB 显存；代价是词表按行拆成两次查表或两次线性计算，前向多一次拼接。

阶段式训练使用两个独立作业：Stage 1 配置 `lm_train_mode: NEW_TOKENS_ONLY`，让新增 SID token 的嵌入适配目标任务；Stage 2 将配置改为 `lm_train_mode: FULL`，通过 `--fine_tune_checkpoint <Stage 1 的 model_dir> --ignore_restore_optimizer` 从 Stage 1 的 DCP 权重继续全参训练，无需导出或转换权重。同目录 `--continue_train` 续训会恢复优化器、学习率调度与 DenseEMA；该 Stage 2 组合只继承模型权重，优化器、学习率调度与 DenseEMA 均重新初始化。

#### 长度配置

通过 `sequence_length` 设置历史序列长度，SID 特征的 `value_dim` 须与码本层数一致。

`max_length` 在配置校验时计算目标长度：`"SID_CODES"` 下按单个目标 SID 的码本层数计算；`"TOKEN_IDS"` 下按 `response_max_length` 加上 response 模板中的静态 token 数计算；引用 INLINE 特征的 response 按各特征的 `value_dim`/`sequence_length` 与静态 token 数自动求和。它不会在运行时检查或自动截断多目标样本。使用多目标时，需按“Prompt 长度 + 目标数 × 码本层数”预估实际输入长度和显存用量。

### genrec_causal_lm_model

| 参数                               | 说明                                                                                                                                                                                  |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hf_model_name_or_path`            | 可选，预训练骨干模型的 HuggingFace 模型 ID 或本地目录，默认 `Qwen/Qwen2.5-0.5B`                                                                                                       |
| `common.lm_parameter_dtype`        | 可选，LM 参数精度，`FP32`、`BF16` 或 `FP16`，默认 `FP32`；计算的混合精度由 `train_config.mixed_precision` 控制                                                                        |
| `common.attn_kernel`               | 可选，默认 `"sdpa"`；`HUGGING_FACE` 支持 `"sdpa"`、`"flash_attention_2"`；`MEGATRON_CORE` 支持 `"flash_attention_2"`、`"flash_attention_3"`，使用 FA3 时 `attention_dropout` 须为 `0` |
| `common.lm_backend`                | 可选，训练计算后端，默认 `HUGGING_FACE`；设为 `MEGATRON_CORE` 时使用 Megatron Core 进行数据并行训练                                                                                   |
| `common.mcore.apply_rope_fusion`   | 可选，默认 `false`；仅 `MEGATRON_CORE` 生效，开启融合旋转位置编码                                                                                                                     |
| `common.mcore.bias_dropout_fusion` | 可选，默认 `false`；仅 `MEGATRON_CORE` 生效，融合残差连接中的偏置、dropout 和加法                                                                                                     |
| `common.beam_widths`               | 必填，长度等于码本层数，各项至少为 `1`；每层均为全局保留数，末层决定返回的 SID 数量；候选不足时返回现有候选                                                                           |
| `common.generated_sids_key`        | 可选，预测输出列名，默认 `"generated_sids"`                                                                                                                                           |
| `common.lm_train_mode`             | 可选，`FULL`（默认，更新全部 LM 参数）或 `NEW_TOKENS_ONLY`（冻结骨干与原始词表行，仅训练新增 token 行）                                                                               |

`hf_model_name_or_path` 指定模型 ID 时，所需配置和预训练权重会自动下载并缓存。

模型自动计算交叉熵损失 `ce_loss`，并在评估时输出同名指标，无需额外声明 `model_config.losses` 或 `metrics`。召回的 HitRate、Recall 等指标需将预测 SID 映射为物品后，与真实物品另行计算。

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
