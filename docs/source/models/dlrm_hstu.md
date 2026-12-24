# DLRM HSTU

## 简介

HSTU (Hierarchical Sequential Trans-duction Units) 是Meta提出的一种生成式推荐模型, DlrmHSTU是其中的排序部分。该模型直接针对用户原始的超长的曝光/点击/行为序列基于类Transformer的架构进行建模，尝试在推荐场景实现Scaling Law。

![DlrmHSTU](../../images/models/dlrm_hstu.png)

注意：该模型的样本格式与传统推荐模型不同，一个用户一个时间窗内的行为会聚合成单条样本

## 配置说明

以下两个示例均包含 `data_config`、`feature_configs` 和 `model_config`，可任选一组加入训练配置。`cand_seq__action_weight` 是按候选顺序排列的标签序列，`uih_seq__action_weight` 是历史行为特征。

历史行为时间 `action_timestamp` 和候选请求时间 `query_time` 均使用 `id_feature`，省略 `embedding_dim`，以 int64 计算时间差。每个时间戳应与对应的行为或候选按位置对齐。请用整数或整数字符串传入非负 Unix 秒数，避免先转为 float32 而丢失秒级精度。

### MetaGR Style 配置方式

```protobuf
data_config {
    batch_size: 8
    dataset_type: ParquetDataset
    fg_mode: FG_DAG
    label_fields: "cand_seq__action_weight"
}
feature_configs {
    sequence_feature {
        sequence_name: "uih_seq"
        sequence_length: 8000
        sequence_delim: "|"
        features {
            id_feature {
                feature_name: "video_id"
                expression: "item:video_id"
                embedding_name: "video_id_emb"
                embedding_dim: 32
                num_buckets: 10000000
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "action_timestamp"
                expression: "user:action_timestamp"
                sequence_fields: "action_timestamp"
                value_dim: 1
                num_buckets: 9223372036854775807
                default_value: "0"
            }
        }
        features {
            raw_feature {
                feature_name: "action_weight"
                expression: "user:action_weight"
            }
        }
        features {
            raw_feature {
                feature_name: "watch_time"
                expression: "user:watch_time"
            }
        }
    }
}
feature_configs {
    sequence_feature {
        sequence_name: "cand_seq"
        sequence_length: 8000
        sequence_delim: "|"
        features {
            id_feature {
                feature_name: "video_id"
                expression: "item:video_id"
                embedding_name: "video_id_emb"
                embedding_dim: 32
                num_buckets: 10000000
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "query_time"
                expression: "context:query_time"
                sequence_fields: "query_time"
                value_dim: 1
                num_buckets: 9223372036854775807
                default_value: "0"
            }
        }
    }
}
feature_configs {
    id_feature {
        feature_name: "user_id"
        expression: "user:user_id"
        embedding_dim: 32
        num_buckets: 10000000
    }
}
feature_configs {
    id_feature {
        feature_name: "user_active_degree"
        expression: "user:user_active_degree"
        embedding_dim: 32
        num_buckets: 8
    }
}
feature_configs {
    id_feature {
        feature_name: "follow_user_num_range"
        expression: "user:follow_user_num_range"
        embedding_dim: 32
        num_buckets: 9
    }
}
feature_configs {
    id_feature {
        feature_name: "fans_user_num_range"
        expression: "user:fans_user_num_range"
        embedding_dim: 32
        num_buckets: 9
    }
}
feature_configs {
    id_feature {
        feature_name: "friend_user_num_range"
        expression: "user:friend_user_num_range"
        embedding_dim: 32
        num_buckets: 8
    }
}
feature_configs {
    id_feature {
        feature_name: "register_days_range"
        expression: "user:register_days_range"
        embedding_dim: 32
        num_buckets: 8
    }
}
model_config {
    feature_groups {
        group_name: "contextual"
        feature_names: "user_id"
        feature_names: "user_active_degree"
        feature_names: "follow_user_num_range"
        feature_names: "fans_user_num_range"
        feature_names: "friend_user_num_range"
        feature_names: "register_days_range"
        group_type: DEEP
    }
    feature_groups {
        group_name: "uih"
        feature_names: "uih_seq__video_id"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "candidate"
        feature_names: "cand_seq__video_id"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "uih_action"
        feature_names: "uih_seq__action_weight"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "uih_watchtime"
        feature_names: "uih_seq__watch_time"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "uih_timestamp"
        feature_names: "uih_seq__action_timestamp"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "candidate_timestamp"
        feature_names: "cand_seq__query_time"
        group_type: JAGGED_SEQUENCE
    }
    dlrm_hstu {
        hstu {
            stu {
                embedding_dim: 512
                num_heads: 4
                hidden_dim: 128
                attention_dim: 128
                output_dropout_ratio: 0.1
                use_group_norm: true
            }
            input_dropout_ratio: 0.2
            attn_num_layers: 3
            positional_encoder {
                num_position_buckets: 8192
                num_time_buckets: 2048
                use_time_encoding: true
            }
            input_preprocessor {
                contextual_preprocessor {
                    action_encoder {
                        simple_action_encoder {
                            action_embedding_dim: 8
                            action_weights: [1, 2]
                        }
                    }
                    action_mlp {
                        simple_mlp {
                            hidden_dim: 256
                        }
                    }
                    content_encoder {
                        slice_content_encoder {}
                    }
                    content_mlp {
                        simple_mlp {
                            hidden_dim: 256
                        }
                    }
                }
            }
            output_postprocessor {
                timestamp_layernorm_postprocessor {
                    time_duration_period_units: [3600, 86400]
                    time_duration_units_per_period: [24, 7]
                }
            }
        }
        fusion_mtl_tower {
            mlp {
                hidden_units: 512
                activation: "nn.SiLU"
                use_ln: true
            }
            task_configs {
                task_name: "is_click"
                label_name: "cand_seq__action_weight"
                task_bitmask: 1
                losses {
                    binary_cross_entropy {}
                }
                metrics {
                    auc {}
                }
            }
            task_configs {
                task_name: "is_like"
                label_name: "cand_seq__action_weight"
                task_bitmask: 2
                losses {
                    binary_cross_entropy {}
                }
                metrics {
                    auc {}
                }
            }
        }
        max_seq_len: 8000
    }
    kernel: TRITON
}
```

- feature_groups: 特征组

  - 以下特征组名称固定。
    - contextual: 用户侧的ID特征；类型为DEEP
    - uih: 用户历史行为序列，可增加side info；类型为JAGGED_SEQUENCE
    - candidate: 用户当前样本时间窗交互的物品的行为序列，可增加side info；类型为JAGGED_SEQUENCE
    - uih_action: 历史行为按位存储。示例中点击为 1，点赞为 2，同时点击和点赞为 3。类型为 JAGGED_SEQUENCE
    - uih_watchtime: 用户历史交互的行为时长序列；类型为JAGGED_SEQUENCE
    - uih_timestamp: 用户历史交互的行为时间戳序列；类型为JAGGED_SEQUENCE
    - candidate_timestamp: 用户当前样本时间窗交互的物品请求时间序列；类型为JAGGED_SEQUENCE

- dlrm_hstu: dlrm_hstu 模型相关的参数

  - hstu: HSTU模型参数配置
    - stu: STU模块配置
    - input_dropout_ratio: 输入是否使用dropout
    - attn_num_layers: STU层数
    - positional_encoder: 位置时间编码配置
    - input_preprocessor: 输入特征预处理配置，主要用于contextual和action特征处理
    - output_postprocessor: 输出后处理配置，主要用于normalization
  - fusion_mtl_tower: 多目标目标塔配置
    - task_configs:
      - task_name: 任务名
      - label_name: Label序列名(用户当前样本时间窗交互的行为事件序列名)
      - task_bitmask: label位mask，如果是分类目标的话需要设置
      - losses: 损失函数
      - metrics: 任务指标
  - max_seq_len: 最大序列长度

- kernel: 算子实现，可选TRITON/PYTORCH/CUTLASS

  - TRITON: 基于Triton的实现，通常比PYTORCH快2-3x，节省2-3x显存
  - CUTLASS: 基于CUTLASS的CUDA融合算子实现，需安装fbgemm_gpu_hstu包（官方镜像的 `-cu126`/`-cu130` 变体已预装，无需手动安装；其它环境可按[本地安装教程](../quick_start/local_tutorial.md)安装 `tzrec[cu126]` 或 `tzrec[cu130]`），要求`attention_dim`等于`hidden_dim`，支持Ampere/Ada/Hopper GPU
  - PYTORCH: 纯PyTorch实现，兼容性最好

### MTGR Style 配置方式

MTGR 示例需要在历史和候选序列中额外提供两级视频类目 `video_cate1`、`video_cate2`。候选侧用 `combo_feature` 将用户属性与视频类目交叉。`mlp_content_encoder` 将 64 维的历史特征和 96 维的候选特征分别映射到 256 维。

```protobuf
data_config {
    batch_size: 8
    dataset_type: ParquetDataset
    fg_mode: FG_DAG
    label_fields: "cand_seq__action_weight"
}
feature_configs {
    sequence_feature {
        sequence_name: "uih_seq"
        sequence_length: 8000
        sequence_delim: "|"
        features {
            id_feature {
                feature_name: "video_id"
                expression: "item:video_id"
                embedding_name: "video_id_emb"
                embedding_dim: 32
                num_buckets: 10000000
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "video_cate1"
                expression: "item:video_cate1"
                embedding_name: "video_cate1_emb"
                embedding_dim: 16
                num_buckets: 256
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "video_cate2"
                expression: "item:video_cate2"
                embedding_name: "video_cate2_emb"
                embedding_dim: 16
                num_buckets: 4096
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "action_timestamp"
                expression: "user:action_timestamp"
                sequence_fields: "action_timestamp"
                value_dim: 1
                num_buckets: 9223372036854775807
                default_value: "0"
            }
        }
        features {
            raw_feature {
                feature_name: "action_weight"
                expression: "user:action_weight"
            }
        }
        features {
            raw_feature {
                feature_name: "watch_time"
                expression: "user:watch_time"
            }
        }
    }
}
feature_configs {
    sequence_feature {
        sequence_name: "cand_seq"
        sequence_length: 8000
        sequence_delim: "|"
        features {
            id_feature {
                feature_name: "video_id"
                expression: "item:video_id"
                embedding_name: "video_id_emb"
                embedding_dim: 32
                num_buckets: 10000000
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "video_cate1"
                expression: "item:video_cate1"
                embedding_name: "video_cate1_emb"
                embedding_dim: 16
                num_buckets: 256
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "video_cate2"
                expression: "item:video_cate2"
                embedding_name: "video_cate2_emb"
                embedding_dim: 16
                num_buckets: 4096
                default_value: "0"
            }
        }
        features {
            combo_feature {
                feature_name: "user_video_cross1"
                expression: ["user:user_active_degree", "item:video_cate1"]
                sequence_fields: "video_cate1"
                embedding_dim: 16
                hash_bucket_size: 4096
                default_value: "0"
            }
        }
        features {
            combo_feature {
                feature_name: "user_video_cross2"
                expression: ["user:register_days_range", "item:video_cate2"]
                sequence_fields: "video_cate2"
                embedding_dim: 16
                hash_bucket_size: 4096
                default_value: "0"
            }
        }
        features {
            id_feature {
                feature_name: "query_time"
                expression: "context:query_time"
                sequence_fields: "query_time"
                value_dim: 1
                num_buckets: 9223372036854775807
                default_value: "0"
            }
        }
    }
}
feature_configs {
    id_feature {
        feature_name: "user_id"
        expression: "user:user_id"
        embedding_dim: 32
        num_buckets: 10000000
    }
}
feature_configs {
    id_feature {
        feature_name: "user_active_degree"
        expression: "user:user_active_degree"
        embedding_dim: 32
        num_buckets: 8
    }
}
feature_configs {
    id_feature {
        feature_name: "follow_user_num_range"
        expression: "user:follow_user_num_range"
        embedding_dim: 32
        num_buckets: 9
    }
}
feature_configs {
    id_feature {
        feature_name: "fans_user_num_range"
        expression: "user:fans_user_num_range"
        embedding_dim: 32
        num_buckets: 9
    }
}
feature_configs {
    id_feature {
        feature_name: "friend_user_num_range"
        expression: "user:friend_user_num_range"
        embedding_dim: 32
        num_buckets: 8
    }
}
feature_configs {
    id_feature {
        feature_name: "register_days_range"
        expression: "user:register_days_range"
        embedding_dim: 32
        num_buckets: 8
    }
}
model_config {
    feature_groups {
        group_name: "contextual"
        feature_names: "user_id"
        feature_names: "user_active_degree"
        feature_names: "follow_user_num_range"
        feature_names: "fans_user_num_range"
        feature_names: "friend_user_num_range"
        feature_names: "register_days_range"
        group_type: DEEP
    }
    feature_groups {
        group_name: "uih"
        feature_names: "uih_seq__video_id"
        feature_names: "uih_seq__video_cate1"   # 物品属性
        feature_names: "uih_seq__video_cate2"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "candidate"
        feature_names: "cand_seq__video_id"
        feature_names: "cand_seq__video_cate1" # 物品属性
        feature_names: "cand_seq__video_cate2"
        feature_names: "cand_seq__user_video_cross1"  # 交叉特征
        feature_names: "cand_seq__user_video_cross2"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "uih_action"
        feature_names: "uih_seq__action_weight"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "uih_watchtime"
        feature_names: "uih_seq__watch_time"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "uih_timestamp"
        feature_names: "uih_seq__action_timestamp"
        group_type: JAGGED_SEQUENCE
    }
    feature_groups {
        group_name: "candidate_timestamp"
        feature_names: "cand_seq__query_time"
        group_type: JAGGED_SEQUENCE
    }
    dlrm_hstu {
        hstu {
            stu {
                embedding_dim: 512
                num_heads: 4
                hidden_dim: 128
                attention_dim: 128
                output_dropout_ratio: 0.1
                use_group_norm: true
            }
            input_dropout_ratio: 0.2
            attn_num_layers: 3
            positional_encoder {
                num_position_buckets: 8192
                num_time_buckets: 2048
                use_time_encoding: true
            }
            input_preprocessor {
                contextual_preprocessor {
                    action_encoder {
                        simple_action_encoder {
                            action_embedding_dim: 8
                            action_weights: [1, 2]
                        }
                    }
                    action_mlp {
                        simple_mlp {
                            hidden_dim: 256
                        }
                    }
                    content_encoder {
                        mlp_content_encoder {
                            uih_mlp {
                                hidden_units: 256
                            }
                            target_mlp {
                                hidden_units: 256
                            }
                        }
                    }
                    content_mlp {
                        simple_mlp {
                            hidden_dim: 256
                        }
                    }
                }
            }
            output_postprocessor {
                layernorm_postprocessor {}
            }
        }
        fusion_mtl_tower {
            mlp {
                hidden_units: 512
                activation: "nn.SiLU"
                use_ln: true
            }
            task_configs {
                task_name: "is_click"
                label_name: "cand_seq__action_weight"
                task_bitmask: 1
                losses {
                    binary_cross_entropy {}
                }
                metrics {
                    auc {}
                }
            }
        }
        max_seq_len: 8000
    }
    kernel: TRITON
}
```

## 示例

模型的训练和评估方式同[local_tutorial](../quick_start/local_tutorial.md)，以 kuairand-27k 为例的数据和配置如下：

### 数据

[kuairand-27k.tar.gz](https://tzrec.oss-accelerate.aliyuncs.com/data/models/kuairand-27k.tar.gz)

### 配置文件

[dlrm_hstu_kuairand.config](https://tzrec.oss-accelerate.aliyuncs.com/config/models/dlrm_hstu_kuairand.config)
注: 如遇到训练不稳定问题，可优先考虑调整混合精度相关的配置: 去除train_config中的mixed_precision，去除feature_configs中的data_type，设置train_config.cuda_matmul_allow_tf32=true

### 模型导出

在线推理时，在 `context_features["query_time"]` 中按候选顺序为每个候选传入一个整数。使用分布式 embedding 时，请部署支持 ID 透传的 Processor 并重新导出模型。

完整导出 `dlrm_hstu` 和 `ultra_hstu` 时，需要指定候选序列名。建议在 `pipeline.config` 的 `export_config` 中设置 `cand_seq_pk`，其值应与候选序列的 `sequence_feature.sequence_name` 一致。

```protobuf
export_config {
  cand_seq_pk: "cand_seq"
}
```

完整导出会将 `cand_seq_pk` 写入 `model_acc.json` 供 Processor 使用。也可以继续使用原有命令行参数 `--additional_export_config '{"cand_seq_pk": "cand_seq"}'`。两处同时配置时，名称必须一致。

DLRM-HSTU 系列和配置了 `cand_seq_pk` 的自定义模型按请求组织输入，即使开启分布式 embedding 也使用 `INPUT_TILE=0`。仅将序列命名为 `cand_seq` 不会改变自定义模型的输入布局。

```
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=1 --node_rank=0 \
    -m tzrec.export \
    --pipeline_config_path experiments/dlrm_hstu/pipeline.config \
    --export_dir experiments/dlrm_hstu/export
```

## 参考论文

[HSTU](https://arxiv.org/abs/2402.17152)
