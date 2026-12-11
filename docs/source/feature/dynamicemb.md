# Dynamic Embedding

DynamicEmbedding 是特征零Hash冲突Id化的一种方式，它相比设置`hash_bucket_size`的方式能避免hash冲突，相比设置`vocab_dict`和`vocab_list`的方式能更灵活动态地进行id的准入和驱逐。DynamicEmbedding 常用于user id，item id，combo feature等超大id枚举数的特征配置中。DynamicEmbedding 相比 ZCH 能外接PS，支撑十亿百亿甚至更多的Id枚举数，Id准入和淘汰无需攒Batch，可以更加及时。

dynamicemb安装方式:

- 官方镜像：`-cu126` 与 `-cu130` 变体已预装 dynamicemb，无需手动安装。
- pip 安装：按[本地安装教程](../quick_start/local_tutorial.md)安装 `tzrec[cu126]` 或 `tzrec[cu130]`（支持 Python 3.10/3.11/3.12），dynamicemb 已包含在对应 device 的依赖中。

支持配置 DynamicEmbedding 的特征类型为 `id_feature`、`combo_feature`、`lookup_feature`、`match_feature`、`regex_replace_feature`、`custom_feature`、`bool_mask_feature`，其余特征类型（如配置了 `boundaries` 的 `raw_feature`、`expr_feature`、`tokenize_feature`、`combine_feature`）暂不支持。

注：同一个 FeatureGroup 中若存在多个配置了 DynamicEmbedding 的特征，底层 dynamicemb 会自动将这些表融合到同一份存储里（table fusion），共享 cache/admission counter，降低显存占用并减少内存碎片，无需额外配置。

注：配置了 DynamicEmbedding 的模型在非 RTP 导出时会自动启用分布式 embedding 导出模式（`USE_DISTRIBUTED_EMBEDDING=1`；默认使用 `INPUT_TILE=3`，GenRec 模型或无候选非 user 特征的纯 user 塔会使用 `INPUT_TILE=0`），详见[模型导出](../usage/export.md)的环境变量章节。

以id_feature的配置为例，DynamicEmbedding 只需在id_feature新增一个dynamicemb的配置字段

```
feature_configs {
    id_feature {
        feature_name: "cate"
        expression: "item:cate"
        embedding_dim: 32
        dynamicemb {
            max_capacity: 100000
            initializer_args {
                mode: "NORMAL"
                std_dev: 0.05
            }
            score_strategy: "STEP"
            frequency_admission_strategy {
                threshold: 5
            }
        }
    }
}
```

- **max_capacity**: 最大的id数，Id数超过后会根据Id的驱逐策略进行淘汰。每个分片的建表容量会按有效 `bucket_capacity` 向上对齐，因此实际容量可能略高于配置值。

- **cache_load_factor**: （可选）显存规划请求的值预算比例，取值 [0, 1]。不配置时由规划器自动搜索合适的比例；若配置了 `unique_id_factor`，规划器会结合 local batch size 估算工作集。参见[如何从训练数据测量 unique_id_factor](../usage/train.md#pooling-factor)。配置后的语义：

  - `0`：零显存值预算
  - `1`：满显存值预算
  - `(0, 1)` 之间的值：非缓存候选保留请求比例。

- **score_strategy**: Id驱逐策略，默认为 STEP，目前支持 TIMESTAMP | STEP | LFU | NO_EVICTION

  - TIMESTAMP: 每个Id根据最近更新的时间戳，驱逐时间戳最小的Id
  - STEP: 每个Id根据最近更新的迭代步数，驱逐步数最早的Id
  - LFU: 每个Id根据出现的频次，驱逐频次小的Id
  - NO_EVICTION: 不驱逐，表容量到达 `max_capacity` 后不再接收新Id，适合配合 `init_capacity_per_rank` 做可扩容的表

- **bucket_capacity**: （可选）dynamicemb 哈希表 bucket 大小，默认为 128，增大可提升表的装填率但会增加每次查表的探测代价

- **initializer_args**: 参数初始化设置，默认是 UNIFORM

  - mode: 初始化方式，可选 NORMAL | TRUNCATED_NORMAL | UNIFORM | CONSTANT
  - mean: NORMAL | TRUNCATED_NORMAL 初始化方式的均值，默认为 0
  - std_dev: NORMAL | TRUNCATED_NORMAL 初始化方式的标准差，默认为 sqrt(1 / embedding_dim)
  - lower: UNIFORM 初始化方式的均值的下界，默认为 - sqrt(1 / max_capacity)
  - upper: UNIFORM 初始化方式的均值的上界，默认为 sqrt(1 / max_capacity)
  - value: CONSTANT 初始化方式的值，默认为0

- **eval_initializer_args**: （可选）评估时的初始化方式，默认是 CONSTANT，value=0

- **init_capacity_per_rank**: （可选）初始的每个Rank上的id数，默认等于max_capacity。如需显式配置，建议不小于单个Batch在每个Rank上的新增Id数，过小会导致首个Batch部分Id插入失败，其embedding未初始化，训练loss为nan。每个Rank的工作集可以用`tzrec.tools.add_pooling_factor_to_config`测得的`unique_id_factor`乘以 local `batch_size`来估计（见[pooling_factor与unique_id_factor](../usage/train.md#pooling-factor)）

- **admission_strategy**: (可选) 特征准入策略，默认不开启，目前支持 frequency_admission_strategy 和 probabilistic_admission_strategy

  - **frequency_admission_strategy**: 基于频次的特征准入策略，频次统计Counter会额外占用显存
    - threshold: 准入频次
    - initializer_args: （可选）未准入的ID的初始化方式，默认是 CONSTANT，value=0
    - counter_capacity: （可选）频次统计Counter的最大id数，默认与max_capacity相等
    - counter_bucket_capacity: （可选）频次统计Counter的每个bucket的最大id数，默认为1024
  - **probabilistic_admission_strategy**: 基于概率的特征准入策略，未准入的Id每次出现都独立抛一次硬币，平均出现 1/probability 次后准入。相比 frequency_admission_strategy 不需要频次统计Counter，不额外占用显存，也不会写入 checkpoint（保存/加载时的 `Counter table is none` warning 属正常现象）
    - probability: 单次出现的准入概率，取值范围 [0, 1]
    - initializer_args: （可选）未准入的ID的初始化方式，默认是 CONSTANT，value=0

- **init_table**: （可选）初始化表的路径，支持Odps/Parquet/Csv格式，表的第一列为id值，第二列为embedding值。

  - 注意: init_table 参数不能再训练任务中直接生效，需要前置一个使用init_table构建初始化ckpt的任务，具体步骤如下

  - 使用init_table构建初始化ckpt

    ```bash
    python -m tzrec.tools.dynamicemb.create_dynamicemb_init_ckpt \
    --pipeline_config_path {PATH_TO_CONFIG_WITH_DYNAMICEMB} \
    --world_size $WORLD_SIZE*$NPROC_PER_NODE \
    --save_dir {INIT_CKPT_PATH}
    ```

    - --pipeline_config_path: 训练配置文件
    - --world_size: 训练进程数，一般情况下为训练的torchrun命令中的 nnodes\*nproc-per-node
    - --save_dir: 初始化模型保存目录
    - --reader_worker_num:（可选）读worker数目，默认为自动根据cpu核数设置
    - --separator: (可选) embedding数据类型如果为string的情况下的分隔符

  - 使用初始化的ckpt训练模型

    ```bash
    torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    --nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
    -m tzrec.train_eval \
    --pipeline_config_path {PATH_TO_CONFIG_WITH_DYNAMICEMB} \
    --fine_tune_checkpoint {INIT_CKPT_PATH}/model.ckpt-0
    ```

(rocksdb-offloading)=

## RocksDB 分级卸载

当模型稀疏表规模超过单机 GPU HBM 与主机内存（DDR）容量时，可通过 `train_config.rocksdb_config` 将 `DynamicEmb` 表自动卸载到本地 SSD / NVMe（或 Extreme NAS）上的 RocksDB，以更少 GPU 支撑 TB 级超大规模稀疏训练，并兼顾高吞吐：

| 层级           | 存储介质            | 存放内容                                                                          | 核心优化                                                                                |
| -------------- | ------------------- | --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| **热层（L1）** | **GPU HBM**         | 高频活跃工作集（`DynamicEmb` 显存缓存）                                           | 融合 GPU 哈希查表，同 FeatureGroup 自动 table fusion                                    |
| **温层（L2）** | **主机 DDR**        | MILP 联合规划的写回 **RowCache**、**ScoreCache**、RocksDB block cache 与 memtable | 冷 key 概率准入、快速 score / 存在性过滤                                                |
| **冷层（L3）** | **本地 NVMe / SSD** | 按 rank 分片的本地 **RocksDB** 实例（`num_db_shards_per_rank`）                   | 异步写回、只读后台预取、原生多线程批量 I/O、`O_DIRECT` 直读、SST 块对齐与自适应后台限速 |

核心特性与约束：

- **自动启用 MILP 联合规划**：配置 `train_config.rocksdb_config` 后自动切换为 [MILP 分片规划](../usage/train.md#milp-planner)，一次性联合优化各表的分片策略、HBM 缓存比例、主机 DDR RowCache 额度与 SSD 容量预算，无需手工调表。
- **支持淘汰与准入策略**：RocksDB 表目前 `score_strategy` 仅支持 `STEP`、`TIMESTAMP` 和 `LFU`（`NO_EVICTION` 与 `CUSTOMIZED` 留在内存中），同时支持频次准入与概率准入。
- **全链路闭环**：无缝兼容分布式 checkpoint 保存与续训、`eval` / `predict_checkpoint` 复用恢复期预热的 RowCache、Delta Embedding Dump（含被淘汰 key 的 tombstone），以及 `export` 自动关闭 RowCache 并执行分布式 embedding 导出。

### RocksDB I/O 配置

在 `train_config.rocksdb_config` 下配置。默认使用单库，I/O 线程数按 rank 的 CPU 配额自动确定。`root_dir` 应指向本地盘（NVMe / ESSD）或类 NFS 高性能文件系统（Extreme NAS），切勿使用 OSS 挂载。

```protobuf
train_config {
    rocksdb_config {
        root_dir: "/mnt/local/rocksdb"
        sst_block_size_bytes: 2048
        block_align: true
        use_direct_reads: true
        io_threads_per_rank: 256
        num_db_shards_per_rank: 4
        async_writeback: true
        score_cache_bytes_per_rank: 1073741824
        score_cache_bucket_capacity: 4
        write_buffer_bytes_per_rank: 2147483648
        block_cache_data_bytes_per_rank: 4294967296
        enable_row_cache: true
        row_cache_admit_prob: 0.0625
        enable_prefetch: true
    }
}
```

- `sst_block_size_bytes`：省略时使用后端默认的 4 KiB。`block_align` 控制 SST 写块对齐。
- `use_direct_reads`：默认关闭。启用后可指定 `direct_read_alignment_bytes`（例如 `512`），RocksDB 会在工作目录所在挂载上验证显式对齐值；省略时使用 RocksDB 探测结果。
- `io_threads_per_rank`：同一 rank 的原生批量 I/O 线程总数，也是恢复 checkpoint 时文件读取线程数的上限。省略时根据 CPU 亲和性和本地 rank 数均分 CPU，线程数至少为 4 且不少于 DB 数。
- `num_db_shards_per_rank`：控制每个 rank 创建的本地 RocksDB 实例数，默认 `1`；同一张表的主记录和淘汰索引位于同一个 DB。
- `background_io_base_rate_per_rank_mib_per_sec` / `background_io_max_rate_per_rank_mib_per_sec`：单位为 MiB/s，限制同一 rank 内各 DB 的 flush 和 compaction 流量。只设其一时各阶段使用固定速率；两者都省略时不限速；两者都设时会在训练过程中动态调整限速。开启预取且使用本地 NVMe 时通常无需设置，仅在多卡共享盘或云盘出现后台 compaction 抢占读带宽时按需开启。
- `async_writeback`：默认关闭。启用后每个 DB 可以有一批待完成的后台写回，planner 会为每个 DB 额外预留一份写回暂存空间。
- `score_cache_bytes_per_rank`：每个 rank 用于缓存旧 score 和记录存在性的总预算（字节），默认 `0` 表示关闭。
- `score_cache_bucket_capacity`：每个 ScoreCache 桶的槽数，必须为正整数，默认 `4`。
- `write_buffer_bytes_per_rank`：每个 rank 内所有 DB 的 memtable 总预算（字节），必须大于 `0`，默认 1 GiB。
- `block_cache_data_bytes_per_rank`：每个 rank 给数据块留的 block cache 额度（字节），默认 1 GiB。
- `enable_row_cache`：默认关闭。启用后，MILP 会在各 node 的剩余 DDR 预算内，为卸载到 RocksDB 的表联合规划主机写回行缓存（RowCache）额度，并在计算 checkpoint 恢复的 `import_budget_bytes` 时扣除已分配的 RowCache 内存。`eval` 和 `predict_checkpoint` 模式也会为开启淘汰策略的表启用 RowCache 以复用恢复期预热的热行；`export` 模式会自动关闭 RowCache。
- `row_cache_admit_prob`：训练写回时，复访冷 key 遇到满桶的概率准入率，取值范围 `[0, 1]`，默认 `0.0625`（1/16）。
- `enable_prefetch`：默认开启（`true`）。在 GPU 训练阶段，基于下一个 batch 已分发的稀疏输入执行只读 GPU 缓存探测，并在后台并发预读 RocksDB 冷行，与当前步的前反向计算重叠；写回、淘汰与导入会自动失效受影响的预取行。设为 `false` 可关闭后台预取。

## 从ZCH训练好的模型迁移

如果已有用 `zch{}` 训练好的模型，希望切换到 `dynamicemb{}` 继续训练，可以使用 `tzrec.tools.dynamicemb.zch_to_dynamicemb_convert` 将ZCH checkpoint 转换为 dynamicemb 格式的 checkpoint，下游训练任务直接通过 `--fine_tune_checkpoint` 热启动。

```bash
python -m tzrec.tools.dynamicemb.zch_to_dynamicemb_convert \
--source_checkpoint_path {ZCH_CKPT_PATH}/model.ckpt-N \
--source_pipeline_config_path {PATH_TO_CONFIG_WITH_ZCH} \
--target_pipeline_config_path {PATH_TO_CONFIG_WITH_DYNAMICEMB} \
--save_dir {CONVERTED_CKPT_PATH}
```

- --source_checkpoint_path: ZCH 训练好的 checkpoint 目录（形如 `.../model.ckpt-N/`，需包含 `model/` 子目录的 DCP 分片）
- --source_pipeline_config_path: 原始训练所用的 pipeline 配置（特征上配置了 `zch{}`）
- --target_pipeline_config_path: 切换后的 pipeline 配置（同名特征上将 `zch{}` 替换为 `dynamicemb{}`，`embedding_dim` 保持一致）
- --save_dir: 转换后 checkpoint 的输出目录，工具会写入 `{save_dir}/model.ckpt-0/`
- --world_size:（可选）转换后 dynamicemb 分片的 world_size，默认从 source checkpoint 的 `.distcp` 文件名自动识别

### 迁移内容

- **Embedding**: ZCH 表中已学到的 embedding 向量会迁移到 dynamicemb。
- **分数（Scores）**: 仅当目标 `score_strategy` 为 `LFU` 或 `STEP` 时迁移；其它策略 dynamicemb 会自行初始化分数。
- **非 ZCH 部分**: 稠密层、非 ZCH embedding 及其对应 optimizer state 直接保留。

### 未迁移内容

- ZCH embedding 的 optimizer state 不迁移，dynamicemb 加载后自行冷启动。

ZCH 本身的配置详见 [ZCH](./zch.md)。
