# 数据格式

TorchEasyRec作为阿里云PAI的推荐算法包，可以无缝对接MaxCompute的数据表，也可以读取OSS、NAS或Local环境中的CSV, Parquet文件，同时支持Kafka和Datahub的流式消息。
TorchEasyRec的OdpsDataset, ParquetDataset, KafkaDataset进一步可支持训练断点续训功能，当训练中断后可以从上次的数据位置继续训练，避免重复处理已消费的数据。启用[样本预处理](#sample_preprocessor)时，请注意各数据源的续训限制。

**一个最简单的data config的配置**

这个配置里面，读取MaxCompute的表作为输入数据（OdpsDataset），并且输入数据已经编码好，每个worker上以8192的batch_size，并行度为8来读取数据

```
data_config {
    batch_size: 8192
    dataset_type: OdpsDataset
    fg_mode: FG_NONE
    label_fields: "clk"
    num_workers: 8
}
```

目前支持以下几种dataset_type:

## OdpsDataset

输入数据为MaxCompute表

- **前置条件**:

  - 在[MaxCompute控制台](https://maxcompute.console.aliyun.com/)的「租户管理」->「租户属性」页面打开**开放存储(Storage API)开关**
  - 「租户管理」->「新增成员」给相应用户授予「admin」权限；或参考[租户权限](https://help.aliyun.com/zh/maxcompute/user-guide/overview-1#cabfa502c288o)文档，精细授予用户Quota的使用权限

- input_path: 按如下格式设置

  - `odps://{project}/tables/{table_name}/{partition}`，多表按逗号分隔
  - 如果单表需要设置多个分区，可以用`&`简写，来分隔多个分区，`odps://{project}/tables/{table_name}/{partition1}&{partition2}`

- 读取分区列

  - `input_path` 指定要读取的分区。需要在样本中使用分区值时，可在特征表达式中直接引用分区列。
  - 如果只有 [样本预处理插件](#sample_preprocessor) 需要分区列，在 `data_config` 中添加 `input_fields { input_name: "dt" input_type: STRING }` 即可，`dt` 为示例分区名。读取多个分区时，插件通过 `columns["dt"]` 获取每行所属的分区值。

- 运行训练/评估/导出/预测等命令时

  - **本地环境**：
    - 需要准备一个odps_conf文件，并在启动命令中设置在`ODPS_CONFIG_FILE_PATH`环境变量中
    ```bash
    cat << EOF >> odps_conf
    project_name=${PROJECT_NAME}
    access_id=${ACCESS_ID}
    access_key=${ACCESS_KEY}
    end_point=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api
    EOF

    ODPS_CONFIG_FILE_PATH=odps_conf \
    torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    --nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
    -m tzrec.train_eval \
    --pipeline_config_path ${PIPELINE_CONFIG}
    ```
  - **PAI-DLC/PAI-DSW环境**：
    - 需要设置`ODPS_ENDPOINT`的环境变量，并新建任务时，「角色信息」选择**PAI默认角色**
    ```bash
    ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
    torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    --nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
    -m tzrec.train_eval \
    --pipeline_config_path ${PIPELINE_CONFIG}
    ```

- 如果是预付费Quota，参考[独享数据传输服务](https://help.aliyun.com/zh/maxcompute/user-guide/purchase-and-use-exclusive-resource-groups-for-dts)文档购买和授权，可通过`odps_data_quota_name`传入购买的Quota名

- 如果CPU/GPU利用率都不高，可能是网络传输带宽瓶颈，可以尝试设置`odps_data_compression`为`ZSTD`来增大数据的压缩率，减少数据网络传输带宽

## ParquetDataset

输入数据为parquet格式

- input_path: 按如下格式设置

  - `${PATH_TO_DATA_DIR}/*.parquet`

- 注意: 如果每个parquet文件中的数据量不相等或文件数据小于worker数，ParquetDataset会自动重分配数据，来保证每个worker读取的数据量相等。但仍建议parquet文件数是 `nproc-per-node * nnodes * num_workers`的倍数，并且每个parquet文件的数据量基本相等，减少数据自动重分配的IO开销。

## CsvDataset

- input_path: 按如下格式设置

  - `${PATH_TO_DATA_DIR}/*.csv`

- 需设置`data_config.delimiter`来指名列分隔符，默认为`,`

- 需设置 `data_config.with_header`来指定是否有header行，默认为false

- 按需设置 `data_config.input_fields` 来指定schema，详见下文input_fields参数说明

- 注意:

  - 训练和评估时需要csv文件数是 `nproc-per-node * nnodes * num_workers`的倍数，并且每个csv文件的数据量相等
  - csv格式数据读性能有瓶颈

## KafkaDataset

输入数据为Kafka 或 [Datahub](https://help.aliyun.com/zh/datahub/product-overview/what-is-datahub) 消息流

- 输入消息流的内容是序列化的ArrowRecordBatch，支持两种序列化格式:

  - schema-less格式 (`record_batch.serialize()`): 需设置`data_config.input_fields`或`data_config.input_fields_str`来指定数据的schema
  - 带schema的格式 (Arrow IPC Stream): 无需设置`input_fields`，schema从消息中自动推断，上游新增列或调整列顺序无需重启训练即可自动适配，上游删除或修改Reader所需列（列名/类型）时会报错，且schema会占用消息体大小

- input_path: 按如下格式设置

  - `kafka://broker:9092/topic?group.id=consumer_group&auto.offset.reset=earliest`

  - 需以`&`分隔符来分隔kafka的参数，`group.id`是必选参数，其余参数参考[Kafka配置文档](https://github.com/confluentinc/librdkafka/blob/master/CONFIGURATION.md)

  - `enable.auto.commit`默认设置为`false`，KafkaDataset使用自身的checkpoint机制管理消费位点，不依赖Kafka broker端的offset提交。如需启用自动提交，可在URI中显式设置`enable.auto.commit=true`

  - 支持`start.timestamp.ms`参数，指定从某个时间戳（毫秒）开始消费，消费者会从各分区中时间戳 >= 该值的最早offset开始读取。当同时存在checkpoint时，checkpoint优先级更高

    - 示例:
      - `kafka://broker:9092/topic?group.id=consumer_group&auto.offset.reset=earliest&start.timestamp.ms=1711929600000`
    - 使用`start.timestamp.ms`时，时间戳到offset的解析（`offsets_for_times`）会分批请求并带重试，可通过如下环境变量调优，避免分区较多时单次请求超时：
      - `TZREC_KAFKA_OFFSETS_FOR_TIMES_BATCH_SIZE`: 每次`offsets_for_times`请求解析的分区数，默认`32`
      - `TZREC_KAFKA_OFFSETS_FOR_TIMES_TIMEOUT`: 每次`offsets_for_times`请求的超时时间（秒），默认`30.0`
      - `TZREC_KAFKA_OFFSETS_FOR_TIMES_RETRIES`: 每批请求失败后的重试次数，默认`2`

  - 支持`end.timestamp.ms`参数，可单独使用，也可与`start.timestamp.ms`组合成有限回放的时间窗口。

    - 示例:
      - `kafka://broker:9092/topic?group.id=consumer_group&auto.offset.reset=earliest&start.timestamp.ms=1711929600000&end.timestamp.ms=1712016000000`

  - 如需按分区轮询读取，可设置`data_config.kafka_partition_round_robin: true`，默认为false

  - 如需观察各worker的读取量，可设置`data_config.kafka_log_every_n_messages`，默认为0

- 注意:

  - 默认模式下，Kafka 分片数需是 `nproc-per-node * nnodes * num_workers` 的倍数，否则会导致数据倾斜；开启`kafka_partition_round_robin`后，只要求分片数不少于有效全局worker数（`world_size * max(data_config.num_workers, 1)`），不要求整除
  - 当输入数据为Datahub时，Datahub需设置为[Kafka兼容模式的Datahub](https://help.aliyun.com/zh/datahub/use-cases/datahub-kafka-compatibility-mode)， input_path按如下格式设置
    - `kafka://{dh_endpoint}/{dh_project.dh_topic}?group.id={dh_project.dh_group}&security.protocol=SASL_SSL&sasl.mechanism=PLAIN&sasl.username={access_id}&sasl.password={access_secrect}`
  - 当使用 Arrow IPC Stream 格式 (带 schema) 时，每个 Kafka消息应只包含一个 record batch。如果单个消息包含多个 record batches，只有第一个 batch 会被读取，后续 batches 将被忽略。如需发送多个 batches，请将其作为多个独立的 Kafka消息发送。

### 使用 Flink ArrowBatchUDTF 序列化数据

TorchEasyRec 提供了 Flink UDTF 用于将 Flink 流数据序列化为 Arrow IPC 格式，写入 Kafka 供 KafkaDataset 消费。

#### 下载 UDF JAR

- JAR 下载地址: `https://tzrec.oss-accelerate.aliyuncs.com/third_party/flink/flink-arrow-batch-udf-0.1.jar`

#### 在阿里云 Flink VVP 中使用

1. **注册 UDF**: 参考[UDF管理文档](https://help.aliyun.com/zh/flink/realtime-flink/user-guide/manage-udfs)注册 ArrowBatchUDTF，类名为 `com.aliyun.pai.flinkjob.ArrowBatchUDTF`

1. **SQL 使用示例**

```sql
-- 将数据序列化为 Arrow IPC 格式写入 Kafka
INSERT INTO kafka_sink
SELECT T.arrow_data
FROM source_table,
LATERAL TABLE(ArrowBatchUDTF(ROW(user_id, item_id, label, embedding))) AS T(arrow_data);
```

3. **配置参数**: 在 Flink Deployment Configuration 中添加 `pipeline.global-job-parameters`

```yaml
pipeline.global-job-parameters: |
  'arrow.batch.udtf.batch-size:"128"',
  'arrow.batch.udtf.bytes-limit:"917504"',
  'arrow.batch.udtf.compression:"ZSTD"',
  'arrow.batch.udtf.embed-schema:"true"',
  'arrow.batch.udtf.input-typeinfo:"user_id:BIGINT;item_id:BIGINT;label:FLOAT;embedding:ARRAY<FLOAT>"'
```

#### 配置参数说明

| 参数                            | 默认值 | 说明                                                                                                                                                                                                                                                                                   |
| ------------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| arrow.batch.udtf.batch-size     | 128    | 累积多少行后序列化为一个 Arrow IPC batch                                                                                                                                                                                                                                               |
| arrow.batch.udtf.bytes-limit    | 917504 | 单个序列化 batch 的最大字节数，超出会自动拆分。设置为 0 表示不限制。注意：该值需小于 [Kafka 消息大小上限](https://help.aliyun.com/zh/apsaramq-for-kafka/cloud-message-queue-for-kafka/product-overview/terms#dt-w4l-kbb-3df)，Kafka 默认消息大小为 1MB，建议调整 Kafka 消息大小至 10MB |
| arrow.batch.udtf.compression    | ZSTD   | 压缩编码，支持 ZSTD、LZ4_FRAME、UNCOMPRESSED                                                                                                                                                                                                                                           |
| arrow.batch.udtf.embed-schema   | false  | 是否在输出中嵌入 schema。设置为 true 时使用 IPC Stream 格式（带 schema），KafkaDataset 可自动推断 schema；设置为 false 时使用 schema-less 格式，需在 KafkaDataset 中配置 input_fields                                                                                                  |
| arrow.batch.udtf.input-typeinfo | 无     | 输入数据的 schema，格式为 `fieldName:TYPE;fieldName:TYPE;...`，支持的类型同下文`input_fields_str`                                                                                                                                                                                      |

## data_config配置

### fg_mode

- FG(Feature Generator) 的运行模式，支持FG_DAG, FG_NONE, FG_BUCKETIZE, FG_NORMAL

  - FG是进入模型推理前的一层特征变换，可以保证离在线特征变换的一致性，特征变换包含Combo/Lookup/Match/Expr等类型，详见[特征](./feature.md)章节。以LookupFeature的一种配置为例，特征变换为从`cate_map`中用`cate_key`查出值后，用`boundaries`进行分箱再进入模型推理

  ```
  feature_configs {
      lookup_feature {
          feature_name: "lookup_feat"
          map: "user:cate_map"
          key: "item:cate_key"
          embedding_dim: 16
          boundaries: [0, 1, 2, 3, 4]
      }
  }
  ```

  - 特征输入的side一共支持五种 \[`user`, `item`, `context`, `feature`, `const`\]，上述`lookup_feat`中的`cate_map`则是属于`user`side
    - `user`: 用户侧特征输入，线上推理时从请求中传入
    - `item`: 物品侧特征输入，线上推理时会从实时缓存在内存中的特征表里获取
    - `context`: 由上下文产生物品侧特征输入，线上推理时从请求中传入，如`recall_name`等
    - `feature`: 来自其他特征FG的输出，如下述`lookup_age_feat`的输入`age_binning`来自于RawFeature `age`的分箱结果
    - `const`: 输入为常量
    ```
    feature_configs {
        raw_feature {
            feature_name: "age_binning"
            expression: "user:age"
            embedding_dim: 16
            boundaries: [18, 25, 30]
        }
    }
    feature_configs {
        lookup_feature {
            feature_name: "lookup_age_feat"
            map: "item:age_map"
            key: "feature:age_binning"
            embedding_dim: 16
            boundaries: [0, 1, 2, 3, 4]
        }
    }
    feature_configs {
        lookup_feature {
            feature_name: "lookup_age_feat"
            map: "item:age_map"
            key: "const:age1"
            embedding_dim: 16
            boundaries: [0, 1, 2, 3, 4]
        }
    }
    ```

#### fg_mode=FG_DAG

- 训练时会在Dataset中执行FG，数据列名与各**特征的FG所依赖字段来源**同名，详见[特征](./feature.md)，Dataset会自动分析所有特征依赖的字段来源来读取数据。
  - 以上文LookupFeature为例，**特征FG所依赖字段来源**为`[cate_map, cate_key]`，Dataset会从输入表中读取名为`cate_map`和`cate_key`的列来做FG得到`lookup_feat`
- 该模式可以帮忙我们快速验证FG的训练效果，调优FG的配置，但由于训练时多了FG的过程，训练速度会受到一定程度的影响

#### fg_mode=FG_NORMAL

- 训练时会在Dataset中执行FG，但不是以DAG方式运行。因此特征的输入中如果有`feature`,`const`side的输入，也需要在输入表中。目前更建议使用`FG_DAG`模式

#### fg_mode=FG_NONE

- 训练时不会在Dataset中执行FG，输入数据为Fg编码后的数据，数据列名与**特征名**(`feature_name`)同名，Dataset会自动分析所有特征的特征名来读取数据
  - 以上文LookupFeature为例，**特征名**为`lookup_feat`，Dataset会从输入表中直接读取编码后的`lookup_feat`列直接进行模型训练和推理
- 该模式训练速度最佳，但需提前对数据提前进行FG编码，目前仅提供MaxCompute方式，步骤如下：
  - 在DLC/DSW/Local环境中生成fg json配置，上传至DataWorks的资源中，如果fg_output_dir中有vocab_file、自定义算子so等其他文件，也需要上传至资源中（`pyfg/lib/`开头的官方算子so由MaxCompute FG自行提供，不会输出到fg_output_dir中）
    ```shell
    cat <<EOF>> odps_conf
    access_id=${ACCESS_ID}
    access_key=${ACCESS_KEY}
    end_point=http://service.${region}-vpc.maxcompute.aliyun-inc.com/api
    EOF

    ODPS_CONFIG_FILE_PATH=odps_conf \
    python -m tzrec.tools.create_fg_json \
        --pipeline_config_path ${PIPELINE_CONFIG_PATH} \
        --fg_output_dir fg_output \
        --reserves ${COLS_YOU_WANT_RESERVE} \
        --fg_resource_name ${FG_RESOURCE_NAME} \
        --odps_project_name ${PROJECT_NAME}
    ```
    - --pipeline_config_path: 模型配置文件。
    - --fg_output_dir: fg json的输出文件夹。
    - --reserves: 需要透传到输出表的列，列名用逗号分隔。一般需要保留Label列，也可以保留request_id，user_id，item_id列，注意：如果模型的feature_config中有user_id，item_id作为特征，feature_name需避免与样本中的user_id，item_id列名冲突。
    - --fg_resource_name: 可选，fg json在MaxCompute中的资源名，默认为fg.json
    - --odps_project_name: 可选，将fg json文件上传到MaxCompute项目名，该参数必须配合参数fg_resource_name和环境变量ODPS_CONFIG_FILE_PATH一起使用
    - --ODPS_CONFIG_FILE_PATH: 该环境变量指向的是odpscmd的配置文件
  - 在[DataWorks](https://workbench.data.aliyun.com/)的独享资源组中安装pyfg，「资源组列表」- 在一个调度资源组的「操作」栏 点「运维助手」-「创建命令」（选手动输入）-「运行命令」
    ```shell
    /home/tops/bin/pip3 install http://tzrec.oss-accelerate.aliyuncs.com/third_party/pyfg112-1.1.2-cp37-cp37m-linux_x86_64.whl --index-url=https://mirrors.aliyun.com/pypi/simple/ --trusted-host=mirrors.cloud.aliyuncs.com
    ```
  - 在DataWorks中建立`PyODPS 3`节点运行FG，节点调度参数中配置好bizdate参数
    ```
    from pyfg112 import offline_pyfg
    offline_pyfg.run(
      o,
      input_table="YOU_PROJECT.TABLE_NAME",
      output_table="YOU_PROJECT.TABLE_NAME",
      fg_json_file="YOU_FG_FILE_NAME",
      partition_value=args['bizdate']
    )
    ```

| 参数                      | 默认值 | 说明                                                                                                                                                                                                 |
| ------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| input_table               | 无     | 输入表                                                                                                                                                                                               |
| output_table              | 无     | 输出表，会自动创建                                                                                                                                                                                   |
| fg_json_file              | 无     | FG 配置文件，json 格式                                                                                                                                                                               |
| partition_value           | 无     | 指定输入表的分区作为 FG 的输入，可支持多分区表，以逗号分隔                                                                                                                                           |
| force_delete_output_table | False  | 是否删除输出表，设置为 True 时会先自动删除输出表, 再运行任务                                                                                                                                         |
| force_update_resource     | False  | 是否更新资源，设置为 True 时会先自动更新资源, 再运行任务                                                                                                                                             |
| set_sql                   | 无     | 任务执行的[flag](https://help.aliyun.com/zh/maxcompute/user-guide/flag-parameters?spm=a2c4g.11186623.0.0.383a20d9CQnpaR#concept-2278178)，如set odps.stage.mapper.split.size=32;，注意需要以分号结尾 |

#### fg_mode=FG_BUCKETIZE

- 训练时在Dataset中执行FG的Bucketize部分，输入数据为Fg编码但未进行Bucketize的数据，Bucketize配置包含`hash_bucket_size`,`boundaries`,`vocab_dict`,`vocab_list`,`num_buckets`

  - 数据列名与**特征名**(`feature_name`)同名，Dataset会自动分析所有特征的特征名来读取数据
  - 以上文LookupFeature为例，**特征名**为`lookup_feat`，Dataset会从输入表中直接读取编码后的`lookup_feat`列直接进行模型训练和推理

- 该模式训练速度介于`FG_DAG`和`FG_NONE`之间，适用于在需要统计Bucketize前的数据分布来设置合适的Bucketize参数的情况，可以避免离线提前跑两次Fg编码

- 注意：在这种模式下，对数据提前进行FG编码时，使用的fg json配置不应该包含Bucketize配置，可以在`create_fg_json`时增加`--remove_bucketizer`参数来去除fg json配置中的Bucketize配置

  ```shell
  python -m tzrec.tools.create_fg_json \
      --pipeline_config_path ${PIPELINE_CONFIG_PATH} \
      --fg_output_dir fg_output \
      --reserves ${COLS_YOU_WANT_RESERVE} \
      --remove_bucketizer

  ```

- 注意：特征输入中`feature`side的输入(如`feature:xxx`)读到的是被引用特征**Bucketize之后**的值，因此被引用的特征需要满足以下条件之一，否则`--remove_bucketizer`会改变离线FG的计算结果，`create_fg_json`时会报错

  - 被引用的特征配置`stub_type: true`，即该特征只作为FG DAG的中间结果，不输出到表中。`--remove_bucketizer`会保留`stub_type: true`特征的Bucketize配置，如果该特征使用了`vocab_file`，该文件同样需要上传至资源中
  - 被引用的特征不配置Bucketize参数，如果模型需要Bucketize后的该特征，可以另外增加一个带Bucketize配置的特征来引用它

### fg_threads

- 每个dataloader worker上fg的运行线程数，默认为1，`nproc-per-node * num_workers * fg_threads`建议小于单机CPU核数

### label_fields

- label相关的列名，至少设置一个，可以根据算法需要设置多个，如多目标算法

  ```
    label_fields: "click"
    label_fields: "buy"
  ```

- label列的类型是数组时（例如上游表的类型为`array<bigint>`），会被解析成jagged label，
  取其中的values后和普通label一样使用，无需额外配置

### sample_weight_fields

- 训练样本的样本权重列名

### drop_remainder

- 是否丢弃掉最后一个不足batch_size的batch数据，默认为false
- 仅在训练时生效；等价于`min_batch_size`设置为`batch_size`；评估和预测不会因最后一个batch不足而丢弃数据

### min_batch_size

- 训练时，丢弃掉最后一个行数小于`min_batch_size`的batch，默认为0（不丢弃）；评估和预测时不生效
- 启用[前置预处理](#sample_preprocessor)时，按处理后的行数判断尾批。
- 须满足`min_batch_size <= batch_size`，否则训练时报错
- 使用BatchNorm等要求batch内至少2行样本的模型时，建议设置为2，避免样本表行数恰好使最后一个batch只剩1行导致训练失败

### batch_cost_size

- 用于限制一个batch数据的最大cost，主要适用于变长序列的模型（如DlrmHSTU）同步训练时，不同worker间由于序列长度差异过大，导致workload不一样导致的
- 通过 `data_config.sample_cost_field` 指定样本成本列。该列可以来自源表，也可以由[前置预处理插件](#sample_preprocessor)生成。单行成本不能超过 `batch_cost_size`。
  - 对于DlrmHSTU模型，cost列一般可以考虑设置为进入模型的token数 (contextual feature num + uih seq length + cand seq length)
- 注：需将data_config.batch_size设置得较大一些，来保证有足够的数据裁切够batch_cost_size
- 按成本组批时，批次可能小于 `min_batch_size`，且不能同时使用样本级打散。

### num_workers

- 每个`proc`上的读数据并发度，`nproc-per-node * num_workers`建议小于单机CPU核数
- 如果`num_workers==0`，数据进程和训练进程将会在一个进程中，便于调试

### in_order

- 是否按dataloader任务提交顺序返回batch，默认为true；仅在`num_workers > 0`时生效
- 设置为false时，先处理完的worker可以先返回batch，避免慢worker阻塞其他worker，但可能降低可复现性，并改变训练样本或预测结果的输出顺序
- 对于样本分布不均衡的数据，设置为false可能使训练过程看到的数据分布产生偏差

### prefetch_factor

- 每个dataloader worker预先准备的batch数，默认为2；仅在`num_workers > 0`时生效
- `in_order=true`时，一个worker读数据变慢（如ODPS读取抖动）会阻塞该rank，其他worker最多只能提前准备`prefetch_factor`个batch；调大该值可以吸收读取抖动、减少训练等数据的时间，同时保持batch顺序
- 每个rank最多缓存`num_workers * prefetch_factor`个batch，调大时需关注内存占用

### 训练进程分核与稀疏缓冲区复用

以下功能默认关闭，修改后需重启训练进程和 worker。先用原配置记录吞吐和内存，再逐项开启。

#### CPU 分核

- 仅在训练加载器的 `num_workers > 0` 时读取分核变量。设为 0 时忽略分核设置。训练进程的亲和性保持到退出。分核生效时，GraphLearn 采样服务、样本打乱协调进程和它启动的读取进程也使用 worker 核。训练中创建的评估加载器沿用训练加载器的 worker 核，独立评估和预测不主动分核。
- 设置 `TZREC_AUTO_AFFINITY=1` 开启自动分核。要求 Linux、本机进程数不超过可见设备数，且当前设备序号等于 `LOCAL_RANK`。框架通过设备 PCI 地址查询 NUMA 节点，仅分配进程在该节点上允许使用的 CPU。同一节点的训练进程共享训练核，目标为每个 rank 两个逻辑核，按同核线程成组分配，至少保留一半逻辑核给数据加载。
- 设备的 `numa_node` 为 -1 时，仅当系统只有一个在线 NUMA 节点才使用该节点。若不满足上述自动分核条件（例如当前设备序号与 `LOCAL_RANK` 不一致），或设备映射仍不明、无法读取拓扑、可用核不足，框架会打印 `Skipping automatic CPU affinity`，保留原调度并继续训练。已生成分核方案但实际绑核失败时会报错。通过 `Loader CPU affinity` 日志核对实际分配。
- 手动分核优先于自动分核。请同时设置 `TZREC_TRAIN_CPUS` 和 `TZREC_WORKER_CPUS`。每项用逗号分隔 CPU 编号或闭区间，例如 `0,2-3`。默认本机所有 rank 共用一份列表，也可用分号按本机 rank 顺序分隔多份列表，例如 `'0,2-3;4-6'`。只设一项、列表格式错误、两组 CPU 重叠或超出进程允许范围会报错。

#### 训练稀疏缓冲区

- `TZREC_SPARSE_BUFFER_MIB` 仅用于训练。0 表示关闭，启用时须为至少 32 的整数，单位为 MiB。要求 Linux、`fork`、可用的加速设备、`num_workers > 0`、`prefetch_factor > 0` 和 `pin_memory: true`。配置不符合要求会导致启动失败。
- 使用自动分核或缓冲区时，分布式启动器需提供本机训练进程数 `LOCAL_WORLD_SIZE`，并满足 `0 <= LOCAL_RANK < LOCAL_WORLD_SIZE`。单进程未设置时会告警并按 1 计算。分布式训练缺少该值或取值无效时，自动分核会跳过，启用了缓冲区则报错。
- 容器的共享内存可能很小，请用 `df -h /dev/shm` 检查可用量。槽位按需创建，每个槽位按完整容量占用共享内存。启动时按本机进程数 × 每进程实际 worker 数 × 预取因子 × 槽容量检查上限。出现 `Insufficient /dev/shm` 时请增大共享内存或减少槽容量、worker 数或预取因子，并为其他张量留出余量。
- 槽位由 PyTorch 管理。使用 Linux 的 `file_descriptor` 共享方式时，所有进程释放对应引用和映射后，系统回收内存。使用 `file_system` 等保留文件名的方式时，异常退出可能留下共享内存文件。重启前请确认旧进程已退出并复查可用量，避免删除其他作业的文件。
- 每批仅复用首个符合条件的普通稀疏 ID 组，支持连续的一维 int32 和 int64。直通特征、带权组沿用原路径。分块输入（`INPUT_TILE` 以 2 或 3 开头）跳过缓冲区初始化和容量检查。完成独立锁页复制后才允许下一批覆盖槽位。
- 从 `Sparse ID buffers enabled` 查看实际 worker 数、每个 worker 的槽位数及槽容量。每个 rank 的 worker 0 对以下事件各记录一次。首次分配会打印 `slot allocated`。小于 32 MiB、超过槽容量、暂无空槽时分别打印 `below minimum`、`above capacity`、`no free slot`，该组沿用原路径。这些日志仅用于抽样排查。

取消自动和手动分核变量，将槽容量设回 0 并重启即可恢复默认行为。

例如，在启动训练前开启自动分核和共享缓冲区。请根据实际批次大小和主机内存调整 `num_workers` 和槽容量。

```bash
export TZREC_AUTO_AFFINITY=1
export TZREC_SPARSE_BUFFER_MIB=64
```

### kafka_partition_round_robin

- 仅对KafkaDataset生效，默认为false；开启后启动时按leader排序分区并分发到各worker（有效全局worker数为`world_size * max(data_config.num_workers, 1)`），每个worker为自己负责的分区各创建一个consumer
- 每次从当前分区读取最多N条消息。N按消息平均行数估算，使各分区轮完一轮约凑满一个batch；根据缓存的水位跳过空分区和已追平的分区
- 分区归属依据启动时的leader排序，运行期间固定；每个worker的consumer数量等于其负责的分区数

### kafka_log_every_n_messages

- 仅对KafkaDataset生效，默认为0，关闭worker解码计数与训练日志中的累计位点推进量两类日志；设置为N时，每个worker每成功解码N条Kafka消息，打印一次该worker按分区的累计解码消息数，例如`KafkaReader[rank-0|worker-1] decoded_messages=1000 partitions={'topic:1': 600, 'topic:3': 400}`；同时各rank的训练日志每隔`train_config.log_step_count_steps`步输出一次累计位点推进量
- 一条消息计1条，包含零行消息和已解码但尚未训练的预取数据，不包含错误消息和解码失败的消息

### shuffle

- 是否训练时打散数据，默认为false

### shuffle_buffer_size

- 最多缓存多少个batch用于打散数据，默认为32

### shuffle_mode

- 打散模式，默认为`BATCH`
  - `BATCH`：每个读取worker各自缓存若干完整batch并随机输出，batch内样本组合不变
  - `SAMPLE_WINDOW`：样本级打散。同一 rank 内的读取单元将样本汇入共享池。池满后冻结为一个窗口，随机排列窗口内的样本并按批输出。新到达的样本进入下一窗口。
  - `SAMPLE_ROLLING`：样本级打散。共享池填满后，每次随机抽取`batch_size`条样本输出并移出池，补满后再抽下一批
- 仅训练（`Mode.TRAIN`）且`shuffle=true`时生效；评估、预测不生效
- 支持的训练数据源：`KafkaDataset`、`ParquetDataset`、`OdpsDataset`，以及单rank的`CsvDataset`
- 每个rank独立维护一个样本池，样本只在本rank内混洗；不同rank之间不交换样本

样本级打散配置示例：

```protobuf
data_config {
    batch_size: 512
    num_workers: 16
    shuffle: true
    shuffle_buffer_size: 98
    shuffle_mode: "SAMPLE_ROLLING"
}
```

- 此例中每个rank的样本池容量为 512 x 98 = 50176 条样本; `num_workers=0`时读取仍在后台读取单元进行，主进程直接领取组好的batch完成特征处理
- 池未满时会等待填满才出批，低流量场景下调小`shuffle_buffer_size`可让首个batch更快产出

### fg_encoded_multival_sep

- fg_mode=FG_NONE 数据已经被FG编码好 时，数据的多值分割符，默认为chr(3)

### input_fields

```
input_fields {
    input_name: "input1"
}
input_fields {
    input_name: "input2"
    input_type: DOUBLE
}
```

- 当使用CsvDataset，如果出现以下情况，需要按如下方式指定`input_fields`，其余Dataset可以自动推理字段类型
  - 情况一：csv文件没有header行时 => 需至少设置`input_name`
  - 情况二：csv文件中存在某列的整列为空值时，或遇到`column [xxx] with dtype null is not supported now`报错时 => 需进一步设置`input_type`，目前`input_type`支持设置 INT32 | INT64 | FLOAT | DOUBLE | STRING
- 当使用KafkaDataset：
  - `input_type` 支持设置 INT32 | INT64 | FLOAT | DOUBLE | STRING | ARRAY_INT32 | ARRAY_INT64 | ARRAY_FLOAT | ARRAY_DOUBLE | ARRAY_STRING | ARRAY_ARRAY_INT32 | ARRAY_ARRAY_INT64 | ARRAY_ARRAY_FLOAT | ARRAY_ARRAY_DOUBLE | ARRAY_ARRAY_STRING | MAP_STRING_INT32 | MAP_STRING_INT64 | MAP_STRING_FLOAT | MAP_STRING_DOUBLE | MAP_STRING_STRING | MAP_INT64_INT32 | MAP_INT64_INT64 | MAP_INT64_FLOAT | MAP_INT64_DOUBLE | MAP_INT64_STRING | MAP_INT32_INT32 | MAP_INT32_INT64 | MAP_INT32_FLOAT | MAP_INT32_DOUBLE | MAP_INT32_STRING

### input_fields_str

`input_fields_str`是`input_fields`的简化配置格式，格式为: `field_name1:field_type1;field_name2:field_type2;`

示例:

```
data_config {
    input_fields_str: "user_id:BIGINT;item_id:BIGINT;label:FLOAT;features:ARRAY<FLOAT>;"
}
```

支持的类型名:

- 基本类型: INT, INT32, BIGINT, INT64, STRING, FLOAT, DOUBLE
  - 类型别名: BIGINT=INT64, INT=INT32 (在基本类型、ARRAY、MAP中均可使用)
- 数组类型: ARRAY<INT>, ARRAY<BIGINT>, ARRAY<STRING>, ARRAY<FLOAT>, ARRAY<DOUBLE>
- 嵌套数组: ARRAY\<ARRAY\<INT>>, ARRAY\<ARRAY\<BIGINT>>, ARRAY\<ARRAY\<FLOAT>>, ARRAY\<ARRAY\<DOUBLE>>, ARRAY\<ARRAY\<STRING>>
- Map类型: MAP\<STRING,INT>, MAP\<STRING,BIGINT>, MAP\<STRING,FLOAT>, MAP\<STRING,DOUBLE>, MAP\<STRING,STRING>, MAP\<INT,INT>, MAP\<INT,BIGINT>, MAP\<INT,FLOAT>, MAP\<INT,DOUBLE>, MAP\<INT,STRING>, MAP\<BIGINT,INT>, MAP\<BIGINT,BIGINT>, MAP\<BIGINT,FLOAT>, MAP\<BIGINT,DOUBLE>, MAP\<BIGINT,STRING>
- 逗号周围允许空格: `MAP<STRING, BIGINT>` 是有效的

注意: 如果同时设置了`input_fields_str`和`input_fields`，`input_fields_str`优先级更高。

### sample_preprocessor

`data_config.sample_preprocessor` 用于配置样本预处理插件，支持新增或改写列、过滤、重排和扩行。

Parquet、ODPS、CSV 和 Kafka 在样本打散和组批前调用插件。`OdpsDatasetV1` 不支持样本预处理。

Kafka 每条消息调用一次插件，只传入业务列。输出行继承原消息的事件时间，批次时间取该批保留样本的最大事件时间。

#### 配置参数

| 参数             | 类型                  | 是否必填       | 说明                                                                      |
| ---------------- | --------------------- | -------------- | ------------------------------------------------------------------------- |
| `class_path`     | `string`              | 是             | 插件类的完整 Python 导入路径。C++ 插件填写 Python 封装类的路径。          |
| `output_columns` | `repeated string`     | 有新增列时必填 | 插件返回的全部新增列名，每列声明一次，不能与源列重名。                    |
| `config`         | `google.protobuf.Any` | 否             | 插件自定义的 Protobuf 消息。使用时需在插件模块中导入对应的 `*_pb2` 模块。 |

- 仅供插件使用的源列需在 `data_config.input_fields` 或 `data_config.input_fields_str` 中声明。
- 新增列用作负采样的候选物品特征时，需将其加入采样器的 `attr_fields`，并在采样数据中提供该属性。

#### 插件接口

Python 插件和 C++ 封装类均继承 `tzrec.datasets.preprocessor.sample_preprocessor.BaseSamplePreprocessor`。

`__init__(self, mode, config)`

- `mode` 为 `Mode.TRAIN`、`Mode.EVAL` 或 `Mode.PREDICT`。
- `config` 为 TorchEasyRec 解包后的自定义 Protobuf 消息，未配置时为 `None`。

`transform(self, columns)`

- `columns` 为只读的 `Mapping[str, pyarrow.Array]`，包含全部已选源列。输入行数可能与 `batch_size` 不同。
- 返回 `dict[str, pyarrow.Array]`，包含下游所需的全部列。各列须等长、逐行对齐，非空结果的列名和 Arrow 类型须保持一致。
- 全部过滤时，保留所需列名并返回零长度数组。

分布式训练按固定行数组批时，请确保过滤或扩行后各 rank 的训练步数一致。

#### 断点续训

使用 Parquet 或 ODPS 训练时，启用预处理后仍可用 `--continue_train` 从 epoch 中途续训，无需额外配置。框架按每个数据源已消费的最大行号保存进度。预处理只新增或改写列且保持行序时，源行号与输出样本一一对应。

以下情况只能近似恢复，可能跳过或重复部分样本。

- 如果一个输入块经过过滤或扩行后行数发生变化，所有输出样本都使用该块最后一行的行号。若输出分成多个训练批次，保存检查点时只训练了第一个批次，续训会跳过该块剩余的样本。
- 如果整块数据都被过滤，该块不会单独推进进度，续训时可能重新读取。
- 如果输入和输出行数相同，框架按位置沿用源行号。插件重排行序或同时过滤和扩行时，行号可能与实际样本不匹配。
- 启用 shuffle 后，缓冲区中行号小于已保存进度的样本可能还未参与训练，续训时会被跳过。

其他数据源沿用各自的恢复方式。

- CSV 不提供源行号，从 epoch 中途续训时会重新读取当前 epoch 的数据。
- Kafka 按分区 offset 续训，不保证精确恢复。整条消息被过滤时不会单独更新位点。消息跨批或样本打散后，恢复时可能跳过尚未训练的样本。

#### C++ 扩展接口

`arrow::Status Transform(const Columns& input, Columns& output)`

- `input` 为只读的源列，`output` 用于写入完整批次。两者均为 `tzrec::Columns`，将列名映射到 `std::shared_ptr<arrow::Array>`。
- 如需自定义参数，可在 `input` 和 `output` 之间声明。插件调用编译后的扩展函数时，按顺序传入列字典和自定义参数，接收完整列字典。
- 返回值为 `arrow::Status`，成功时返回 `arrow::Status::OK()`。

#### Python 和 C++ 示例

两个插件共用[示例配置](../../../examples/sample_preprocessor/config/duration.config)和[参数定义](../../../examples/sample_preprocessor/config/duration.proto)。`config` 的消息类型为 `customer.DurationConfig`，参数 `watch_threshold` 为 `int64`，默认值为 0，示例设为 3。

- [Python 插件](../../../examples/sample_preprocessor/python/duration.py)的 `class_path` 为 `sample_preprocessor.python.duration.PyDuration`。
- [C++ 插件](../../../examples/sample_preprocessor/cpp/duration_op.cc)的 `class_path` 为 [Python 封装类](../../../examples/sample_preprocessor/cpp/duration.py)的路径 `sample_preprocessor.cpp.duration.CppDuration`。

在 TorchEasyRec 仓库根目录执行以下命令。仅运行 Python 示例时，可跳过最后两条命令。编译 C++ 示例需要支持 C++17 的编译器。

```bash
export PYTHONPATH=.:examples:${PYTHONPATH}
demo=examples/sample_preprocessor
python -m grpc_tools.protoc -I examples --python_out=examples "$demo/config/duration.proto"
python "$demo/tests/duration_example.py" python

python -m tzrec.tools.build_sample_preprocessor "$demo/cpp/duration_op.cc" --name _duration
python "$demo/tests/duration_example.py" cpp
```

[示例测试](../../../examples/sample_preprocessor/tests/duration_example.py)输入 5 条样本，过滤 1 条负时长样本后，剩余 4 条组成一个训练批次。`duration_filled` 将缺失时长补为 0，`has_watch` 表示时长是否大于 `watch_threshold`。

#### 在自己的工程中编译 C++ 插件

```bash
python -m tzrec.tools.build_sample_preprocessor src/click.cc \
    -I include --name _click --output_dir my_plugins
```

- `source` 为必填位置参数，指向定义 `Transform` 的源文件或头文件，支持相对路径和绝对路径。
- `-I` 指定额外的头文件目录，可重复使用。
- `--name` 指定扩展模块名，默认为源文件名去掉扩展名。
- `--output_dir` 指定输出目录，默认为源文件所在目录。

上例生成的扩展模块为 `my_plugins._click`。将工程根目录加入 `PYTHONPATH`，在 Python 插件中调用 `_click.transform`。部署时确保每个 worker 都能导入插件、生成的 `*_pb2.py` 和在目标环境编译的扩展模块。

### 更多配置

- [参考文档](../proto.html#tzrec.protos.DataConfig)
