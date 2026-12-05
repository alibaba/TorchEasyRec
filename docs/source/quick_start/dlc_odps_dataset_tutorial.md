# DLC Tutorial (MaxCompute Table）

此文档提供在阿里云的PAI-DLC（分布式训练容器）中使用TorchEasyRec读取MaxCompute（MC）表进行模型训练的步骤和配置示例。

## 环境准备

### 创建数据集

进入[PAI控制台](https://pai.console.aliyun.com/)，点击 **AI资源管理-数据集** -> **创建数据集**。选择数据存储为**阿里云文件存储(NAS)**，挂载到`/mnt/data`下。任务运行时，会从挂载路径下读取训练数据和配置文件以及写入模型检查点等。

### 加载训练数据到MaxCompute

1. [安装并配置MaxCompute客户端](https://help.aliyun.com/zh/maxcompute/user-guide/maxcompute-client?spm=a2c4g.11186623.0.0.7e4e4be52z9TXQ#section-vd2-4me-7uu)

1. 获取并执行脚本来创建数据表并上传数据至MaxCompute

```bash
wget https://tzrec.oss-accelerate.aliyuncs.com/data/quick_start/upload_data.sh
bash upload_data.sh ${ODPS_PROJECT_NAME}
```

### 前置条件

- 在[MaxCompute控制台](https://maxcompute.console.aliyun.com/)的「租户管理」->「租户属性」页面打开**开放存储(Storage API)开关**。
- 「租户管理」->「新增成员」给相应用户授予「admin」权限；或参考[租户权限](https://help.aliyun.com/zh/maxcompute/user-guide/overview-1#cabfa502c288o)文档，精细授予用户Quota的使用权限

## 创建DLC任务

### 配置文件

配置文件以DIN为例 [multi_tower_din_taobao_dlc_mc.config](https://tzrec.oss-accelerate.aliyuncs.com/config/quick_start/multi_tower_din_taobao_dlc_mc.config)

### 配置任务

进入[PAI控制台](https://pai.console.aliyun.com)，并选择需要使用的工作空间，点击 **模型开发与训练-分布式训练(DLC)**，点击创建任务。

**节点镜像** 选择官方镜像`torcheasyrec:1.5.0-pytorch2.14.0-gpu-py311-cu130-ubuntu22.04`；如果所选机型支持[eRDMA](https://help.aliyun.com/zh/ecs/user-guide/erdma-overview)，请选择`torcheasyrec:1.5.0-pytorch2.14.0-gpu-py311-cu130-ubuntu22.04-erdma`

**数据集配置** 选择刚新建的NAS数据集

**资源配置** 选择框架为PyTorch，任务资源我们以选择`ecs.gn7i-c32g1.32xlarge`（单机4卡A10）为例（建议优先选择单机多卡机型，需要多机多卡训练时建议选择带RDMA的机型），**驱动设置选择580+**

**角色信息** 选择**PAI默认角色**

**执行命令** 如下

### 训练命令

设置`ODPS_ENDPOINT`为对应的MaxCompute服务地址，执行训练命令：

```bash
cd /mnt/data
wget https://tzrec.oss-accelerate.aliyuncs.com/config/quick_start/multi_tower_din_taobao_dlc_mc.config
# 安装tzrec并启动训练
pip install tzrec[cu130]==${TZREC_NIGHTLY_VERSION} -f http://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html --trusted-host tzrec.oss-accelerate.aliyuncs.com
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.train_eval \
--pipeline_config_path /mnt/data/multi_tower_din_taobao_dlc_mc.config \
--train_input_path odps://{project_name}/tables/taobao_data_train \
--eval_input_path odps://{project_name}/tables/taobao_data_test \
--model_dir /mnt/data/multi_tower_din_odps_dlc
```

- `--pipeline_config_path`: 训练用的配置文件路径。
- `--train_input_path`: 指定训练用的MaxCompute的表。
- `--eval_input_path`: 指定评估用的MaxCompute表。

MaxCompute表按如下格式设置：
odps://{project}/tables/{table_name}/{partition}，多表按逗号分隔
如果单表需要设置多个分区，可以用&简写，来分隔多个分区，odps://{project}/tables/{table_name}/{partition1}&{partition2}

nproc-per-node: 如果是cpu训练，则设置为固定值1

### 多个 DLC 复用同一组 ODPS 读会话

使用 Storage API 的 `OdpsDataset` 时，可以用一个 1 核 CPU Worker 保持读会话，多个训练作业共享这组会话。keeper 和训练镜像都需要包含 `keep_odps_sessions` 对应的 tzrec 版本。两端使用同一 MaxCompute endpoint、可访问这些 session 的身份和相同的 Storage API quota。以下示例假设 NAS 挂载在 `/mnt/data`，keeper 对目录有写权限，训练作业能读取清单。

共享文件只保存输入路径到有序 session ID 列表的映射：

```json
{
  "sessions": {
    "odps://{project}/tables/{table_name}/{partition1}&{partition2}": [
      "session-A",
      "session-B"
    ]
  }
}
```

ID 列表与 keeper 创建 session 时的分区组顺序一致。文件不保存列、行数、分区详情或读取进度：表、列投影、endpoint 和 quota 由各 DLC 自己的 pipeline 和运行环境提供，各 DLC 用本进程的 ODPS client 查询 session 状态与行数，并独立规划读取。附件时每个 DLC 会把 session 返回的列与本地列投影比较，不一致会报错。

清单目录需要支持硬链接。发布时先写临时文件再硬链接到目标路径，目标文件已存在会报错而不会覆盖；训练容器的文件系统用户需要对权限为 `0640` 的清单有读权限。

在 DLC 控制台选择 CPU 版 tzrec 镜像、单 Worker、1 vCPU、0 GPU，沿用训练任务的 MaxCompute 角色配置和 `ODPS_ENDPOINT`。keeper 的启动命令如下。

```bash
python -u -m tzrec.tools.keep_odps_sessions \
    --pipeline_config_path /mnt/data/pipeline.config \
    --output_dir /mnt/data/odps-sessions
```

`--output_dir` 下会根据首个输入表名、mode 和当前时间生成唯一文件名。日志出现 `ODPS keeper ready: <完整路径>` 后，训练 DLC 使用该路径。

如果训练命令覆盖了 `--train_input_path`，keeper 也要用 `--input_path 'odps://...'` 传入同一完整路径。用提交脚本时，通过 `KEEPER_INPUT_PATH` 传入该路径。keeper 按 `is_orderby_partition` 拆分 session。

Keeper 故障恢复时用 `--manifest` 传入原文件，继续保活其中的 ID：

```bash
python -u -m tzrec.tools.keep_odps_sessions \
    --pipeline_config_path /mnt/data/pipeline.config \
    --manifest /mnt/data/odps-sessions/<generated>.json
```

文件不存在时直接报错，不会创建新 session。续期只更新服务端过期时间，不修改文件。新的 session 组必须使用新的 `--output_dir` 生成新文件；同一个旧文件应由一个 keeper 接管，对同一 ID 重复续期是幂等的，但不要有意并行运行多个 keeper。

使用 PAI CLI 和专用资源配额时，也可通过以下脚本提交。先设置 `PAI_WORKSPACE_ID`、`PAI_RESOURCE_ID`、`PAI_NAS_DATASET_ID`、`KEEPER_IMAGE`、`ODPS_ENDPOINT`。运行时身份和网络配置可沿用现有任务，通过附加 CLI 参数传入。

```bash
export PIPELINE_CONFIG_PATH=/mnt/data/pipeline.config
export SESSION_DIR=/mnt/data/odps-sessions
bash scripts/submit_odps_keeper.sh create --dry-run
bash scripts/submit_odps_keeper.sh create
```

恢复时改为设置 `SESSION_MANIFEST` 并使用 `resume`：

```bash
export SESSION_MANIFEST=/mnt/data/odps-sessions/<generated>.json
bash scripts/submit_odps_keeper.sh resume
```

看到 keeper 日志出现 `ODPS keeper ready` 后，在每个训练 DLC 的所有节点上，在 `torchrun` 命令前设置下列环境变量。独立实验使用各自的 `--model_dir`。训练日志中的 `Attached ODPS sessions` 会打印每个输入对应的 ID。

```bash
export TZREC_ODPS_TRAIN_SESSION_MANIFEST=/mnt/data/odps-sessions/<generated>.json
```

评估数据需要单独固定时，用 `--mode eval` 和独立的 `--output_dir` 启动另一个 keeper，评估作业设置 `TZREC_ODPS_EVAL_SESSION_MANIFEST`。只固定训练数据时，评估仍按原配置读取。

keeper 启动时校验 session ID 和状态，再原子发布清单。正常运行时每 600 秒检查一次过期时间，按 Unix 毫秒时间戳读取 `ExpirationTime`。剩余时间不超过 11 小时 59 分钟时，keeper 请求续期，并检查同一 ID 的过期时间是否后移。一轮重试后若会话仍在最近一次确认的有效期内，keeper 保留原 ID 并在 60 秒后继续尝试。清单中的会话已经过期时，需要换一个目录重新创建 session。

共享会话固定每个 session 的行区间。每个作业的 shuffle、并行度、尾批策略和 checkpoint 进度仍影响模型实际收到的 batch。文件保持输入和 ID 的有序列表；若要求各 DLC 实际 batch 顺序一致，还需要一致的确定性读配置并关闭 shuffle。文件不记录消费进度，没有旧数据 checkpoint 的新 DLC 从自己的读计划开始。

MaxCompute 文档给出的读会话默认超时时间为 24 小时，支持通过已有 ID 重新加载 session，并通过 RowOffset 读取指定行区间。PyODPS 的刷新请求会发送 `session_refresh=true`。所查公开文档没有给出可连续续期的总时长，也没有承诺表或分区被覆盖后每个 row offset 仍映射到原记录。多表或按分区分别建 session 的输入也有多个创建时刻。需要跨作业复现时，优先使用写入已结束的版本化分区。[MaxCompute 开放存储 SDK 接口](https://help.aliyun.com/zh/maxcompute/open-storage-sample-java-sdk) · [PyODPS 续期实现](https://github.com/aliyun/aliyun-odps-python-sdk/blob/v0.13.3/odps/apis/storage_api/storage_api.py#L751-L779)

验收时，在两个独立 DLC 核对每个输入使用相同的 session ID，并分别查询行数，在相同 ID 和同一段 row offset 上比较有序业务主键或其摘要。用目标环境的响应确认 `ExpirationTime` 单位和续期窗口，记录第一次刷新前后的值。跨过原到期时间后，再用原 ID 读取相同行区间。训练任务之间可以重启 keeper，验证从原清单恢复。如果业务会覆写分区或做 compaction，还应在同类型测试表上覆盖对应操作，记录读成功、内容变化或服务报错。

### 评估命令

完成模型训练后，进行模型评估：

```bash
pip install tzrec[cu130]==${TZREC_NIGHTLY_VERSION} -f http://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html --trusted-host tzrec.oss-accelerate.aliyuncs.com
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.eval \
--pipeline_config_path /mnt/data/multi_tower_din_odps_dlc/pipeline.config \
--eval_input_path odps://{project_name}/tables/taobao_data_test
```

- --pipeline_config_path: 评估用的配置文件
- --checkpoint_path: 指定要评估的checkpoint, 默认评估model_dir下面最新的checkpoint
- --eval_input_path: 指定评估用的MaxCompute表

### 导出模型

导出训练好的模型：

```bash
pip install tzrec[cu130]==${TZREC_NIGHTLY_VERSION} -f http://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html --trusted-host tzrec.oss-accelerate.aliyuncs.com
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.export \
--pipeline_config_path /mnt/data/multi_tower_din_odps_dlc/pipeline.config \
--export_dir /mnt/data/multi_tower_din_odps_dlc/exported_model
```

- --pipeline_config_path: 导出用的配置文件
- --checkpoint_path: 指定要导出的checkpoint, 默认导出model_dir下面最新的checkpoint
- --export_dir: 导出到的模型目录

### 预测

使用导出的模型进行预测：

```bash
pip install tzrec[cu130]==${TZREC_NIGHTLY_VERSION} -f http://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html --trusted-host tzrec.oss-accelerate.aliyuncs.com
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.predict \
--scripted_model_path /mnt/data/multi_tower_din_odps_dlc/exported_model \
--predict_input_path odps://{project_name}/tables/taobao_data_test \
--predict_output_path odps://{project_name}/tables/taobao_data_test_output \
--reserved_columns user_id,adgroup_id,clk
```

- --scripted_model_path: 要预测的导出模型
- --predict_input_path: 指定预测用的MaxCompute表
- --predict_output_path: 预测结果的输出MaxCompute表
- --reserved_columns: 预测结果中要保留的输入列
- --output_columns: 预测结果中的模型输出列

## 注意事项

1. 确保在MaxCompute控制台中已为相关用户授予必要的权限以访问数据表。
1. 在训练命令中，`ODPS_ENDPOINT`环境变量需设置为对应的MaxCompute服务地址。
