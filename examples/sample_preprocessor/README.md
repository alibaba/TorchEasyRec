# 样本预处理插件示例

[Python 插件](python/duration.py)和 [C++ 插件](cpp/duration_op.cc)共用一份[示例配置](config/duration.config)。

- `class_path` 在 Python 示例中为 `sample_preprocessor.python.duration.PyDuration`，在 C++ 示例中为 [`sample_preprocessor.cpp.duration.CppDuration`](cpp/duration.py)。
- `duration` 为可空的 `int64`，`click` 为标签。两版插件都过滤负时长，并对所有列应用相同的过滤条件。
- [duration.proto](config/duration.proto) 中的包名为 `customer`，消息名为 `DurationConfig`，因此 `config` 的类型写作 `[type.googleapis.com/customer.DurationConfig]`。
- 参数 `watch_threshold` 为 `int64`，默认值为 0，示例设为 3。
- 返回过滤后的完整批次，保留原列并新增两个 `int64` 列。`duration_filled` 将缺失时长补为 0。`has_watch` 在 `duration_filled` 大于阈值时为 1，否则为 0。

## 配置参数如何传入插件

两个插件都导入 `duration_pb2` 注册消息类型。TorchEasyRec 解包 `config` 后调用插件的 `__init__(mode, config)`。本例中 `config.watch_threshold` 为 3。省略整个 `config` 时，两个插件都使用阈值 0。

- Python 插件保存阈值，供 `transform(columns)` 使用。
- C++ 示例在 `transform(columns)` 中调用编译后的 `_duration.transform`，将列和阈值传给 C++ 函数 `Transform(input, 3, output)`。

## 运行示例

在 TorchEasyRec 仓库根目录执行以下命令。编译 C++ 示例需要支持 C++17 的编译器。

```bash
export PYTHONPATH=.:examples:${PYTHONPATH}
demo=examples/sample_preprocessor
python -m grpc_tools.protoc -I examples --python_out=examples "$demo/config/duration.proto"

python "$demo/tests/duration_example.py" python

python -m tzrec.tools.build_sample_preprocessor "$demo/cpp/duration_op.cc" --name _duration
python "$demo/tests/duration_example.py" cpp
```

[示例测试](tests/duration_example.py)读取 4 行，过滤第 2 行后得到以下结果。

| 列名              | 输入             | 输出         |
| ----------------- | ---------------- | ------------ |
| `duration`        | [null, -1, 3, 8] | [null, 3, 8] |
| `click`           | [1, 1, 0, 1]     | [1, 0, 1]    |
| `duration_filled` | —                | [0, 3, 8]    |
| `has_watch`       | —                | [0, 0, 1]    |

部署时确保每个 worker 都能导入 `sample_preprocessor` 包和 `config/duration_pb2.py`。C++ 版还需包含在目标环境编译的 `cpp/_duration*.so`。

## 在自己的工程中编译 C++ 插件

```bash
python -m tzrec.tools.build_sample_preprocessor src/click.cc \
    -I include --name _click --output_dir my_plugins
```

- `source` 为必填位置参数，指向定义 `Transform` 的源文件或头文件，支持相对路径和绝对路径。
- `-I` 指定额外的头文件目录，可重复使用。
- `--name` 指定扩展模块名，默认为源文件名去掉扩展名。
- `--output_dir` 指定输出目录，默认为源文件所在目录。

将工程根目录加入 `PYTHONPATH`。上例生成的扩展模块为 `my_plugins._click`。在插件中调用 `_click.transform`，`class_path` 填写 Python 插件类的完整导入路径。
