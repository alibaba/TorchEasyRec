# 样本预处理插件示例

- [python/](python/duration.py) 包含 PyArrow 实现，`class_path` 为 `sample_preprocessor.python.duration.PyDuration`。
- [cpp/](cpp/) 包含 [C++ 实现](cpp/duration_op.cc) 和[插件声明](cpp/duration.py)，`class_path` 为 `sample_preprocessor.cpp.duration.CppDuration`。
- [config/](config/) 存放两种实现共用的 [pipeline 配置](config/duration.config) 和 [DurationConfig](config/duration.proto)。
- [tests/](tests/demo.py) 用一个训练批次验证两列特征的输出。

以下命令在 TZRec 仓库根目录执行。编译 C++ 示例需要支持 C++17 的编译器。
自定义插件也可以放在自己的工程中，将插件包的上级目录加入 `PYTHONPATH` 即可导入。

```bash
export PYTHONPATH=.:examples:${PYTHONPATH}
demo=examples/sample_preprocessor
python -m grpc_tools.protoc -I examples --python_out=examples "$demo/config/duration.proto"

python "$demo/tests/demo.py" python

python -m tzrec.datasets.preprocessor.build "$demo/cpp/duration_op.cc" --name _duration
python "$demo/tests/demo.py" cpp
```

输入 `[null, 3, 8]` 时，`duration_filled` 为 `[0, 3, 8]`，`has_watch` 为 `[0, 0, 1]`。

C++ 只需实现 `Transform(const Columns& input, ..., Columns& output)`，返回 `arrow::Status`。
在 `CppSamplePreprocessor` 子类中指定扩展模块 `module`。有参数时，用 `config_type` 指定配置类，按中间参数的顺序在 `param_names` 中填写字段名。

部署时确保每个 worker 都能导入 `sample_preprocessor` 包和 `config/duration_pb2.py`。C++ 版还需包含在目标环境编译的 `cpp/_duration*.so`。
