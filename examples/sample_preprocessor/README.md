# 样本预处理插件示例

- [python/](python/duration.py) 包含 PyArrow 实现，`class_path` 为 `sample_preprocessor.python.duration.PyDuration`。
- [cpp/](cpp/) 包含 [C++ 实现](cpp/duration_op.cc)、Python 包装类和编译脚本，`class_path` 为 `sample_preprocessor.cpp.duration.CppDuration`。
- [config/](config/) 存放两种实现共用的 [pipeline 配置](config/duration.config) 和 [DurationConfig](config/duration.proto)。
- [tests/](tests/demo.py) 验证训练、评估和预测的输出。

在 TZRec 仓库根目录生成配置类，再运行所需的示例。C++ 版需要 C++20 编译器。

```bash
export PYTHONPATH=.:examples:${PYTHONPATH}
demo=examples/sample_preprocessor
python -m grpc_tools.protoc -I examples --python_out=examples "$demo/config/duration.proto"

python "$demo/tests/demo.py" python

python "$demo/cpp/build_cpp.py"
python "$demo/tests/demo.py" cpp
```

输入 `[null, 3, 8]` 时，`duration_filled` 为 `[0, 3, 8]`，`has_watch` 为 `[0, 0, 1]`。
部署时确保每个 worker 都能导入 `sample_preprocessor` 包和 `config/duration_pb2.py`。C++ 版还需包含在目标环境编译的 `cpp/_duration*.so`。
