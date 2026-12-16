# 样本预处理插件示例

两个示例共用 [duration.config](duration.config) 和 [DurationConfig](customer/duration.proto)。在 TZRec 仓库根目录运行以下命令，C++ 版需要 C++20 编译器。

```bash
export PYTHONPATH=.:${PYTHONPATH}
demo=examples/sample_preprocessor
python -m grpc_tools.protoc -I "$demo" --python_out="$demo" "$demo/customer/duration.proto"
python "$demo/demo.py" python
python "$demo/build_cpp.py"
python "$demo/demo.py" cpp
```

输入 `[null, 3, 8]` 时，`duration_filled` 为 `[0, 3, 8]`，`has_watch` 为 `[0, 0, 1]`。
部署时将 `class_path` 设为 `customer.duration.PyDuration` 或 `customer.duration.CppDuration`。每个 worker 都需能导入包含 `duration_pb2.py` 的 `customer` 包，C++ 版还需包含在目标环境编译的 `_duration*.so`。
