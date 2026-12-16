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

python -m tzrec.tools.build_sample_preprocessor "$demo/cpp/duration_op.cc" --name _duration
python "$demo/tests/demo.py" cpp
```

输入 `[null, 3, 8]` 时，`duration_filled` 为 `[0, 3, 8]`，`has_watch` 为 `[0, 0, 1]`。

部署时确保每个 worker 都能导入 `sample_preprocessor` 包和 `config/duration_pb2.py`。C++ 版还需包含在目标环境编译的 `cpp/_duration*.so`。

## 在自己的工程中编译 C++ 插件

将定义 `Transform` 的源文件路径传给编译工具，支持相对路径和绝对路径。默认在源文件旁生成同名扩展，可用 `--name` 和 `--output_dir` 指定模块名和输出目录。

```bash
python -m tzrec.tools.build_sample_preprocessor src/click.cc \
    -I include --name _click --output_dir my_plugins
```

同目录的头文件直接用 `#include "feature.h"` 引入。其他头文件目录可重复指定 `-I`。如果 `Transform` 完整定义在头文件中，可直接传入该 `.h` 文件。

在 `my_plugins/click.py` 中声明插件，将工程根目录加入 `PYTHONPATH`，在 `sample_preprocessor` 中设置 `class_path: "my_plugins.click.Click"`。

```python
from tzrec.datasets.preprocessor import CppSamplePreprocessor


class Click(CppSamplePreprocessor):
    module = "my_plugins._click"
```

`Transform(const Columns& input, ..., Columns& output)` 返回 `arrow::Status`。有参数时，参照[示例](cpp/duration.py)用 `config_type` 指定配置类，按中间参数的顺序在 `param_names` 中填写字段名。
