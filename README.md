# DEIMv2 ONNX Inference (C# .NET 8 + Python)

一个同时包含 **.NET 8 C#** 与 **Python** 两种实现的 DEIMv2 目标检测推理仓库，基于 ONNX Runtime 与 OpenCV，实现高性能图像 / 视频检测与性能统计。

## 📂 项目结构

```text
DEIMv2.NET/           # .NET 8 推理与示例 (命令行 + API)
DEIMv2_Python/        # Python 推理版本
  onnx_inf.py         # Python 推理核心类与函数
  example_usage.py    # Python 示例（支持环境变量路径）
models/ (或 DEIMv2.NET/models/)   # 建议放置模型 best_stg2.onnx
samples/ (或 DEIMv2.NET/samples/)  # 示例图片 sample.jpg / 视频 sample.mp4
```

## ✨ 功能特性

- 统一的模型推理逻辑（图片 / 视频）
- 多次推理统计（平均、最小、最大、标准差、FPS）
- 自适应缩放 + 填充保持比例
- OpenCV 绘制检测框
- GPU 加速（C#：CUDA Execution Provider；Python：若安装 GPU 版 onnxruntime 可使用）
- 可通过环境变量 `DEIM_MODEL_PATH` / `DEIM_IMAGE_PATH` / `DEIM_VIDEO_PATH` 指定资源
- Git 预提交钩子：阻止 >20MB 文件误提交（建议用 Git LFS 管理大型模型）

## 🚀 .NET 版本使用

### 依赖准备 (.NET)

- .NET 8 SDK
- (可选) 已安装 CUDA (若使用 GPU)

### 运行示例

```powershell
cd DEIMv2.NET
# 运行（放置模型与图片到 models/ 与 samples/ 或使用环境变量）
dotnet run -- --onnx models/best_stg2.onnx --input samples/sample.jpg --runs 5
# 视频
dotnet run -- --onnx models/best_stg2.onnx --input samples/sample.mp4 --output result.mp4
# 禁用 GPU
dotnet run -- --onnx models/best_stg2.onnx --input samples/sample.jpg --gpu false
```

### 程序化调用示例 (C#)

```csharp
using DEIMv2.NET;
using var engine = new DEIMv2ONNXInference("models/best_stg2.onnx", threshold:0.5f, useGpu:true);
using var image = new OpenCvSharp.Mat("samples/sample.jpg", OpenCvSharp.ImreadModes.Color);
var result = engine.ProcessImage(image);
Console.WriteLine($"Detections: {result.DetectionCount}, Time: {result.InferenceTime:F4}s, FPS: {1/result.InferenceTime:F1}");
result.ResultImage.SaveImage("result.jpg");
```

## 🐍 Python 版本使用

### 依赖准备 (Python)

```bash
pip install onnxruntime opencv-python numpy
```

### 示例

```bash
python DEIMv2_Python/example_usage.py
```

或直接调用类：

```python
from DEIMv2_Python.onnx_inf import DEIMv2ONNXInference
engine = DEIMv2ONNXInference("models/best_stg2.onnx", threshold=0.5)
engine.process_image("samples/sample.jpg", output_path="py_result.jpg", num_runs=5)
```

## 📊 输出示例（图片推理）

```text
Warming up...
Running 5 inference iterations...
Run 1/5: 0.0245s (40.8 FPS)
Run 2/5: 0.0231s (43.3 FPS)
...
==================================================
INFERENCE TIMING STATISTICS
==================================================
Average time: 0.0235s (42.5 FPS)
Min time:     0.0229s (43.7 FPS)
Max time:     0.0245s (40.8 FPS)
Std deviation: 0.0005s
==================================================
```

## ⚙️ 环境变量支持

| 变量 | 用途 | 示例 |
|------|------|------|
| DEIM_MODEL_PATH | 模型路径 | E:\\models\\best_stg2.onnx |
| DEIM_IMAGE_PATH | 图片路径 | E:\\data\\test.jpg |
| DEIM_VIDEO_PATH | 视频路径 | E:\\data\\test.mp4 |

在 PowerShell 中：

```powershell
$env:DEIM_MODEL_PATH="D:\\models\\best_stg2.onnx"
$env:DEIM_IMAGE_PATH="D:\\images\\demo.jpg"
```

## 🧪 性能建议

- 使用 Release 构建（C#）
- 启用 GPU (CUDA)
- 避免每次重复加载模型
- 尽量重用 `Mat` / NumPy 缓冲区

## 🛡️ Git 策略

- `.gitignore` 已忽略 `bin/`, `obj/`, `venv/`, 大型模型与样本默认不进仓库
- `.git/hooks/pre-commit` 阻止 >20MB 文件直接提交
- 若需追踪大型文件：启用 Git LFS

```bash
git lfs install
git lfs track "*.onnx"
git add .gitattributes
git commit -m "chore: track onnx via LFS"
```

## 🔍 故障排查

| 问题 | 可能原因 | 解决 |
|------|----------|------|
| 模型无法加载 | 路径错误 / 权限 | 确认路径或使用环境变量 |
| GPU 未启用 | CUDA 未安装 / 版本不匹配 | 安装匹配版本 CUDA / 使用 CPU 模式 |
| FPS 低 | 调试构建 / CPU 模式 | 使用 Release + GPU |
| 提交被拒绝 | 文件 >20MB | 使用 Git LFS 或移除 |

## 📄 License

遵循上游 DEIMv2 / D-FINE 项目相同许可（请补充具体 License，如 MIT / Apache-2.0）。

## 🤝 Contributing

欢迎提交 Issue / PR：

1. 遵循现有代码风格
2. 提供必要注释与说明
3. 对公共 API 变更补充示例

---

若需要：我可以继续添加 GitHub Actions CI、示例模型占位脚本或打包发布流程。欢迎继续提出需求。
