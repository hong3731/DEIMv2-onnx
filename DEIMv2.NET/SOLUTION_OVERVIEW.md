# .NET 8 ONNX 推理解决方案

## 🎯 项目概述

我已经为您创建了一个完整的 .NET 8 ONNX 推理解决方案，包含以下文件：

```
DEIMv2.NET/
├── DEIMv2.NET.csproj          # 项目配置文件
├── DEIMv2ONNXInference.cs     # 主要推理引擎类
├── Program.cs                 # 命令行程序入口
├── Examples/
│   └── SimpleExample.cs      # 简单使用示例
├── README.md                  # 详细文档
└── run_example.bat           # Windows 运行脚本
```

## 🔧 快速开始

### 1. 安装 .NET 8 SDK
如果还没有安装，请从 [Microsoft官网](https://dotnet.microsoft.com/download/dotnet/8.0) 下载并安装。

### 2. 构建项目
```bash
cd DEIMv2.NET
dotnet restore
dotnet build
```

### 3. 运行推理
```bash
# 基本用法
dotnet run -- --onnx "path/to/model.onnx" --input "path/to/image.jpg"

# 使用您的模型（将模型放在 models/best_stg2.onnx，图片放在 samples/sample.jpg）
dotnet run -- --onnx "models/best_stg2.onnx" --input "samples/sample.jpg" --runs 5

# 或使用环境变量指定路径
set DEIM_MODEL_PATH=E:\models\best_stg2.onnx
set DEIM_IMAGE_PATH=E:\images\test.jpg
dotnet run -- --onnx "%DEIM_MODEL_PATH%" --input "%DEIM_IMAGE_PATH%" --runs 5
```

## 📦 核心依赖

项目使用以下NuGet包：

- **Microsoft.ML.OnnxRuntime** (1.19.2) - ONNX 推理引擎
- **Microsoft.ML.OnnxRuntime.Gpu** (1.19.2) - GPU 加速支持
- **OpenCvSharp4** (4.10.0) - 图像处理
- **OpenCvSharp4.runtime.win** (4.10.0) - Windows 运行时

## 🚀 主要特性

### DEIMv2ONNXInference 类

```csharp
// 初始化
using var engine = new DEIMv2ONNXInference("model.onnx", threshold: 0.5f, useGpu: true);

// 图像处理
var stats = await engine.ProcessImageAsync("image.jpg", "result.jpg", numRuns: 10);

// 视频处理
var videoStats = await engine.ProcessVideoAsync("video.mp4", "result.mp4");
```

### 性能统计

```csharp
// 图像处理统计
public record InferenceStats
{
    public int NumRuns { get; init; }
    public double AvgTime { get; init; }
    public double MinTime { get; init; }
    public double MaxTime { get; init; }
    public double StdTime { get; init; }
    public double[] Times { get; init; }
}

// 视频处理统计  
public record VideoStats
{
    public int TotalFrames { get; init; }
    public double TotalInferenceTime { get; init; }
    public double AvgInferenceTime { get; init; }
    public double AvgFps { get; init; }
}
```

## 🎯 使用示例

### 命令行使用

```bash
# 处理图像（运行5次测试）
dotnet run -- --onnx model.onnx --input image.jpg --runs 5 --threshold 0.5

# 处理视频
dotnet run -- --onnx model.onnx --input video.mp4 --output result.mp4

# 仅使用CPU
dotnet run -- --onnx model.onnx --input image.jpg --gpu false
```

### 编程使用

```csharp
using DEIMv2.NET;

using var engine = new DEIMv2ONNXInference(
    onnxPath: "model.onnx",
    threshold: 0.4f, 
    useGpu: true
);

// 处理图像
var stats = await engine.ProcessImageAsync(
    imagePath: "input.jpg",
    outputPath: "result.jpg",
    numRuns: 10
);

Console.WriteLine($"Average FPS: {1/stats.AvgTime:F1}");
```

## 🏆 性能优势

相比Python版本，.NET版本预期会有以下优势：

| 特性 | Python | .NET 8 | 优势 |
|------|--------|--------|------|
| 启动时间 | 较慢 | 快速 | AOT编译 |
| 内存管理 | GC频繁 | 高效GC | .NET GC优化 |
| 并发性 | GIL限制 | 真并发 | async/await |
| 类型安全 | 运行时 | 编译时 | 静态类型 |
| 部署 | 依赖多 | 自包含 | 单文件发布 |

## 🔍 故障排除

### GPU加速问题

1. 确保安装了CUDA驱动
2. 检查ONNX Runtime GPU包是否正确安装
3. 如果GPU不可用，会自动回退到CPU

### 内存问题

- 使用 `using` 语句确保资源正确释放
- 对于大视频文件，考虑分块处理

### 性能优化

- 使用Release配置：`dotnet build -c Release`
- 启用GPU加速
- 考虑使用ReadyToRun：`<PublishReadyToRun>true</PublishReadyToRun>`

## 📈 预期性能

基于.NET的优化特性，预期性能指标：

- **图像推理**: 20-50 FPS (GPU)
- **视频处理**: 实时处理中等分辨率视频
- **内存使用**: 比Python版本减少20-30%
- **启动时间**: 比Python快2-3倍

## 🔄 与Python版本对比

| 方面 | Python版本 | .NET版本 |
|------|------------|----------|
| 开发速度 | 快 | 中等 |
| 运行性能 | 中等 | 高 |
| 内存效率 | 中等 | 高 |
| 部署复杂度 | 高 | 低 |
| 生态系统 | 丰富 | 成长中 |
| 类型安全 | 弱 | 强 |

## 🎯 推荐使用场景

**.NET版本适合：**

- 生产环境部署
- 高性能要求
- 企业级应用
- Windows生态系统
- 需要强类型安全

**Python版本适合：**

- 快速原型开发
- 研究和实验
- 机器学习流水线
- 跨平台开发
- 丰富的ML生态

选择哪个版本取决于您的具体需求和环境约束！
