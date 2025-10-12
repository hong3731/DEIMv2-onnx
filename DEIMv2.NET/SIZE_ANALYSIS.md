# 📦 .NET ONNX 应用发布体积分析报告

## 🔍 体积问题根源分析

### **测试结果**
| 发布类型 | EXE大小 | 依赖文件 | 总体积 | 部署复杂度 |
|---------|---------|----------|--------|------------|
| 单文件+GPU | 710MB | 4个.lib | ~710MB | ⭐ |
| 框架依赖+GPU | 613MB | 4个.lib | ~613MB | ⭐⭐⭐ |

### **体积组成分析**
```
DEIMv2.NET.exe (GPU版本) = 710MB
├── .NET Runtime (约80MB)
├── ONNX Runtime Core (约20MB)
├── ONNX Runtime CUDA Provider (约500MB) ⚠️ 主要元凶
├── OpenCV (约60MB)
├── TensorRT Provider (约30MB)
└── 应用代码 (约5MB)
```

## 🎯 体积优化策略

### **策略1: CPU版本 (推荐日常使用)**
```bash
# 使用CPU版本的ONNX Runtime
dotnet add package Microsoft.ML.OnnxRuntime --version 1.19.2
# 移除GPU版本
dotnet remove package Microsoft.ML.OnnxRuntime.Gpu

# 预期体积: ~150MB (减少75%)
```

### **策略2: 动态GPU加载**
```csharp
// 运行时检测GPU并动态加载
public class AdaptiveOnnxEngine
{
    public static DEIMv2ONNXInference Create(string modelPath)
    {
        if (IsCudaAvailable())
        {
            // 动态加载GPU版本
            return new DEIMv2ONNXInference(modelPath, useGpu: true);
        }
        else
        {
            // 使用CPU版本
            return new DEIMv2ONNXInference(modelPath, useGpu: false);
        }
    }
}
```

### **策略3: 模块化部署**
```
部署结构:
├── DEIMv2.NET.exe (CPU版本, ~150MB)
├── gpu-runtime/
│   ├── onnxruntime_providers_cuda.dll
│   └── install-gpu.bat
└── README.txt (GPU安装说明)
```

### **策略4: 云原生部署**
```dockerfile
# 多阶段Docker构建
FROM mcr.microsoft.com/dotnet/runtime:8.0 AS base
FROM nvidia/cuda:12.0-runtime-ubuntu20.04 AS gpu-runtime
FROM base AS final
COPY --from=gpu-runtime /usr/local/cuda/lib64/* /lib/
```

## 💡 推荐的发布方案

### **🎯 方案A: 双版本发布**
```bash
# 1. CPU版本 (通用)
dotnet publish -c Release -p:UseOnnxRuntimeCpu=true
# → DEIMv2.NET-CPU.exe (~150MB)

# 2. GPU版本 (高性能)
dotnet publish -c Release -p:UseOnnxRuntimeGpu=true  
# → DEIMv2.NET-GPU.exe (~710MB)
```

### **🎯 方案B: 智能安装器**
```bash
# 创建安装程序
DEIMv2-Installer.exe
├── 检测硬件配置
├── 下载对应版本
└── 自动配置环境
```

### **🎯 方案C: 网络部署**
```bash
# 主程序 (小体积)
DEIMv2.NET.exe (~50MB)
└── 首次运行时下载GPU运行时
```

## 🔧 具体实现建议

### **1. 条件编译配置**
```xml
<!-- DEIMv2.NET.csproj -->
<PropertyGroup>
  <UseGpuRuntime Condition="'$(UseGpuRuntime)' == ''">true</UseGpuRuntime>
</PropertyGroup>

<ItemGroup Condition="'$(UseGpuRuntime)' == 'true'">
  <PackageReference Include="Microsoft.ML.OnnxRuntime.Gpu" Version="1.19.2" />
</ItemGroup>

<ItemGroup Condition="'$(UseGpuRuntime)' != 'true'">
  <PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.19.2" />
</ItemGroup>
```

### **2. 运行时GPU检测**
```csharp
public static class GpuDetector
{
    public static bool IsCudaAvailable()
    {
        try
        {
            var sessionOptions = new SessionOptions();
            sessionOptions.AppendExecutionProvider_CUDA(0);
            return true;
        }
        catch
        {
            return false;
        }
    }
}
```

### **3. 构建脚本**
```powershell
# build.ps1
param(
    [switch]$Gpu,
    [switch]$SingleFile = $true,
    [string]$Runtime = "win-x64"
)

if ($Gpu) {
    Write-Host "🚀 构建GPU版本..."
    dotnet publish -c Release -r $Runtime --self-contained -p:UseGpuRuntime=true
    Write-Host "📦 GPU版本完成 (~710MB)"
} else {
    Write-Host "🚀 构建CPU版本..."
    dotnet publish -c Release -r $Runtime --self-contained -p:UseGpuRuntime=false
    Write-Host "📦 CPU版本完成 (~150MB)"
}
```

## 📊 性能对比

| 版本 | 体积 | 推理速度 | 部署难度 | 适用场景 |
|------|------|----------|----------|----------|
| CPU版 | 150MB | ~3 FPS | ⭐ | 开发/测试/轻量部署 |
| GPU版 | 710MB | ~26 FPS | ⭐⭐ | 生产/高性能应用 |

## 🎯 最终建议

### **开发阶段**
- 使用CPU版本快速迭代
- 体积小，编译快，易调试

### **生产部署**
- 根据硬件环境选择版本
- GPU服务器 → GPU版本
- 普通服务器 → CPU版本

### **用户分发**
- 提供在线安装器
- 自动检测硬件并下载对应版本
- 或者提供选择界面让用户选择

这样可以在性能和体积之间找到最佳平衡点！🎯