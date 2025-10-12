# 🚀 发布指南 - 将.NET应用打包为EXE

## 📦 发布策略对比

### 1. **单文件发布（推荐生产环境）**
```bash
# 发布为单个EXE文件，包含所有依赖
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true

# 发布后的文件结构：
# - DEIMv2.NET.exe (约200MB，包含所有依赖)
# - 无需额外DLL文件
```

### 2. **框架依赖发布（体积最小）**
```bash
# 需要目标机器安装.NET 8 Runtime
dotnet publish -c Release -r win-x64 --self-contained false

# 发布后的文件结构：
# - DEIMv2.NET.exe (约5MB)
# - 各种DLL文件 (约100MB)
# - runtimes/ 文件夹
```

### 3. **自包含发布（兼容性最好）**
```bash
# 包含.NET Runtime，无需目标机器安装.NET
dotnet publish -c Release -r win-x64 --self-contained true

# 发布后的文件结构：
# - DEIMv2.NET.exe (约10MB)
# - 大量DLL文件 (约150MB)
# - runtimes/ 文件夹
```

### 4. **精简发布（优化体积）**
```bash
# 启用代码裁剪，减小体积
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishTrimmed=true -p:TrimMode=partial

# 注意：ONNX Runtime不支持完全裁剪，使用partial模式
```

## 🎯 依赖项解释

### **必需的原生库**
```
runtimes/win-x64/native/
├── onnxruntime.dll                    # ONNX推理核心 (约20MB)
├── onnxruntime_providers_cuda.dll     # CUDA GPU支持 (约100MB)
├── onnxruntime_providers_shared.dll   # 共享提供程序 (约2MB)
├── OpenCvSharpExtern.dll             # OpenCV接口 (约15MB)
└── opencv_videoio_ffmpeg4100_64.dll  # 视频处理 (约5MB)
```

### **为什么有跨平台文件？**
- NuGet包默认包含所有支持的平台
- 确保代码可以在不同操作系统上运行
- 发布时只会打包目标平台的文件

## 💡 最佳发布方案

### **生产部署推荐**
```bash
# 1. 单文件发布（最简单部署）
dotnet publish -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true

# 优点：
# ✅ 单个EXE文件，部署简单
# ✅ 无需安装.NET Runtime
# ✅ 包含所有依赖
# ❌ 文件较大 (约200MB)
```

### **开发测试推荐**
```bash
# 2. 框架依赖发布（快速迭代）
dotnet publish -c Release -r win-x64 --self-contained false

# 优点：
# ✅ 编译速度快
# ✅ 体积相对较小
# ❌ 需要目标机器安装.NET 8
```

### **企业分发推荐**
```bash
# 3. 自包含发布 + 打包工具
dotnet publish -c Release -r win-x64 --self-contained true
# 然后使用NSIS、WiX等打包为安装程序
```

## 🔧 体积优化技巧

### **移除不需要的平台支持**
```xml
<!-- 在.csproj中指定特定平台 -->
<PackageReference Include="OpenCvSharp4.runtime.win" Version="4.10.0.20240616" />
<!-- 而不是 OpenCvSharp4.runtime.ubuntu 等 -->
```

### **条件编译原生库**
```xml
<ItemGroup Condition="'$(RuntimeIdentifier)' == 'win-x64'">
  <PackageReference Include="Microsoft.ML.OnnxRuntime.Gpu" Version="1.19.2" />
</ItemGroup>
```

### **排除不需要的文件**
```xml
<PropertyGroup>
  <PublishTrimmed>true</PublishTrimmed>
  <TrimMode>partial</TrimMode>
  <!-- 移除调试信息 -->
  <DebugType>none</DebugType>
  <DebugSymbols>false</DebugSymbols>
</PropertyGroup>
```

## 📊 发布对比表

| 发布类型 | 文件数量 | 总大小 | .NET需求 | GPU支持 | 部署难度 |
|---------|---------|--------|----------|---------|----------|
| 单文件 | 1个EXE | ~200MB | 无 | ✅ | ⭐ |
| 框架依赖 | 50+文件 | ~100MB | 需要 | ✅ | ⭐⭐⭐ |
| 自包含 | 100+文件 | ~150MB | 无 | ✅ | ⭐⭐ |
| 裁剪版 | 80+文件 | ~120MB | 无 | ⚠️ | ⭐⭐⭐⭐ |

推荐用途：
- **生产部署**: 单文件发布
- **开发测试**: 框架依赖
- **企业分发**: 自包含 + 安装程序