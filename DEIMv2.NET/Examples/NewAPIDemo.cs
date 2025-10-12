using DEIMv2.NET;
using OpenCvSharp;

namespace Examples;

/// <summary>
/// Demo showing the new simplified API usage
/// </summary>
public class NewAPIDemo
{
    public static void RunDemo()
    {
        Console.WriteLine("🎯 DEIMv2 新API演示");
        Console.WriteLine("====================");
        
        // Model and image paths
            // Model and image paths (优先使用环境变量，可放置于项目的 models/ 和 samples/ 目录)
            string BaseDir() => Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
            var modelPath = Environment.GetEnvironmentVariable("DEIM_MODEL_PATH") 
                            ?? Path.Combine(BaseDir(), "models", "best_stg2.onnx");
            var imagePath = Environment.GetEnvironmentVariable("DEIM_IMAGE_PATH") 
                            ?? Path.Combine(BaseDir(), "samples", "sample.jpg");

            Console.WriteLine($"🔍 使用模型: {modelPath}");
            Console.WriteLine($"🖼️ 使用图片: {imagePath}");

            if (!File.Exists(modelPath))
            {
                Console.WriteLine("⚠️ 模型文件未找到，请将模型放入 models/best_stg2.onnx 或设置环境变量 DEIM_MODEL_PATH。");
                return;
            }
            if (!File.Exists(imagePath))
            {
                Console.WriteLine("⚠️ 图片文件未找到，请将图片放入 samples/sample.jpg 或设置环境变量 DEIM_IMAGE_PATH。");
                return;
            }
        
        try
        {
            // 1. 构造函数：只负责模型加载
            Console.WriteLine("📦 正在加载模型...");
            using var engine = new DEIMv2ONNXInference(modelPath, threshold: 0.5f, useGpu: true);
            
            // 2. 加载图像（可以是OpenCV Mat或其他格式）
            Console.WriteLine("🖼️ 正在加载图像...");
            using var image = new Mat(imagePath, ImreadModes.Color);
            
            // 3. 单次推理 - 简洁的API
            Console.WriteLine("🚀 开始推理...");
            using var result = engine.ProcessImage(image);
            
            // 4. 查看结果
            Console.WriteLine($"\n✅ 推理完成！");
            Console.WriteLine($"   🕒 推理时间: {result.InferenceTime:F4}s");
            Console.WriteLine($"   🎯 检测到: {result.DetectionCount} 个目标");
            Console.WriteLine($"   📈 FPS: {1/result.InferenceTime:F1}");
            
            // 5. 保存结果图像
            result.ResultImage.SaveImage("demo_result.jpg");
            Console.WriteLine($"   💾 结果保存为: demo_result.jpg");
            
            // 6. 查看详细检测信息
            Console.WriteLine($"\n📋 检测详情:");
            for (int i = 0; i < result.DetectionCount && i < result.Scores.Length; i++)
            {
                if (result.Scores[i] > 0.5f) // 只显示高置信度的检测
                {
                    var x1 = result.Boxes[i * 4];
                    var y1 = result.Boxes[i * 4 + 1];
                    var x2 = result.Boxes[i * 4 + 2];
                    var y2 = result.Boxes[i * 4 + 3];
                    
                    Console.WriteLine($"   🎯 目标 {i+1}: " +
                                    $"类别={result.Labels[i]}, " +
                                    $"置信度={result.Scores[i]:F2}, " +
                                    $"位置=[{x1:F0},{y1:F0},{x2:F0},{y2:F0}]");
                }
            }
            
            // 7. 多次推理性能测试（在主程序中控制循环）
            Console.WriteLine($"\n⚡ 性能测试 (5次推理):");
            var times = new List<double>();
            
            for (int i = 0; i < 5; i++)
            {
                using var perfResult = engine.ProcessImage(image);
                times.Add(perfResult.InferenceTime);
                Console.WriteLine($"   第{i+1}次: {perfResult.InferenceTime:F4}s ({1/perfResult.InferenceTime:F1} FPS)");
            }
            
            var avgTime = times.Average();
            Console.WriteLine($"\n📊 性能统计:");
            Console.WriteLine($"   平均时间: {avgTime:F4}s");
            Console.WriteLine($"   平均FPS: {1/avgTime:F1}");
            Console.WriteLine($"   最快: {times.Min():F4}s");
            Console.WriteLine($"   最慢: {times.Max():F4}s");
            
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ 错误: {ex.Message}");
        }
        
        Console.WriteLine($"\n🎉 演示完成！");
    }
}