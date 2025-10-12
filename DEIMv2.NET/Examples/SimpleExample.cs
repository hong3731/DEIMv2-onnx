using DEIMv2.NET;
using System.IO;

namespace Examples;

public class SimpleExample
{
    public static void RunImageExample()
    {
        // Example 1: Process a single image
        ProcessImageExample();
        
        // Example 2 (optional): Process a video
        // ProcessVideoExample();
    }

    /// <summary>
    /// 获取工程根目录（Debug下：bin/Debug/... 回溯三级）
    /// </summary>
    private static string GetProjectRoot()
    {
        // AppContext.BaseDirectory 指向 build 输出目录，例如 bin/Debug/net8.0/
        var baseDir = AppContext.BaseDirectory;
        var projectRoot = Path.GetFullPath(Path.Combine(baseDir, "..", "..", ".."));
        return projectRoot;
    }

    /// <summary>
    /// 解析模型路径：优先环境变量 DEIM_MODEL_PATH，其次 ./models/best_stg2.onnx
    /// </summary>
    private static string ResolveModelPath()
    {
        var env = Environment.GetEnvironmentVariable("DEIM_MODEL_PATH");
        if (!string.IsNullOrWhiteSpace(env) && File.Exists(env))
        {
            return env;
        }
        var candidate = Path.Combine(GetProjectRoot(), "models", "best_stg2.onnx");
        return candidate;
    }

    /// <summary>
    /// 解析图片路径：优先环境变量 DEIM_IMAGE_PATH，其次 ./samples/sample.jpg
    /// </summary>
    private static string ResolveImagePath()
    {
        var env = Environment.GetEnvironmentVariable("DEIM_IMAGE_PATH");
        if (!string.IsNullOrWhiteSpace(env) && File.Exists(env))
        {
            return env;
        }
        var candidate = Path.Combine(GetProjectRoot(), "samples", "sample.jpg");
        return candidate;
    }
    
    private static void ProcessImageExample()
    {
        var modelPath = ResolveModelPath();
        var imagePath = ResolveImagePath();

        Console.WriteLine($"Model Path: {modelPath}");
        Console.WriteLine($"Image Path: {imagePath}");

        if (!File.Exists(modelPath))
        {
            Console.WriteLine("⚠️ 模型文件不存在，请放置模型到 models/best_stg2.onnx 或设置环境变量 DEIM_MODEL_PATH。");
            return;
        }
        if (!File.Exists(imagePath))
        {
            Console.WriteLine("⚠️ 图片文件不存在，请放置图片到 samples/sample.jpg 或设置环境变量 DEIM_IMAGE_PATH。");
            return;
        }
        
        try
        {
            using var engine = new DEIMv2ONNXInference(modelPath, threshold: 0.5f, useGpu: true);
            
            // Load image once
            using var image = new OpenCvSharp.Mat(imagePath, OpenCvSharp.ImreadModes.Color);
            if (image.Empty())
            {
                throw new FileNotFoundException($"Cannot read image: {imagePath}");
            }
            
            // Multiple runs for timing
            var numRuns = 5;
            var times = new List<double>();
            
            Console.WriteLine($"Running {numRuns} inference iterations...");
            
            DetectionResult? lastResult = null;
            for (int i = 0; i < numRuns; i++)
            {
                using var result = engine.ProcessImage(image);
                times.Add(result.InferenceTime);
                
                Console.WriteLine($"Run {i + 1}/{numRuns}: {result.InferenceTime:F4}s " +
                                $"({1 / result.InferenceTime:F1} FPS) - " +
                                $"{result.DetectionCount} detections");
                
                // Save the last result for output
                if (i == numRuns - 1)
                {
                    result.ResultImage.SaveImage("result_csharp.jpg");
                    lastResult = result;
                }
            }
            
            // Calculate statistics
            var avgTime = times.Average();
            var minTime = times.Min();
            var maxTime = times.Max();
            
            Console.WriteLine($"\n🎯 Results:");
            Console.WriteLine($"   Average inference time: {avgTime:F4}s");
            Console.WriteLine($"   Average FPS: {1/avgTime:F1}");
            Console.WriteLine($"   Best performance: {minTime:F4}s ({1/minTime:F1} FPS)");
            Console.WriteLine($"   Worst performance: {maxTime:F4}s ({1/maxTime:F1} FPS)");
            Console.WriteLine($"   Final detections: {lastResult?.DetectionCount ?? 0}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Error: {ex.Message}");
        }
    }
    
    private static void ProcessVideoExample()
    {
        var modelPath = ResolveModelPath();
        var videoPath = Environment.GetEnvironmentVariable("DEIM_VIDEO_PATH") 
                        ?? Path.Combine(GetProjectRoot(), "samples", "sample.mp4");

        if (!File.Exists(modelPath))
        {
            Console.WriteLine("⚠️ 模型文件不存在，跳过视频示例。");
            return;
        }
        if (!File.Exists(videoPath))
        {
            Console.WriteLine("⚠️ 视频文件不存在，跳过视频示例。");
            return;
        }

        try
        {
            using var engine = new DEIMv2ONNXInference(modelPath, threshold: 0.4f);
            
            var stats = engine.ProcessVideo(
                videoPath: videoPath,
                outputPath: "result_video.mp4"
            );
            
            Console.WriteLine($"\n🎬 Video Results:");
            Console.WriteLine($"   Total frames processed: {stats.TotalFrames}");
            Console.WriteLine($"   Average processing FPS: {stats.AvgFps:F1}");
            Console.WriteLine($"   Total processing time: {stats.TotalInferenceTime:F2}s");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Error: {ex.Message}");
        }
    }
}