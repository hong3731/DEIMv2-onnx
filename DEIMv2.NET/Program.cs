using DEIMv2.NET;

class Program
{
    static void Main(string[] args)
    {
        //  Examples.NewAPIDemo.RunDemo();
        // 检查是否运行演示
        if (Environment.GetEnvironmentVariable("RUN_DEMO") == "true" || 
            (args.Length > 0 && args[0] == "--demo"))
        {
            Examples.NewAPIDemo.RunDemo();
            return;
        }
        
        // Parse command line arguments
        var arguments = ParseArgs(args);
        
        if (arguments.ShowHelp || string.IsNullOrEmpty(arguments.OnnxPath) || string.IsNullOrEmpty(arguments.InputPath))
        {
            ShowHelp();
            return;
        }

        try
        {
            Console.WriteLine("🚀 DEIMv2 ONNX Inference for .NET 8");
            Console.WriteLine(new string('=', 50));
            
            // Initialize the inference engine
            using var engine = new DEIMv2ONNXInference(arguments.OnnxPath, arguments.Threshold, arguments.UseGpu, arguments.Verbose);
            
            // Determine if input is image or video
            var inputExtension = Path.GetExtension(arguments.InputPath).ToLowerInvariant();
            var isVideo = new[] { ".mp4", ".avi", ".mov", ".mkv", ".wmv" }.Contains(inputExtension);
            
            if (isVideo)
            {
                // Process video
                var outputPath = arguments.OutputPath ?? "result.mp4";
                var stats = engine.ProcessVideo(arguments.InputPath, outputPath);
                
                Console.WriteLine($"\n📊 Video Processing Summary:");
                Console.WriteLine($"   Total frames: {stats.TotalFrames}");
                Console.WriteLine($"   Average FPS: {stats.AvgFps:F1}");
                Console.WriteLine($"   Total time: {stats.TotalInferenceTime:F2}s");
            }
            else
            {
                // Process image with multiple runs
                var outputPath = arguments.OutputPath ?? "result.jpg";
                
                // Load image once
                using var image = new OpenCvSharp.Mat(arguments.InputPath, OpenCvSharp.ImreadModes.Color);
                if (image.Empty())
                {
                    throw new FileNotFoundException($"Cannot read image file: {arguments.InputPath}");
                }
                
                // Warm up run
                Console.WriteLine("Warming up...");
                using (var warmupResult = engine.ProcessImage(image))
                {
                    // Dispose warmup result
                }
                
                // Multiple inference runs for timing
                Console.WriteLine($"Running {arguments.Runs} inference iterations...");
                var times = new List<double>();
                OpenCvSharp.Mat? finalResultImage = null;
                DetectionResult? lastResult = null;
                
                for (int i = 0; i < arguments.Runs; i++)
                {
                    var result = engine.ProcessImage(image);
                    times.Add(result.InferenceTime);
                    
                    Console.WriteLine($"Run {i + 1}/{arguments.Runs}: {result.InferenceTime:F4}s " +
                                    $"({1 / result.InferenceTime:F1} FPS) - " +
                                    $"{result.DetectionCount} detections");
                    
                    // Keep the last result for saving
                    if (i == arguments.Runs - 1)
                    {
                        finalResultImage = result.ResultImage.Clone();
                        lastResult = result;
                    }
                    
                    result.ResultImage.Dispose(); // Clean up intermediate results
                }
                
                // Calculate and print statistics
                var avgTime = times.Average();
                var minTime = times.Min();
                var maxTime = times.Max();
                var stdDev = CalculateStandardDeviation(times);
                
                PrintTimingStats(arguments.Runs, avgTime, minTime, maxTime, stdDev);
                
                // Save final result
                if (finalResultImage != null)
                {
                    finalResultImage.SaveImage(outputPath);
                    finalResultImage.Dispose();
                    Console.WriteLine($"Image processing complete. Result saved as '{outputPath}'.");
                }
                
                // Print detection summary
                if (lastResult != null)
                {
                    Console.WriteLine($"\n📊 Detection Summary:");
                    Console.WriteLine($"   Detections found: {lastResult.DetectionCount}");
                    Console.WriteLine($"   Average inference time: {avgTime:F4}s");
                    Console.WriteLine($"   Average FPS: {1/avgTime:F1}");
                    Console.WriteLine($"   Performance range: {minTime:F4}s - {maxTime:F4}s");
                }
            }
            
            Console.WriteLine("\n✅ Processing completed successfully!");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Error: {ex.Message}");
            if (ex.InnerException != null)
            {
                Console.WriteLine($"   Inner: {ex.InnerException.Message}");
            }
            Environment.Exit(1);
        }
    }

    private static Arguments ParseArgs(string[] args)
    {
        var arguments = new Arguments();
        
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i].ToLower())
            {
                case "--onnx":
                    if (i + 1 < args.Length) arguments.OnnxPath = args[++i];
                    break;
                case "--input":
                    if (i + 1 < args.Length) arguments.InputPath = args[++i];
                    break;
                case "--output":
                    if (i + 1 < args.Length) arguments.OutputPath = args[++i];
                    break;
                case "--runs":
                    if (i + 1 < args.Length && int.TryParse(args[++i], out int runs)) 
                        arguments.Runs = runs;
                    break;
                case "--threshold":
                    if (i + 1 < args.Length && float.TryParse(args[++i], out float threshold)) 
                        arguments.Threshold = threshold;
                    break;
                case "--gpu":
                    if (i + 1 < args.Length && bool.TryParse(args[++i], out bool gpu)) 
                        arguments.UseGpu = gpu;
                    break;
                case "--verbose":
                case "-v":
                    arguments.Verbose = true;
                    break;
                case "--help":
                case "-h":
                    arguments.ShowHelp = true;
                    break;
            }
        }
        
        return arguments;
    }

    private static double CalculateStandardDeviation(IEnumerable<double> values)
    {
        var avg = values.Average();
        var sumOfSquares = values.Select(x => Math.Pow(x - avg, 2)).Sum();
        return Math.Sqrt(sumOfSquares / values.Count());
    }

    private static void PrintTimingStats(int numRuns, double avgTime, double minTime, double maxTime, double stdDev)
    {
        Console.WriteLine("\n" + new string('=', 50));
        Console.WriteLine("INFERENCE TIMING STATISTICS");
        Console.WriteLine(new string('=', 50));
        Console.WriteLine($"Number of runs: {numRuns}");
        Console.WriteLine($"Average time: {avgTime:F4}s ({1/avgTime:F1} FPS)");
        Console.WriteLine($"Min time:     {minTime:F4}s ({1/minTime:F1} FPS)");
        Console.WriteLine($"Max time:     {maxTime:F4}s ({1/maxTime:F1} FPS)");
        Console.WriteLine($"Std deviation: {stdDev:F4}s");
        Console.WriteLine(new string('=', 50));
    }

    private static void ShowHelp()
    {
        Console.WriteLine("DEIMv2 ONNX Inference for .NET 8");
        Console.WriteLine("");
        Console.WriteLine("Usage:");
        Console.WriteLine("  dotnet run -- --onnx <model.onnx> --input <input_file> [options]");
        Console.WriteLine("");
        Console.WriteLine("Required:");
        Console.WriteLine("  --onnx <path>        Path to the ONNX model file");
        Console.WriteLine("  --input <path>       Path to input image or video file");
        Console.WriteLine("");
        Console.WriteLine("Options:");
        Console.WriteLine("  --output <path>      Output file path (default: result.jpg/result.mp4)");
        Console.WriteLine("  --runs <number>      Number of inference runs for timing (default: 10)");
        Console.WriteLine("  --threshold <float>  Detection confidence threshold (default: 0.4)");
        Console.WriteLine("  --gpu <true/false>   Use GPU acceleration (default: true)");
        Console.WriteLine("  --verbose, -v        Show detailed environment information");
        Console.WriteLine("  --help, -h           Show this help message");
        Console.WriteLine("");
        Console.WriteLine("Examples:");
        Console.WriteLine("  dotnet run -- --onnx model.onnx --input image.jpg");
        Console.WriteLine("  dotnet run -- --onnx model.onnx --input video.mp4 --gpu false");
        Console.WriteLine("  dotnet run -- --onnx model.onnx --input image.jpg --runs 5 --threshold 0.5");
    }

    private class Arguments
    {
        public string? OnnxPath { get; set; }
        public string? InputPath { get; set; }
        public string? OutputPath { get; set; }
        public int Runs { get; set; } = 10;
        public float Threshold { get; set; } = 0.4f;
        public bool UseGpu { get; set; } = true;
        public bool Verbose { get; set; } = false;
        public bool ShowHelp { get; set; } = false;
    }
}