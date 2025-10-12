using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.Diagnostics;

namespace DEIMv2.NET;

/// <summary>
/// Detection result for a single inference
/// </summary>
public record DetectionResult : IDisposable
{
    public Mat ResultImage { get; init; } = null!;
    public float[] Boxes { get; init; } = Array.Empty<float>();
    public float[] Scores { get; init; } = Array.Empty<float>();
    public int[] Labels { get; init; } = Array.Empty<int>();
    public double InferenceTime { get; init; }
    public int DetectionCount { get; init; }
    
    private bool _disposed = false;
    
    public void Dispose()
    {
        if (!_disposed)
        {
            ResultImage?.Dispose();
            _disposed = true;
        }
    }
}

/// <summary>
/// DEIMv2 ONNX Inference Engine for .NET 8
/// </summary>
public class DEIMv2ONNXInference : IDisposable
{
    private readonly InferenceSession _session;
    private readonly int _inputSize;
    private readonly float _threshold;
    private bool _disposed = false;

    /// <summary>
    /// Initialize the inference engine
    /// </summary>
    /// <param name="onnxPath">Path to the ONNX model file</param>
    /// <param name="threshold">Detection confidence threshold</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    /// <param name="verbose">Whether to show detailed environment information</param>
    public DEIMv2ONNXInference(string onnxPath, float threshold = 0.4f, bool useGpu = true, bool verbose = false)
    {
        _threshold = threshold;
        
        // 只有在verbose模式下才显示详细环境信息
        if (verbose)
        {
            PrintEnvironmentInfo();
        }
        
        // Create session options
        var sessionOptions = new SessionOptions();
        
        // 减少ONNX Runtime的警告输出
        sessionOptions.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
        
        if (useGpu)
        {
            try
            {
                // 尝试添加CUDA执行提供程序
                sessionOptions.AppendExecutionProvider_CUDA(0); // 指定GPU设备ID为0
                Console.WriteLine("✅ Using GPU (CUDA) acceleration");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"❌ CUDA initialization failed: {ex.Message}");
                Console.WriteLine("🔄 Falling back to CPU");
            }
        }
        else
        {
            Console.WriteLine("🖥️ Using CPU execution");
        }

        // Load the ONNX model
        _session = new InferenceSession(onnxPath, sessionOptions);
        
        // 验证GPU是否真正启用（简化版本，不运行完整推理）
        Console.WriteLine($"🔧 Session created with {(_session != null ? "success" : "failure")}");
        
        // Get input size from model metadata
        if (_session == null)
            throw new InvalidOperationException("Failed to create ONNX session");
            
        var inputMeta = _session.InputMetadata;
        if (inputMeta == null || !inputMeta.Any())
            throw new InvalidOperationException("No input metadata found");
            
        var firstInput = inputMeta.First();
        var inputShape = firstInput.Value.Dimensions;
        _inputSize = inputShape[2]; // Assuming NCHW format
        
        Console.WriteLine($"📋 Model loaded successfully. Input size: {_inputSize}x{_inputSize}");
        Console.WriteLine($"📝 Input name: {firstInput.Key}");
        Console.WriteLine($"📐 Input shape: [{string.Join(", ", inputShape)}]");
        
        // Print output information
        var outputMeta = _session.OutputMetadata;
        if (outputMeta != null && outputMeta.Any())
        {
            Console.WriteLine("📤 Output metadata:");
            foreach (var output in outputMeta)
            {
                Console.WriteLine($"  {output.Key}: {output.Value.ElementType} [{string.Join(", ", output.Value.Dimensions)}]");
            }
        }
    }

    /// <summary>
    /// Print detailed environment information for debugging
    /// </summary>
    private static void PrintEnvironmentInfo()
    {
        Console.WriteLine("🔧 Environment Information:");
        Console.WriteLine($"   .NET Version: {Environment.Version}");
        Console.WriteLine($"   OS Version: {Environment.OSVersion}");
        Console.WriteLine($"   Is 64-bit Process: {Environment.Is64BitProcess}");
        Console.WriteLine($"   ONNX Runtime Version: {typeof(InferenceSession).Assembly.GetName().Version}");
        
        // 检查CUDA相关的环境变量
        var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        var cudnnPath = Environment.GetEnvironmentVariable("CUDNN_PATH");
        
        Console.WriteLine($"   CUDA_PATH: {cudaPath ?? "Not set"}");
        Console.WriteLine($"   CUDNN_PATH: {cudnnPath ?? "Not set"}");
        
        // 尝试检查CUDA版本
        try
        {
            var processStartInfo = new ProcessStartInfo
            {
                FileName = "nvcc",
                Arguments = "--version",
                RedirectStandardOutput = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            
            using var process = Process.Start(processStartInfo);
            if (process != null)
            {
                var output = process.StandardOutput.ReadToEnd();
                if (output.Contains("release"))
                {
                    Console.WriteLine($"   NVCC Available: {output.Split('\n').FirstOrDefault(line => line.Contains("release"))?.Trim()}");
                }
            }
        }
        catch
        {
            Console.WriteLine("   NVCC: Not available in PATH");
        }
    }

    /// <summary>
    /// Resize image while maintaining aspect ratio and add padding
    /// </summary>
    private (Mat resized, double ratio, int padX, int padY) ResizeWithAspectRatio(Mat image, int size)
    {
        var originalHeight = image.Height;
        var originalWidth = image.Width;
        var ratio = Math.Min((double)size / originalWidth, (double)size / originalHeight);
        
        var newWidth = (int)(originalWidth * ratio);
        var newHeight = (int)(originalHeight * ratio);
        
        // Resize image
        var resized = new Mat();
        Cv2.Resize(image, resized, new Size(newWidth, newHeight));
        
        // Create padded image
        var padded = new Mat(size, size, MatType.CV_8UC3, Scalar.Black);
        var padX = (size - newWidth) / 2;
        var padY = (size - newHeight) / 2;
        
        var roi = new Rect(padX, padY, newWidth, newHeight);
        resized.CopyTo(padded[roi]);
        
        resized.Dispose();
        return (padded, ratio, padX, padY);
    }

    /// <summary>
    /// Convert OpenCV Mat to ONNX tensor format
    /// </summary>
    private float[] MatToTensor(Mat mat)
    {
        // Convert BGR to RGB
        var rgb = new Mat();
        Cv2.CvtColor(mat, rgb, ColorConversionCodes.BGR2RGB);
        
        var height = rgb.Height;
        var width = rgb.Width;
        var channels = rgb.Channels();
        
        var tensor = new float[channels * height * width];
        
        // Get raw data as byte array
        var rawData = new byte[height * width * channels];
        System.Runtime.InteropServices.Marshal.Copy(rgb.Data, rawData, 0, rawData.Length);
        
        // Convert from HWC to CHW and normalize
        for (int c = 0; c < channels; c++)
        {
            for (int h = 0; h < height; h++)
            {
                for (int w = 0; w < width; w++)
                {
                    var srcIndex = h * width * channels + w * channels + c;
                    var dstIndex = c * height * width + h * width + w;
                    tensor[dstIndex] = rawData[srcIndex] / 255.0f;
                }
            }
        }
        
        rgb.Dispose();
        return tensor;
    }

    /// <summary>
    /// Draw detection results on image
    /// </summary>
    /// <returns>Number of detections drawn</returns>
    private int DrawDetections(Mat image, float[] labels, float[] boxes, float[] scores, 
                              double ratio, int padX, int padY)
    {
        var numDetections = scores.Length;
        var drawnCount = 0;
        
        for (int i = 0; i < numDetections; i++)
        {
            if (scores[i] > _threshold)
            {
                // Adjust bounding box coordinates to original image space
                var x1 = Math.Max(0, (int)((boxes[i * 4] - padX) / ratio));
                var y1 = Math.Max(0, (int)((boxes[i * 4 + 1] - padY) / ratio));
                var x2 = Math.Min(image.Width, (int)((boxes[i * 4 + 2] - padX) / ratio));
                var y2 = Math.Min(image.Height, (int)((boxes[i * 4 + 3] - padY) / ratio));
                
                // Only draw if the box is valid
                if (x2 > x1 && y2 > y1)
                {
                    // Draw rectangle
                    Cv2.Rectangle(image, new Point(x1, y1), new Point(x2, y2), 
                                 Scalar.Red, 2);
                    
                    // Draw label with confidence
                    var label = $"Class {(int)labels[i]}: {scores[i]:F2}";
                    Cv2.PutText(image, label, new Point(x1, y1 - 10), 
                               HersheyFonts.HersheySimplex, 0.5, Scalar.Blue, 1);
                    
                    drawnCount++;
                }
            }
        }
        
        return drawnCount;
    }

    /// <summary>
    /// Run inference on preprocessed data
    /// </summary>
    private (float[] labels, float[] boxes, float[] scores) RunInference(float[] imageData, long[] origSize)
    {
        try
        {
            // Create input tensors
            var imageTensor = new DenseTensor<float>(imageData, new[] { 1, 3, _inputSize, _inputSize });
            var sizeTensor = new DenseTensor<long>(origSize, new[] { 1, 2 });
            
            // Create input dictionary
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("images", imageTensor),
                NamedOnnxValue.CreateFromTensor("orig_target_sizes", sizeTensor)
            };
            
            // Run inference
            using var results = _session.Run(inputs);
            
            // Extract outputs with better error handling
            var resultList = results.ToList();
            Console.WriteLine($"Number of outputs: {resultList.Count}");
            
            for (int i = 0; i < resultList.Count; i++)
            {
                var result = resultList[i];
                Console.WriteLine($"Output {i}: {result.Name}, Type: {result.ElementType}");
            }
            
            // Assuming specific output order - may need adjustment based on model
            var labels = resultList[0].AsTensor<long>().ToArray().Select(x => (float)x).ToArray();
            var boxes = resultList[1].AsTensor<float>().ToArray();
            var scores = resultList[2].AsTensor<float>().ToArray();
            
            return (labels, boxes, scores);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Inference error: {ex.Message}");
            Console.WriteLine($"Image data length: {imageData?.Length ?? 0}");
            Console.WriteLine($"Expected size: {3 * _inputSize * _inputSize}");
            Console.WriteLine($"Orig size: [{string.Join(", ", origSize)}]");
            throw;
        }
    }

    /// <summary>
    /// Process a single image and return detection results
    /// </summary>
    /// <param name="image">OpenCV Mat image</param>
    /// <returns>Detection results including annotated image, boxes, scores, labels and timing</returns>
    public DetectionResult ProcessImage(Mat image)
    {
        if (image.Empty())
            throw new ArgumentException("Input image is empty");

        var stopwatch = new Stopwatch();
        
        // Preprocess image
        var (resized, ratio, padX, padY) = ResizeWithAspectRatio(image, _inputSize);
        var imageData = MatToTensor(resized);
        var origSize = new long[] { resized.Height, resized.Width };
        
        // Run inference with timing
        stopwatch.Start();
        var (rawLabels, boxes, scores) = RunInference(imageData, origSize);
        stopwatch.Stop();
        
        var inferenceTime = stopwatch.Elapsed.TotalSeconds;
        
        // Convert labels to int array
        var labels = rawLabels.Select(x => (int)x).ToArray();
        
        // Create result image (clone original to avoid modifying input)
        var resultImage = image.Clone();
        
        // Draw detections on result image
        var detectionCount = DrawDetections(resultImage, rawLabels, boxes, scores, ratio, padX, padY);
        
        // Clean up
        resized.Dispose();
        
        return new DetectionResult
        {
            ResultImage = resultImage,
            Boxes = boxes,
            Scores = scores,
            Labels = labels,
            InferenceTime = inferenceTime,
            DetectionCount = detectionCount
        };
    }

    /// <summary>
    /// Process a single image from file path
    /// </summary>
    /// <param name="imagePath">Path to image file</param>
    /// <returns>Detection results</returns>
    public DetectionResult ProcessImageFromPath(string imagePath)
    {
        using var image = new Mat(imagePath, ImreadModes.Color);
        if (image.Empty())
            throw new FileNotFoundException($"Cannot read image file: {imagePath}");
            
        return ProcessImage(image);
    }

    /// <summary>
    /// Process a video file
    /// </summary>
    public VideoStats ProcessVideo(string videoPath, string outputPath = "result.mp4")
    {
        using var cap = new VideoCapture(videoPath);
        if (!cap.IsOpened())
            throw new FileNotFoundException($"Cannot open video file: {videoPath}");

        // Get video properties
        var fps = cap.Fps;
        var width = (int)cap.FrameWidth;
        var height = (int)cap.FrameHeight;
        var totalFrames = (int)cap.FrameCount;
        
        // Create video writer
        using var writer = new VideoWriter(outputPath, FourCC.MP4V, fps, new Size(width, height));
        
        var frameCount = 0;
        var totalInferenceTime = 0.0;
        var stopwatch = new Stopwatch();
        
        Console.WriteLine($"Processing video: {totalFrames} frames at {fps:F1} FPS");
        
        using var frame = new Mat();
        while (cap.Read(frame) && !frame.Empty())
        {
            // Convert to RGB for processing
            using var frameRgb = new Mat();
            Cv2.CvtColor(frame, frameRgb, ColorConversionCodes.BGR2RGB);
            
            // Preprocess frame
            var (resized, ratio, padX, padY) = ResizeWithAspectRatio(frameRgb, _inputSize);
            var imageData = MatToTensor(resized);
            var origSize = new long[] { resized.Height, resized.Width };
            
            // Run inference with timing
            stopwatch.Restart();
            var (labels, boxes, scores) = RunInference(imageData, origSize);
            stopwatch.Stop();
            
            var inferenceTime = stopwatch.Elapsed.TotalSeconds;
            totalInferenceTime += inferenceTime;
            
            // Draw detections on original frame
            DrawDetections(frame, labels, boxes, scores, ratio, padX, padY);
            
            // Write frame
            writer.Write(frame);
            frameCount++;
            
            if (frameCount % 10 == 0)
            {
                var avgTime = totalInferenceTime / frameCount;
                Console.WriteLine($"Processed {frameCount}/{totalFrames} frames... " +
                                $"Avg inference time: {avgTime:F4}s ({1/avgTime:F1} FPS)");
            }
            
            resized.Dispose();
        }
        
        var stats = new VideoStats
        {
            TotalFrames = frameCount,
            TotalInferenceTime = totalInferenceTime,
            AvgInferenceTime = totalInferenceTime / frameCount,
            AvgFps = frameCount / totalInferenceTime
        };
        
        Console.WriteLine($"Video processing complete. Result saved as '{outputPath}'.");
        Console.WriteLine($"Total frames: {frameCount}");
        Console.WriteLine($"Average inference time: {stats.AvgInferenceTime:F4} seconds ({stats.AvgFps:F1} FPS)");
        Console.WriteLine($"Total inference time: {totalInferenceTime:F2} seconds");
        
        return stats;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _session?.Dispose();
            _disposed = true;
        }
    }
}

/// <summary>
/// Video processing statistics
/// </summary>
public record VideoStats
{
    public int TotalFrames { get; init; }
    public double TotalInferenceTime { get; init; }
    public double AvgInferenceTime { get; init; }
    public double AvgFps { get; init; }
}