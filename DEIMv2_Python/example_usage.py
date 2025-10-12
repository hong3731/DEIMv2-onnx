#!/usr/bin/env python3
"""
Example usage of DEIMv2ONNXInference class
"""

from onnx_inf import DEIMv2ONNXInference
import os
from pathlib import Path

def resolve_paths():
    """Resolve model/image paths via env vars or default relative folders."""
    root = Path(__file__).resolve().parent  # DEIMv2_Python
    project_root = root.parent  # repo root
    model = os.environ.get("DEIM_MODEL_PATH") or project_root / "DEIMv2.NET" / "models" / "best_stg2.onnx"
    image = os.environ.get("DEIM_IMAGE_PATH") or project_root / "DEIMv2.NET" / "samples" / "sample.jpg"
    return Path(model), Path(image)

def main():
    # Initialize the inference engine
    model_path, image_path = resolve_paths()
    if not model_path.exists():
        print(f"⚠️ 模型文件未找到: {model_path}\n请放置文件或设置环境变量 DEIM_MODEL_PATH")
        return
    engine = DEIMv2ONNXInference(str(model_path), threshold=0.5)
    
    # Process a single image with timing statistics
    if not image_path.exists():
        print(f"⚠️ 图像文件未找到: {image_path}\n请放置文件或设置环境变量 DEIM_IMAGE_PATH")
        return
    stats = engine.process_image(
        str(image_path), 
        output_path="result.jpg", 
        num_runs=10
    )
    
    print(f"Average inference time: {stats['avg_time']:.4f}s")
    print(f"Average FPS: {1/stats['avg_time']:.1f}")
    
    # Process a video
    video_path = "path/to/your/video.mp4"
    video_stats = engine.process_video(
        video_path,
        output_path="result_video.mp4"
    )
    
    print(f"Video processing completed: {video_stats['total_frames']} frames")
    print(f"Average FPS: {video_stats['avg_fps']:.1f}")

if __name__ == "__main__":
    main()