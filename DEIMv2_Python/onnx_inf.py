"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import cv2
import numpy as np
import onnxruntime as ort
import time


class DEIMv2ONNXInference:
    """DEIMv2 ONNX Inference Engine"""
    
    def __init__(self, onnx_path, threshold=0.4):
        """
        Initialize the inference engine
        
        Args:
            onnx_path (str): Path to the ONNX model file
            threshold (float): Detection confidence threshold
        """
        self.onnx_path = onnx_path
        self.threshold = threshold
        self.session = None
        self.input_size = None
        self._load_model()
    
    def _load_model(self):
        """Load the ONNX model"""
        self.session = ort.InferenceSession(self.onnx_path)
        self.input_size = self.session.get_inputs()[0].shape[2]
        print(f"Model loaded successfully. Input size: {self.input_size}x{self.input_size}")
        print(f"Using device: {ort.get_device()}")
    
    def _cv2_to_tensor(self, cv_image):
        """Convert OpenCV image to numpy tensor (C, H, W) format with values in [0, 1]"""
        # OpenCV uses BGR, convert to RGB
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        # Normalize to [0, 1] and convert to float32
        np_image = rgb_image.astype(np.float32) / 255.0
        # Convert from (H, W, C) to (C, H, W)
        return np_image.transpose(2, 0, 1)
    
    def _resize_with_aspect_ratio(self, image, size=None, interpolation=cv2.INTER_LINEAR):
        """Resizes an image while maintaining aspect ratio and pads it."""
        if size is None:
            size = self.input_size
            
        original_height, original_width = image.shape[:2]
        ratio = min(size / original_width, size / original_height)
        new_width = int(original_width * ratio)
        new_height = int(original_height * ratio)
        image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)

        # Create a new image with the desired size and paste the resized image onto it
        new_image = np.zeros((size, size, 3), dtype=np.uint8)
        y_offset = (size - new_height) // 2
        x_offset = (size - new_width) // 2
        new_image[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = image
        return new_image, ratio, x_offset, y_offset
    
    def _draw_detections(self, images, labels, boxes, scores, ratios, paddings):
        """Draw detection results on images"""
        result_images = []
        for i, im in enumerate(images):
            # Create a copy to avoid modifying the original
            im_copy = im.copy()
            scr = scores[i]
            lab = labels[i][scr > self.threshold]
            box = boxes[i][scr > self.threshold]
            scr = scr[scr > self.threshold]

            ratio = ratios[i]
            pad_w, pad_h = paddings[i]

            for lbl, bb in zip(lab, box):
                # Adjust bounding boxes according to the resizing and padding
                bb = [
                    int((bb[0] - pad_w) / ratio),
                    int((bb[1] - pad_h) / ratio),
                    int((bb[2] - pad_w) / ratio),
                    int((bb[3] - pad_h) / ratio),
                ]
                # Draw rectangle
                cv2.rectangle(im_copy, (bb[0], bb[1]), (bb[2], bb[3]), (0, 0, 255), 2)
                # Draw text
                cv2.putText(im_copy, str(lbl), (bb[0], bb[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            result_images.append(im_copy)
        return result_images
    
    def _inference(self, im_data, orig_size):
        """Run inference on preprocessed data"""
        output = self.session.run(
            output_names=None,
            input_feed={'images': im_data, "orig_target_sizes": orig_size}
        )
        return output
    
    def process_image(self, image_path, output_path='onnx_result.jpg', num_runs=10):
        """
        Process a single image with timing statistics
        
        Args:
            image_path (str): Path to input image
            output_path (str): Path to save result image
            num_runs (int): Number of inference runs for timing
        
        Returns:
            dict: Timing statistics
        """
        # Load image
        im_cv = cv2.imread(image_path)
        if im_cv is None:
            raise ValueError(f"Cannot read image file: {image_path}")
        
        # Preprocess
        resized_im_cv, ratio, pad_w, pad_h = self._resize_with_aspect_ratio(im_cv)
        orig_size = np.array([[resized_im_cv.shape[0], resized_im_cv.shape[1]]], dtype=np.int64)
        im_data = self._cv2_to_tensor(resized_im_cv)
        im_data = np.expand_dims(im_data, axis=0)  # Add batch dimension

        # Warm up run
        print("Warming up...")
        _ = self._inference(im_data, orig_size)

        # Multiple inference runs for accurate timing
        print(f"Running {num_runs} inference iterations...")
        times = []
        for i in range(num_runs):
            start_time = time.time()
            output = self._inference(im_data, orig_size)
            inference_time = time.time() - start_time
            times.append(inference_time)
            print(f"Run {i+1}/{num_runs}: {inference_time:.4f}s ({1/inference_time:.1f} FPS)")

        # Calculate statistics
        stats = {
            'num_runs': num_runs,
            'avg_time': np.mean(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'std_time': np.std(times),
            'times': times
        }

        # Draw results
        labels, boxes, scores = output
        result_images = self._draw_detections(
            [im_cv], labels, boxes, scores,
            [ratio], [(pad_w, pad_h)]
        )
        
        # Save result
        cv2.imwrite(output_path, result_images[0])
        
        # Print statistics
        self._print_timing_stats(stats)
        print(f"Image processing complete. Result saved as '{output_path}'.")
        
        return stats
    
    def _print_timing_stats(self, stats):
        """Print timing statistics in a formatted way"""
        print("\n" + "="*50)
        print("INFERENCE TIMING STATISTICS")
        print("="*50)
        print(f"Number of runs: {stats['num_runs']}")
        print(f"Average time: {stats['avg_time']:.4f}s ({1/stats['avg_time']:.1f} FPS)")
        print(f"Min time:     {stats['min_time']:.4f}s ({1/stats['min_time']:.1f} FPS)")
        print(f"Max time:     {stats['max_time']:.4f}s ({1/stats['max_time']:.1f} FPS)")
        print(f"Std deviation: {stats['std_time']:.4f}s")
        print("="*50)
    
    def process_video(self, video_path, output_path='onnx_result.mp4'):
        """
        Process a video file
        
        Args:
            video_path (str): Path to input video
            output_path (str): Path to save result video
        
        Returns:
            dict: Processing statistics
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Define the codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

        frame_count = 0
        total_inference_time = 0
        print("Processing video frames...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert frame to RGB for processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Preprocess frame
            resized_frame_rgb, ratio, pad_w, pad_h = self._resize_with_aspect_ratio(frame_rgb)
            orig_size = np.array([[resized_frame_rgb.shape[0], resized_frame_rgb.shape[1]]], dtype=np.int64)
            im_data = self._cv2_to_tensor(resized_frame_rgb)
            im_data = np.expand_dims(im_data, axis=0)  # Add batch dimension

            # Measure inference time
            start_time = time.time()
            output = self._inference(im_data, orig_size)
            inference_time = time.time() - start_time
            total_inference_time += inference_time

            labels, boxes, scores = output

            # Draw detections on the RGB frame
            result_images = self._draw_detections(
                [frame_rgb], labels, boxes, scores,
                [ratio], [(pad_w, pad_h)]
            )
            frame_with_detections = result_images[0]

            # Convert back to BGR for OpenCV
            frame = cv2.cvtColor(frame_with_detections, cv2.COLOR_RGB2BGR)

            # Write the frame
            out.write(frame)
            frame_count += 1

            if frame_count % 10 == 0:
                avg_inference_time = total_inference_time / frame_count
                print(f"Processed {frame_count} frames... Avg inference time: {avg_inference_time:.4f}s ({1/avg_inference_time:.1f} FPS)")

        cap.release()
        out.release()
        
        # Calculate final statistics
        if frame_count > 0:
            avg_inference_time = total_inference_time / frame_count
            stats = {
                'total_frames': frame_count,
                'total_inference_time': total_inference_time,
                'avg_inference_time': avg_inference_time,
                'avg_fps': 1 / avg_inference_time if avg_inference_time > 0 else 0
            }
            
            print(f"Video processing complete. Result saved as '{output_path}'.")
            print(f"Total frames: {frame_count}")
            print(f"Average inference time: {avg_inference_time:.4f} seconds ({stats['avg_fps']:.1f} FPS)")
            print(f"Total inference time: {total_inference_time:.2f} seconds")
            
            return stats
        else:
            raise ValueError("No frames processed")


def cv2_to_tensor(cv_image):
    """Convert OpenCV image to numpy tensor (C, H, W) format with values in [0, 1]"""
    # OpenCV uses BGR, convert to RGB
    rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    # Normalize to [0, 1] and convert to float32
    np_image = rgb_image.astype(np.float32) / 255.0
    # Convert from (H, W, C) to (C, H, W)
    return np_image.transpose(2, 0, 1)


def resize_with_aspect_ratio(image, size, interpolation=cv2.INTER_LINEAR):
    """Resizes an image while maintaining aspect ratio and pads it."""
    original_height, original_width = image.shape[:2]
    ratio = min(size / original_width, size / original_height)
    new_width = int(original_width * ratio)
    new_height = int(original_height * ratio)
    image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)

    # Create a new image with the desired size and paste the resized image onto it
    new_image = np.zeros((size, size, 3), dtype=np.uint8)
    y_offset = (size - new_height) // 2
    x_offset = (size - new_width) // 2
    new_image[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = image
    return new_image, ratio, x_offset, y_offset


def draw(images, labels, boxes, scores, ratios, paddings, thrh=0.4):
    result_images = []
    for i, im in enumerate(images):
        # Create a copy to avoid modifying the original
        im_copy = im.copy()
        scr = scores[i]
        lab = labels[i][scr > thrh]
        box = boxes[i][scr > thrh]
        scr = scr[scr > thrh]

        ratio = ratios[i]
        pad_w, pad_h = paddings[i]

        for lbl, bb in zip(lab, box):
            # Adjust bounding boxes according to the resizing and padding
            bb = [
                int((bb[0] - pad_w) / ratio),
                int((bb[1] - pad_h) / ratio),
                int((bb[2] - pad_w) / ratio),
                int((bb[3] - pad_h) / ratio),
            ]
            # Draw rectangle
            cv2.rectangle(im_copy, (bb[0], bb[1]), (bb[2], bb[3]), (0, 0, 255), 2)
            # Draw text
            cv2.putText(im_copy, str(lbl), (bb[0], bb[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        result_images.append(im_copy)
    return result_images


def process_image(sess, im_cv, size=640, num_runs=10):
    # Resize image while preserving aspect ratio
    resized_im_cv, ratio, pad_w, pad_h = resize_with_aspect_ratio(im_cv, size)
    orig_size = np.array([[resized_im_cv.shape[0], resized_im_cv.shape[1]]], dtype=np.int64)

    # Convert OpenCV image to tensor format and add batch dimension
    im_data = cv2_to_tensor(resized_im_cv)
    im_data = np.expand_dims(im_data, axis=0)  # Add batch dimension

    # Warm up run (first run might be slower due to initialization)
    print("Warming up...")
    _ = sess.run(
        output_names=None,
        input_feed={'images': im_data, "orig_target_sizes": orig_size}
    )

    # Multiple inference runs for accurate timing
    print(f"Running {num_runs} inference iterations...")
    times = []
    for i in range(num_runs):
        start_time = time.time()
        output = sess.run(
            output_names=None,
            input_feed={'images': im_data, "orig_target_sizes": orig_size}
        )
        inference_time = time.time() - start_time
        times.append(inference_time)
        print(f"Run {i+1}/{num_runs}: {inference_time:.4f}s ({1/inference_time:.1f} FPS)")

    # Calculate statistics
    avg_time = np.mean(times)
    min_time = np.min(times)
    max_time = np.max(times)
    std_time = np.std(times)

    labels, boxes, scores = output

    result_images = draw(
        [im_cv], labels, boxes, scores,
        [ratio], [(pad_w, pad_h)]
    )
    cv2.imwrite('onnx_result.jpg', result_images[0])
    
    print("\n" + "="*50)
    print("INFERENCE TIMING STATISTICS")
    print("="*50)
    print(f"Number of runs: {num_runs}")
    print(f"Average time: {avg_time:.4f}s ({1/avg_time:.1f} FPS)")
    print(f"Min time:     {min_time:.4f}s ({1/min_time:.1f} FPS)")
    print(f"Max time:     {max_time:.4f}s ({1/max_time:.1f} FPS)")
    print(f"Std deviation: {std_time:.4f}s")
    print("="*50)
    print(f"Image processing complete. Result saved as 'onnx_result.jpg'.")


def main(args):
    """Main function using the new class interface."""
    # Initialize the inference engine
    engine = DEIMv2ONNXInference(args.onnx)
    
    input_path = args.input

    try:
        # Try to open the input as an image
        im_cv = cv2.imread(input_path)
        if im_cv is not None:
            stats = engine.process_image(input_path, num_runs=args.runs)
            return stats
        else:
            raise IOError("Cannot read image file")
    except (IOError, cv2.error):
        # Not an image, process as video
        stats = engine.process_video(input_path)
        return stats


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', type=str, required=True, help='Path to the ONNX model file.')
    parser.add_argument('--input', type=str, required=True, help='Path to the input image or video file.')
    parser.add_argument('--runs', type=int, default=10, help='Number of inference runs for timing (image only, default: 10)')
    args = parser.parse_args()
    main(args)
