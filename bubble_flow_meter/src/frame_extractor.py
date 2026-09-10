"""
frame_extractor.py
Extracts frames from bubble flow meter videos for calibration,
debugging, and (optionally) building a labeled dataset.
"""

import cv2
import os
from pathlib import Path


def get_video_info(video_path):
    """Return basic metadata about a video: fps, frame count, resolution."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def extract_frames(video_path, output_dir, every_n_frames=1, prefix="frame"):
    """
    Extract frames from a video and save them as images.

    Args:
        video_path: path to input video
        output_dir: folder to save extracted frames
        every_n_frames: save every Nth frame (1 = save all frames)
        prefix: filename prefix for saved frames
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % every_n_frames == 0:
            filename = output_dir / f"{prefix}_{saved_idx:05d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"Extracted {saved_idx} frames from {video_path.name} -> {output_dir}")
    return saved_idx


def extract_single_frame(video_path, frame_number, output_path):
    """
    Grab one specific frame from a video (useful for calibration reference frame).

    Args:
        video_path: path to input video
        frame_number: index of the frame to extract (0-based)
        output_path: where to save the extracted frame
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError(f"Could not read frame {frame_number} from {video_path}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame)
    print(f"Saved frame {frame_number} -> {output_path}")


if __name__ == "__main__":
    # Example usage — adjust paths to your setup
    sample_video = "data\\raw_videos\\camera\\5000 ml fast.mp4"

    # 1. Check video metadata first (fps matters a lot for time calc later)
    info = get_video_info(sample_video)
    print("Video info:", info)

    # 2. Pull a single reference frame (e.g., frame 0) for calibration
    extract_single_frame(
        sample_video,
        frame_number=0,
        output_path="data/calibration/5000 ml fast_ref.jpg"
    )

    # 3. Extract full frame sequence for detection dev/debugging
    extract_frames(
        sample_video,
        output_dir="data/extracted_frames/5000 ml fast_ref",
        every_n_frames=1
    )