"""
calibration.py
Handles per-video calibration using the tube's OWN printed volume graduation marks.

No external reference object, tube diameter, or cross-sectional area needed.
Instead: click 2 known tick marks (major graduations) on the tube, tell the
script what volume each one represents, and it computes a direct
pixel-position -> volume(mL) linear mapping.

This mapping lets flow_calculator.py convert the bubble's pixel position,
frame by frame, straight into a volume reading -- so flow rate becomes
Q = dV/dt using the full trajectory, not just two crossing points.

Workflow per video:
1. Click 2 points on 2 known tick marks (numbers may or may not be legible --
   if illegible, compute the volume value yourself from total_capacity /
   num_major_divisions and pass it in)
2. Script computes: mL_per_pixel, and a linear function volume(y_pixel)
3. Saves calibration to a JSON file keyed by video filename
"""

import cv2
import json
from pathlib import Path


class PointSelector:
    """Interactive tool to click 2 points on an image and get their pixel coordinates."""

    def __init__(self, image, window_name="Select 2 points (press 'r' to reset, 'q' to confirm)"):
        self.image = image.copy()
        self.display_image = image.copy()
        self.window_name = window_name
        self.points = []

    def _click_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append((x, y))
                cv2.circle(self.display_image, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(self.display_image, str(len(self.points)), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                if len(self.points) == 2:
                    cv2.line(self.display_image, self.points[0], self.points[1], (0, 255, 0), 2)
                cv2.imshow(self.window_name, self.display_image)

    def select(self):
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._click_event)
        cv2.imshow(self.window_name, self.display_image)

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):  # reset
                self.points = []
                self.display_image = self.image.copy()
                cv2.imshow(self.window_name, self.display_image)
            elif key == ord('q'):  # confirm
                break

        cv2.destroyWindow(self.window_name)

        if len(self.points) != 2:
            raise ValueError("Exactly 2 points must be selected.")
        return self.points


def compute_volume_scale(tick1_pixel_y, tick1_volume_ml, tick2_pixel_y, tick2_volume_ml):
    """
    Given 2 tick marks' pixel y-position and known volume value at each,
    compute a linear mapping: volume_ml = slope * pixel_y + intercept

    Also returns mL-per-pixel (constant, since spacing is uniform).
    """
    if tick1_pixel_y == tick2_pixel_y:
        raise ValueError("The two tick marks cannot be at the same pixel position.")

    slope = (tick2_volume_ml - tick1_volume_ml) / (tick2_pixel_y - tick1_pixel_y)  # mL per pixel
    intercept = tick1_volume_ml - slope * tick1_pixel_y

    ml_per_pixel = abs(slope)

    return slope, intercept, ml_per_pixel


def pixel_to_volume(pixel_y, slope, intercept):
    """Convert a bubble's pixel y-position to volume (mL) using the calibrated linear map."""
    return slope * pixel_y + intercept


def select_tick_marks(image):
    """
    Interactive step: click 2 tick marks on the tube.
    Returns their (x, y) pixel coordinates.
    """
    print("\n--- Select 2 known tick marks on the tube (click tick 1, then tick 2), then press 'q' ---")
    print("Tip: pick two ticks that are far apart for better precision (e.g. top and bottom major ticks).")
    selector = PointSelector(image, "Tick marks: click tick 1, then tick 2, then press 'q'")
    p1, p2 = selector.select()
    return p1, p2


def calibrate_video(reference_frame_path, tick1_volume_ml, tick2_volume_ml,
                     video_filename, total_capacity_ml=None, save_dir="data/calibration"):
    """
    Full calibration workflow for one video, using the tube's own graduation marks.

    Args:
        reference_frame_path: path to a still frame showing the tube's tick marks
        tick1_volume_ml: known volume value (mL) at the first tick you'll click
        tick2_volume_ml: known volume value (mL) at the second tick you'll click
        video_filename: name of the source video (used for saving/labeling)
        total_capacity_ml: optional, total tube capacity for record-keeping
        save_dir: where to save the calibration JSON
    """
    image = cv2.imread(str(reference_frame_path))
    if image is None:
        raise IOError(f"Could not load reference frame: {reference_frame_path}")

    p1, p2 = select_tick_marks(image)
    tick1_pixel_y = p1[1]
    tick2_pixel_y = p2[1]

    slope, intercept, ml_per_pixel = compute_volume_scale(
        tick1_pixel_y, tick1_volume_ml, tick2_pixel_y, tick2_volume_ml
    )

    print(f"\nTick 1: pixel_y={tick1_pixel_y}, volume={tick1_volume_ml} mL")
    print(f"Tick 2: pixel_y={tick2_pixel_y}, volume={tick2_volume_ml} mL")
    print(f"mL per pixel: {ml_per_pixel:.5f}")
    print(f"Linear map: volume_ml = {slope:.5f} * pixel_y + {intercept:.5f}")

    calibration_data = {
        "video_filename": video_filename,
        "total_capacity_ml": total_capacity_ml,
        "tick1_point_px": p1,
        "tick1_volume_ml": tick1_volume_ml,
        "tick2_point_px": p2,
        "tick2_volume_ml": tick2_volume_ml,
        "slope_ml_per_px": slope,
        "intercept_ml": intercept,
        "ml_per_pixel": ml_per_pixel,
    }

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{Path(video_filename).stem}_calibration.json"

    with open(out_path, "w") as f:
        json.dump(calibration_data, f, indent=2)

    print(f"\nCalibration saved -> {out_path}")
    return calibration_data


def load_calibration(video_filename, save_dir="data/calibration"):
    """Load a previously saved calibration JSON for a given video."""
    path = Path(save_dir) / f"{Path(video_filename).stem}_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"No calibration found for {video_filename} at {path}")
    with open(path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    # Example usage for your "5000 ml fast.mp4" camera video
    reference_frame = "data/calibration/5000 ml fast_ref.jpg"
    video_filename = "5000 ml fast.mp4"

    # From your shared frame: you could read 1000 and 4000 directly off the tube.
    # If numbers aren't legible in other videos, compute these yourself:
    #   tick_volume = (tick_index_from_zero) * (total_capacity_ml / num_major_divisions)
    tick1_volume_ml = 2000.0   # <-- CHANGE: volume at the first tick you'll click
    tick2_volume_ml = 4500.0   # <-- CHANGE: volume at the second tick you'll click

    calibration_data = calibrate_video(
        reference_frame_path=reference_frame,
        tick1_volume_ml=tick1_volume_ml,
        tick2_volume_ml=tick2_volume_ml,
        video_filename=video_filename,
        total_capacity_ml=5000.0
    )

    print("\nFull calibration data:")
    print(json.dumps(calibration_data, indent=2))