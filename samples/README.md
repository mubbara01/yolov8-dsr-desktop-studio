# Sample Media for YOLOv8 · DSR Studio

Ready-to-run test videos and images for trying **Upload Image / Screenshot**, **Upload Video**, and the standalone CLI engine right out of the box.

## Sample Videos (`sample_videos/`)

| File | Resolution | FPS / Duration | Size | Codec | Verified Mid-Frame Detections | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `sample_01_beverages_demo.mp4` | `960×540` | `14.6 FPS` / `10.0 s` (`146` frames) | `8.68 MB` | H.264 | `12` objects | Downscaled clip from FYP demo `01.mp4` |
| `sample_02_tabletop_demo.mp4` | `960×540` | `15.0 FPS` / `9.9 s` (`149` frames) | `9.63 MB` | H.264 | `12` objects | Downscaled clip from FYP demo `02.mp4` |

## Sample Images (`sample_images/`)

Collectively, the 4 held-out test images cover all **16 / 16** beverage classes (plus 2 crisp `1280×720` video frames):

| File | Resolution | Size | Verified Detections (`conf ≥ 0.35`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `sample_01_beverages_frame.jpg` | `1280×720` | `172.1 KB` | `13` objects (`8` classes) | Wooden desk multi-object frame from `01.mp4` |
| `sample_02_tabletop_frame.jpg` | `1280×720` | `139.2 KB` | `12` objects (`11` classes) | White-cloth tabletop frame from `02.mp4` |
| `sample_03_test_multi_a.jpg` | `640×640` | `64.7 KB` | `11` objects (`11` classes) | Held-out test split (upright + lying objects) |
| `sample_04_test_multi_b.jpg` | `640×640` | `48.1 KB` | `9` objects (`9` classes) | Held-out test split (mixed orientations) |
| `sample_05_test_mixed_c.jpg` | `640×640` | `57.3 KB` | `11` objects (`9` classes) | Held-out test split (mixed cans & bottles) |
| `sample_06_test_bottles_d.jpg` | `640×640` | `47.9 KB` | `10` objects (`8` classes) | Held-out test split (bottles & cans) |

## Quick CLI Test

```bash
cd ../desktop_app
python realtime_bottle_pose2.py --video "../samples/sample_videos/sample_02_tabletop_demo.mp4" --skip 2 --conf 0.35
```
