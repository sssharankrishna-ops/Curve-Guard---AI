# Recorded video checks

The two tests use sparse, manually estimated bounding boxes in benchmark.py. Sample sizes are too small to infer population accuracy. These are development checks on known clips. No clip has a ground-truth collision, a surveyed ground plane or a labeled blind curve.

Run each command from the project root after setup. Obtain the files from the providers under their respective terms. Videos are excluded from the ZIP. The script verifies each SHA-256 before running.

- [Intel overhead traffic](https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4) — python benchmark.py car-detection.mp4 writes reports/traffic.json. All 377 frames are processed. Every tenth frame is annotated, including empty scenes and partial cars at the edges. The default model missed every one of the 17 labeled boxes. Precision and ID consistency are undefined because there were no matched outputs.
- [Udacity highway](https://raw.githubusercontent.com/udacity/CarND-Vehicle-Detection/master/test_video.mp4) — python benchmark.py test_video.mp4 writes reports/highway.json. The moving-camera clip tests detection only for nearby vehicles at least 90 pixels wide in the original 1280-pixel view. Six frames contain two such cars each. Both were matched in each sample with stable IDs across ten sampled transitions. The dashboard motion model assumes a stationary camera, so highway forecasts and safety states should not be interpreted as road risk.

Reports use class-aware matching against tracked outputs with intersection over union at least 0.5. Each object can be used once. ID continuity checks only consecutive matched sample pairs. Timing includes first inference, video decode, tracking, overlays and logging after loading weights. It excludes dashboard refresh and varies with CPU load. Forecast MAE compares x and y to later tracked points, not surveyed positions. No field estimate for collision recall, false alarms or warning lead time is available.

### Visibility update

When no vehicle tracks are returned, the processor now checks changes between downsampled grayscale frames. During warm-up or after sufficient motion it suppresses SAFE for a configurable hold time. This helps indicate unknown motion without classifying the object. Lighting changes or camera shake can cause false warnings. Stationary or slow objects, simultaneous missed and detected vehicles, and regions outside the view remain limitations. The safeguard does not recover vehicle detections. Thresholds are motion_delta, motion_fraction and motion_hold in config.yaml.

With this update, all 13 sampled overhead frames containing vehicles were marked UNCERTAIN. This check used the same clip that motivated the change. The CPU processed about 6.8 frames/s on that run and 6.0 frames/s on the highway run. Other processes were active during timing.
