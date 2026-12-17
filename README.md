# CurveGuard AI 2.1
Predictive blind-curve collision intelligence and prevention research prototype. Use for offline analysis. Do not rely on it for driving decisions.
## Quick start for 2.1
On Windows x64, install Python 3.11 with the py launcher, extract the entire archive to a writable directory and double-click **Launch-Windows.cmd**. The first run connects to PyPI, PyTorch and GitHub for dependencies and official weights, checks the model digest and runs the tests. Later starts use the local environment. No administrator privileges are required. If Windows blocks the script, use the manual setup below. The Python 3.11 Windows x64 wheel dependency resolution succeeded in a Linux cross-platform check. Actual Windows execution and a physical webcam still require local verification.

For a webcam test, release the dashboard inputs and close other camera applications before starting **Test-Webcam.cmd**. It reads 30 frames from device 0 and writes only device status, quality counts, image dimensions and timing to reports/camera.json. For another index run .venv\Scripts\python.exe camera_check.py --index 1. CAPTURE_OK only verifies frame delivery and inference. No scene safety judgment follows.

Read [the two video benchmarks](docs/benchmarks.md) before use. The overhead test revealed complete detector failure on that view. Do not rely on this model for overhead monitoring. Review every camera angle independently.


## Windows setup
Extract the ZIP. From PowerShell in the folder containing app.py, with 64-bit Python 3.11 installed, run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python fetch_model.py
streamlit run app.py
```

If shell activation is restricted use .venv\Scripts\python.exe in place of python and run .venv\Scripts\python.exe -m streamlit run app.py. Download dependencies and weights once. The demo needs no weights. For optional NVIDIA acceleration install the matching PyTorch CUDA wheels, then choose device 0. Keep the project folder writable. No external hardware, cloud subscription or paid API is required.

## Walkthrough
1. The command centre opens on a paused synthetic crossing. Resume or restart. Inspect Predictive intelligence and choose the car in What-if simulator. Try reducing starting speed to 30%. Compare zone entry times and predicted paths. Analysis pages pause processing.
2. In System configuration choose Recording or Webcam for camera A. Leave B off unless you have a distinct second source. Apply, then Start in Live road monitoring. Webcam means the device attached to the machine running Python. Use a local installation for your laptop camera. Stop with Release inputs.
3. Pause on the desired frame. In Road geometry studio choose a unique road ID. Click vertices for the road edge, lane, blind region and shared conflict zone. Each layer supports one polyline or polygon. Undo or clear to edit. For metres mark four measured ground corners clockwise from the top left, confirm and enter dimensions. Check the bird’s-eye preview. Save, select the road for that camera in configuration, apply and restart. Only use a profile with the same fixed view and resolution.
4. Inspect Explainable alert centre and download episode CSV in Near-miss intelligence. Demo sessions count as synthetic episodes, including restarts. No risk ratings represent validated accident probabilities.
5. Edit config.yaml for session defaults including light, blur, support, loss timeout, proximity, thresholds and clustering. Restart Streamlit after edits. Use positive values, ordered gap thresholds, a step dividing one second, at least three history samples and a horizon of 5–10 seconds. Optional yolov8n.pt must be supplied locally from an official source.

## Reproduce checks
Run python -m pytest -q and python evaluate.py. For the optional real detector smoke test set BUS_IMAGE to a local copy of [bus.jpg](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg) and verify weights first. See [architecture](docs/architecture.md) and [evaluation and dataset terms](docs/evaluation.md). All processing stays local once installed. The source ZIP omits private data, model binaries and environments.


## Implementation audit and phase checks
1. Workspace inspection (including git status and uploaded files) found only a specification. No prior code, weights, recordings or tests were supplied. Preservation and regression comparisons require the original repository.
2. src/geometry/{road_mapper,perspective,calibration,conflict_zone}.py and tests/unit/test_core.py cover ordered ground rectangles, perspective, image overlays and polygon entry.
3. src/prediction/{kalman_tracker,trajectory_forecaster,intersection_detector}.py fit three timestamped models and compare sampled paths. test_core checks all three.
4. src/intelligence/{visibility_monitor,uncertainty_estimator,occlusion_analyzer}.py and config.yaml govern missing observations, quality and potential obstruction. test_core covers dark, failed, missing and blocked views.
5. src/simulation/{vehicle_simulator,scenario_engine,avoidance_analyzer}.py implement reaction delay and bounded braking. test_core checks stopping and isolation.
6. src/database/event_repository.py and src/analytics/{near_miss_analyzer,blackspot_detector,risk_heatmap}.py persist and cluster observed episodes. test_core verifies SQL and minimum sample gating.
7. src/intelligence/{risk_reasoner,explainable_risk}.py and src/advisory/speed_advisor.py report time gaps and conditional stopping estimates. test_core checks calibration gating and evidence.
8. app.py, main.py, dashboard/, src/{alerts,video,tracking,detection}, .streamlit/config.toml and requirements.txt connect eight views. tests/integration/test_ui.py exercises page navigation. tests/integration/test_video.py verifies distinct trackers with an optional bus image.
9. evaluate.py, data/scenarios/CURVEGUARD-RISK.json, tests/scenarios/test_pipeline.py and reports/synthetic.json cover labeled mathematical cases, loss, episode deduplication and forecast error. The optional video test also exercises matching against approximate fixture boxes.
10. docs/architecture.md, docs/evaluation.md, fetch_model.py and this guide document runtime checks and limits. Python 3.11 Linux CPU testing included a Streamlit health check, browser vertex entry, eight-page navigation and independent trackers on a repeated still. No Windows hardware, physical webcam or labeled field footage was available.
