# DroneGuard AI — Drone Security Analyst

Local-first Streamlit dashboard for analyzing sampled MP4 frames with Ultralytics YOLO11n and ByteTrack, browsing SQLite evidence, and retaining the original simulated demo.

## Run locally

Requires Python 3.11 or newer.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). The app downloads `yolo11n.pt` automatically the first time real analysis is requested; weights are cached by Ultralytics and are not part of this repository. Inference explicitly uses CPU.

## Deploy on Streamlit Community Cloud

1. Push the project source to a GitHub repository (do not include local uploads, extracted frames, SQLite files, model weights, or `.streamlit/secrets.toml`; `.gitignore` excludes them).
2. In Community Cloud, select the repository, branch, and root entrypoint `app.py`. Set the Python version to **3.11**, which matches the tested local environment.
3. In the deployment's **Advanced settings → Secrets**, add:

   ```toml
   GEMINI_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```

   The key is read from `st.secrets` and is never rendered in the UI. If no key is configured, Gemini is disabled without preventing YOLO analysis.

The root `requirements.txt` declares the app's Python dependencies, including explicit CPU-only PyTorch and TorchVision wheels for Linux, and `.streamlit/config.toml` makes the 200 MB upload limit explicit. It pins a single OpenCV distribution (`opencv-python==4.14.0.94`), matching Ultralytics' declared dependency, and constrains NumPy to the compatible 2.x series. Do not add `opencv-python-headless` alongside it: both distributions install the same `cv2` namespace and can overwrite one another. The app uses OpenCV for video/frame operations only and does not call GUI or display APIs. The YOLO weights are not committed: the first analysis must download `yolo11n.pt` from Ultralytics' model host, so it requires outbound network access and can take time; subsequent use is cached only for the current container lifetime.

**Deployment limitations:** The Community Cloud filesystem and this app's SQLite database, uploaded videos, extracted frames, and exports are ephemeral and can disappear after a reboot/redeployment. They are stored in the app's local filesystem, shared by sessions of that deployed app, and are not a durable or private per-user store. The dashboard has no authentication or per-user authorization; do not deploy it publicly with real surveillance footage or sensitive telemetry. CPU-only YOLO analysis (up to 60 frames per upload) and the 200 MB upload cap may exceed free-tier resource/time limits for large or high-resolution clips. Test with a small, representative video after deployment.

## Optional Gemini Flash visual analysis

Install dependencies from `requirements.txt`, then configure a Gemini API key using an environment variable:

```powershell
$env:GEMINI_API_KEY = "your-key"
$env:GEMINI_MODEL = "gemini-2.5-flash"
python -m streamlit run app.py
```

Alternatively, add `GEMINI_API_KEY = "your-key"` and `GEMINI_MODEL = "gemini-2.5-flash"` to `.streamlit/secrets.toml`; that file is Git-ignored. Streamlit Community Cloud supports the same values in the app's Secrets settings. The model defaults to `gemini-2.5-flash`. Never commit or display API keys.

Gemini is optional: without a key, OpenCV and YOLO analysis still completes and the dashboard records that VLM analysis was disabled. For each video, the pipeline selects at most six representative frames (favoring frames with more YOLO detections across chronological segments) and sends them together with timestamps, YOLO tracking summaries, and matching non-location telemetry context in one request. Successful responses are cached in memory. Model scene descriptions, activities, hazards, scene changes, uncertainties, and cited frames are stored separately from SQLite events and alerts. Gemini observations are explicitly unverified and cannot create critical alerts or rule-derived incidents.

## Real detection vs. simulated demo

- **REAL YOLO DETECTION**: COCO person, bicycle, car, motorcycle, bus, and truck detections from YOLO11n, with ByteTrack IDs when available.
- **SIMULATED DEMO**: text-described assignment scenario only. Simulated people/vehicles are not presented as YOLO detections.
- OpenCV reads/seeks/samples MP4 frames and draws detection overlays; OpenCV itself does not recognize objects.
- Gate/perimeter regions are normalized image rectangles. Image coordinates are not converted to real-world locations. Loiter events require both a configured zone and a tracking ID with timestamped observations.
- Real entry/exit events require observed outside/inside transitions for the same track. Per-track class smoothing uses the majority prediction while raw class and confidence remain available in detections.
- Real loiter duration uses video-relative frame offsets and records the configured threshold and supporting frame IDs. Events, alerts, and exports are scoped to a video session; legacy invalid durations are repaired on startup.
- Demo telemetry is marked `simulated`; actual telemetry can be imported from CSV with `timestamp,latitude,longitude,altitude_m,speed_mps,flight_mode,battery_pct` columns (timestamps must be ISO 8601 and include a UTC offset such as `Z`). Set the video's capture start time in ISO 8601 UTC, including seconds, before analysis so frame timestamps align with telemetry; samples are associated to indexed video frames only when their timestamps are within two seconds.

## Resource limits and persistence

Analysis defaults to one sampled frame per second and stops after 60 frames. Frames are resized to a maximum 960-pixel side before 640-pixel YOLO inference. Uploads are limited to 200 MB and written incrementally to `data/videos/`; every sampled frame, including empty frames, is indexed, with annotations in `data/frames/`; SQLite is `data/droneguard.db`. Current per-video event, detection, and telemetry CSVs are generated under `data/exports/` and are downloadable in the dashboard.

Streamlit Community Cloud provides limited CPU/RAM. First-run model weight download and inference may be slow. The runtime filesystem, uploaded media, cached weights, and SQLite records are **ephemeral and not guaranteed to persist** across restarts/redeployments on Community Cloud. Export detection CSVs from the dashboard if results need to be retained.

## Tests

Unit tests mock YOLO results, video capture, and Gemini responses; they do not download model weights or require internet access. A subprocess smoke test verifies that `cv2` and Ultralytics import together and that only one OpenCV distribution is installed. Run it from a fresh Python 3.11 environment after installing `requirements.txt` to mirror Cloud's clean dependency install:

```powershell
python -m pytest -q
```
