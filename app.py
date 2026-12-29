import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from core.agent import SurveillanceAnalyst
from core.alert_engine import get_alerts
from core.database import Database
from core.demo import seed_demo
from core.event_engine import EventEngine, process_detection_events
from core.exports import write_video_exports
from core.models import FrameInput, ObservationInput, TelemetryInput, ZoneInput
from core.telemetry import import_telemetry_csv
from core.yolo_analyzer import analyze_video, load_yolo_model
from core.video_processor import save_video
from core.vlm import GeminiSceneAnalyzer, resolve_gemini_settings

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="DroneGuard AI", page_icon="🛡️", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #080f18; color: #e6edf5; }
    [data-testid="stSidebar"] { background: #0c1723; border-right: 1px solid #1e3448; }
    div[data-testid="stMetric"] { background: #101e2b; border: 1px solid #1c3447; padding: 16px; border-radius: 12px; }
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

db = Database()
seed_demo(db)
_real_event_video_ids = set(db.repair_legacy_events())
_real_event_video_ids.update(db.prepare_real_event_rebuild())
_real_event_video_ids.update(db.prepare_smoothed_event_rebuild())
for _video_id in sorted(_real_event_video_ids):
    _zone = db.get_zone(_video_id)
    if _zone:
        db.smooth_track_classes(_video_id)
        process_detection_events(
            db, _video_id, zone=_zone, loiter_seconds=int(_zone["loiter_threshold_s"])
        )
counts = db.counts()
try:
    _secrets = {
        "GEMINI_API_KEY": st.secrets.get("GEMINI_API_KEY"),
        "GEMINI_MODEL": st.secrets.get("GEMINI_MODEL"),
    }
except StreamlitSecretNotFoundError:
    _secrets = {}
gemini_api_key, gemini_model = resolve_gemini_settings(_secrets)


@st.cache_resource(show_spinner="Loading YOLO11n on CPU…")
def cached_yolo_model():
    return load_yolo_model()


@st.cache_resource(show_spinner=False)
def cached_gemini_analyzer(api_key: str, model_name: str):
    return GeminiSceneAnalyzer(api_key or None, model_name)


videos = db.list_rows("videos", 100)
video_by_id = {video["id"]: video for video in videos}
context_video_id = st.session_state.get("active_video_id")
if context_video_id not in video_by_id:
    context_video_id = "demo-patrol" if "demo-patrol" in video_by_id else (videos[0]["id"] if videos else None)

st.title("🛡️ DroneGuard AI")
st.caption("DRONE SECURITY ANALYST  /  LOCAL SURVEILLANCE OPERATIONS")

with st.sidebar:
    st.subheader("System status")
    st.success("Local database connected")
    if gemini_api_key:
        st.success(f"Gemini visual analysis ready · {gemini_model}")
    else:
        st.warning(f"Gemini disabled · configure GEMINI_API_KEY · model {gemini_model}")
    if videos:
        labels = {f"{video['filename']} · {video['id'][:8]}": video["id"] for video in videos}
        selected_label = st.selectbox(
            "Evidence context", list(labels),
            index=list(labels.values()).index(context_video_id) if context_video_id in labels.values() else 0,
        )
        context_video_id = labels[selected_label]
        st.session_state.active_video_id = context_video_id
    active_video = video_by_id.get(context_video_id, {})
    mode_badge = st.empty()
    if active_video.get("source") == "demo":
        mode_badge.warning("SIMULATED DEMO")
    elif active_video.get("analysis_status") == "complete":
        mode_badge.success("REAL YOLO DETECTION")
    elif active_video.get("analysis_status") == "processing":
        mode_badge.info("REAL YOLO DETECTION · PROCESSING")
    elif active_video:
        mode_badge.info("VIDEO NOT ANALYZED")
    st.caption("OpenCV handles video frames; YOLO identifies objects. Image coordinates are not real-world locations.")
    loiter_threshold = st.slider("Gate loiter threshold (seconds)", min_value=30, max_value=300, value=60, step=10)
    st.divider()
    page = st.radio("Navigate", ["Overview", "Video & analysis", "Events & objects", "Security alerts", "Drone telemetry", "Ask analyst"])

if page == "Overview":
    cols = st.columns(6)
    for col, label, key in zip(cols, ["Videos", "Frames", "Detections", "Observations", "Events", "Alerts"],
                               ["videos", "frames", "detections", "observations", "events", "alerts"]):
        col.metric(label, counts[key])
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("Recent security events")
        events = db.list_rows("events", 8)
        if events:
            st.dataframe(pd.DataFrame(events)[["timestamp", "event_type", "object_id", "description", "severity"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("No events recorded.")
    with right:
        st.subheader("Operations snapshot")
        st.metric("Active flight mode", (db.list_rows("telemetry", 1) or [{"flight_mode": "—"}])[0]["flight_mode"])
        st.metric("Latest battery", f"{(db.list_rows('telemetry', 1) or [{'battery_pct': 0}])[0]['battery_pct']}%")
        st.caption("Detection counts are stored separately from the simulated demo scenario.")

elif page == "Video & analysis":
    st.subheader("MP4 upload · YOLO11n + Gemini Flash")
    st.caption("CPU inference · ByteTrack · sampled at one frame/second · maximum 60 sampled frames · resize max side 960 px.")
    st.caption(
        "Gemini receives at most six representative frames per video in one request. "
        "Its visual descriptions are model observations, not verified incidents."
    )
    uploaded = st.file_uploader("Upload an MP4 patrol clip (maximum 200 MB)", type=["mp4"])
    capture_start_text = st.text_input(
        "Video capture start time (ISO 8601 UTC; used to align imported telemetry)",
        value=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        help="Include seconds and a UTC offset, for example 2026-12-29T14:50:15+00:00.",
        key="capture_start_input",
    )
    capture_start_at = None
    try:
        capture_start_at = datetime.fromisoformat(capture_start_text.strip().replace("Z", "+00:00"))
        if capture_start_at.tzinfo is None:
            raise ValueError("Include a UTC offset such as Z or +00:00.")
        capture_start_at = capture_start_at.astimezone(timezone.utc)
    except ValueError as exc:
        st.error(f"Invalid capture start timestamp: {exc}")
    sample_seconds = st.number_input("Sample interval (seconds)", min_value=1, max_value=10, value=1)
    st.markdown("**Normalized gate/perimeter rectangle** — coordinates are proportions of the image, not map locations.")
    zone_cols = st.columns(4)
    zone_x1 = zone_cols[0].number_input("Left (x1)", min_value=0.0, max_value=0.99, value=0.35, step=0.01)
    zone_y1 = zone_cols[1].number_input("Top (y1)", min_value=0.0, max_value=0.99, value=0.45, step=0.01)
    zone_x2 = zone_cols[2].number_input("Right (x2)", min_value=0.01, max_value=1.0, value=0.65, step=0.01)
    zone_y2 = zone_cols[3].number_input("Bottom (y2)", min_value=0.01, max_value=1.0, value=0.95, step=0.01)
    run_analysis = st.button(
        "Upload & analyze with YOLO + Gemini" if gemini_api_key else "Upload & analyze with YOLO (Gemini disabled)",
        type="primary",
        disabled=uploaded is None or capture_start_at is None,
    )
    if uploaded and run_analysis:
        video_id = None
        try:
            if zone_x2 <= zone_x1 or zone_y2 <= zone_y1:
                raise ValueError("The zone's right and bottom coordinates must be greater than left and top.")
            uploaded.seek(0)
            video_id, path = save_video(
                uploaded, uploaded.name, db, capture_start_at=capture_start_at
            )
            st.session_state.active_video_id = video_id
            zone = ZoneInput(
                video_id=video_id, x1=zone_x1, y1=zone_y1, x2=zone_x2, y2=zone_y2,
                loiter_threshold_s=loiter_threshold,
            )
            progress_bar = st.progress(0, text="Preparing CPU video analysis…")
            model = cached_yolo_model()
            summary = analyze_video(
                video_id, path, db, model, sample_seconds=int(sample_seconds),
                max_frames=60, zone=zone, loiter_seconds=loiter_threshold,
                started_at=capture_start_at,
                scene_analyzer=cached_gemini_analyzer(gemini_api_key or "", gemini_model),
                progress=lambda done, total: progress_bar.progress(
                    min(1.0, done / max(total, 1)), text=f"Analyzed sampled frame {done} of {total}"
                ),
            )
            st.success(
                f"REAL YOLO DETECTION complete · {summary.sampled_frames} sampled frames · "
                f"{summary.detections} detections · {summary.tracked_objects} tracked IDs"
            )
            mode_badge.success("REAL YOLO DETECTION")
        except Exception as exc:
            logging.exception("Video processing failed")
            if video_id:
                db.update_video(video_id, analysis_status="failed", analysis_mode="real_yolo")
            st.error(f"Video analysis failed: {exc}")

    st.divider()
    st.subheader("Video library & analysis results")
    videos = db.list_rows("videos", 100)
    for video in videos:
        with st.expander(f"{video['filename']} · {video['source']}"):
            st.caption(
                "REAL YOLO DETECTION" if video["analysis_mode"] == "real_yolo" and video["analysis_status"] == "complete"
                else "SIMULATED DEMO" if video["source"] == "demo" else f"Analysis status: {video['analysis_status']}"
            )
            if video["source"] == "upload" and Path(video["file_path"]).is_file():
                st.video(video["file_path"])
            st.caption(video["file_path"])
            if video["source"] == "upload" and Path(video["file_path"]).is_file():
                if st.button(
                    "Analyze saved video" if video["analysis_status"] == "pending" else "Reanalyze saved video",
                    key=f"reanalyze_{video['id']}",
                ):
                    try:
                        saved_zone = db.get_zone(video["id"])
                        zone = ZoneInput(**saved_zone) if saved_zone else ZoneInput(
                            video_id=video["id"], x1=zone_x1, y1=zone_y1, x2=zone_x2, y2=zone_y2,
                            loiter_threshold_s=loiter_threshold,
                        )
                        progress_bar = st.progress(0, text="Loading cached YOLO11n model…")
                        saved_capture_start = video.get("capture_start_at")
                        if not saved_capture_start:
                            st.info("Capture time was not saved for this upload; using the UTC time above.")
                        summary = analyze_video(
                            video["id"], video["file_path"], db, cached_yolo_model(),
                            sample_seconds=int(sample_seconds), max_frames=60, zone=zone,
                            loiter_seconds=loiter_threshold,
                            started_at=(
                                datetime.fromisoformat(saved_capture_start)
                                if saved_capture_start else capture_start_at
                            ),
                            scene_analyzer=cached_gemini_analyzer(
                                gemini_api_key or "", gemini_model
                            ),
                            progress=lambda done, total: progress_bar.progress(
                                min(1.0, done / max(total, 1)), text=f"Analyzed sampled frame {done} of {total}"
                            ),
                        )
                        st.success(f"Analysis complete: {summary.detections} detections.")
                    except Exception as exc:
                        logging.exception("Re-analysis failed")
                        st.error(f"Re-analysis failed: {exc}")

            detections = db.search_detections(video_id=video["id"], limit=5000)
            events = db.get_video_events(video["id"])
            video_telemetry = db.search_telemetry(video["id"])
            exports = write_video_exports(
                db, video["id"], events=events, detections=detections, telemetry=video_telemetry
            )
            if detections:
                stable_classes = [
                    row.get("smoothed_class_name") or row["class_name"] for row in detections
                ]
                stats = pd.DataFrame({"stable_class": stable_classes}).groupby(
                    "stable_class"
                ).size().reset_index(name="detections")
                st.subheader("Detection statistics")
                st.dataframe(stats, use_container_width=True, hide_index=True)
                st.dataframe(
                    pd.DataFrame(detections)[
                        ["timestamp", "class_name", "smoothed_class_name", "confidence", "tracking_id",
                         "x1", "y1", "x2", "y2", "frame_id", "video_offset_s"]
                    ], use_container_width=True, hide_index=True,
                )
                st.download_button(
                    "Download detection CSV",
                    exports["detections"][1],
                    file_name=f"{video['id']}_detections.csv", mime="text/csv",
                    key=f"download_detections_{video['id']}",
                )
            elif video["analysis_status"] == "complete" and video["analysis_mode"] == "real_yolo":
                st.info("Analysis completed; no supported COCO objects were detected in sampled frames.")

            all_frames = db.search_frames(video["id"])
            if all_frames:
                maximum_offset = max((float(row["video_offset_s"]) for row in all_frames), default=0.0)
                filter_cols = st.columns(3)
                min_offset = filter_cols[0].number_input(
                    "From video time (s)", min_value=0.0, max_value=max(maximum_offset, 0.0),
                    value=0.0, step=1.0, key=f"frame_start_{video['id']}",
                )
                max_offset = filter_cols[1].number_input(
                    "To video time (s)", min_value=0.0, max_value=max(maximum_offset, 0.0),
                    value=maximum_offset, step=1.0, key=f"frame_end_{video['id']}",
                )
                classes = sorted({
                    item.get("smoothed_class_name") or item["class_name"] for item in detections
                })
                selected_class = filter_cols[2].selectbox(
                    "Object class", ["All classes"] + classes, key=f"frame_class_{video['id']}",
                )
                if max_offset < min_offset:
                    st.warning("The end time must be after the start time.")
                    frame_rows = []
                else:
                    frame_rows = db.search_frames(
                        video["id"], start_offset_s=min_offset, end_offset_s=max_offset,
                        object_class=None if selected_class == "All classes" else selected_class,
                    )
                st.caption(
                    f"{len(frame_rows)} indexed sampled frames in this range; zero-detection frames are included "
                    "unless an object-class filter is selected."
                )
                if frame_rows:
                    st.dataframe(pd.DataFrame(frame_rows)[[
                        "video_offset_s", "timestamp", "detection_count", "object_classes",
                        "telemetry_source", "telemetry_timestamp", "telemetry_delta_s", "telemetry_altitude_m",
                        "telemetry_speed_mps", "telemetry_battery_pct",
                    ]], use_container_width=True, hide_index=True)
                if frame_rows:
                    frame_options = {
                        f"{row['video_offset_s']:.2f}s · {row['timestamp']} · frame #{row['id']}": row
                        for row in frame_rows
                    }
                    chosen_frame = st.selectbox(
                        "Annotated frame", list(frame_options),
                        key=f"frame_select_{video['id']}",
                    )
                    frame = frame_options[chosen_frame]
                    if frame["image_path"] and Path(frame["image_path"]).is_file():
                        st.image(frame["image_path"], caption=frame["description"], use_container_width=True)
                    elif frame["simulated"]:
                        st.info(f"SIMULATED FRAME DESCRIPTION — {frame['description']}")
                    frame_detections = [item for item in detections if item["frame_id"] == frame["id"]]
                    if frame_detections:
                        st.dataframe(pd.DataFrame(frame_detections)[[
                            "class_name", "smoothed_class_name", "confidence", "tracking_id",
                            "x1", "y1", "x2", "y2",
                        ]], use_container_width=True, hide_index=True)
                    elif not frame["simulated"]:
                        st.caption("No supported objects were detected in this sampled frame.")
            elif video["source"] == "demo":
                st.info("This scenario contains simulated text descriptions, not real YOLO detections.")
            if events:
                st.subheader("Tracked-object event timeline")
                event_columns = [
                    "timestamp", "source", "event_type", "object_id", "description", "severity",
                    "first_observed_at", "last_observed_at", "duration_seconds",
                    "threshold_seconds", "evidence_frame_ids",
                ]
                event_table = pd.DataFrame(events)[event_columns]
                st.dataframe(event_table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download event CSV",
                exports["events"][1],
                file_name=f"{video['id']}_events.csv", mime="text/csv",
                key=f"download_events_{video['id']}",
                disabled=not events,
            )
            st.caption(f"Exports are regenerated from this video’s SQLite records at {exports['events'][0]}.")

            scene = db.get_scene_analysis(video["id"])
            if scene:
                st.subheader("Gemini visual scene analysis")
                if scene["status"] == "complete":
                    st.info(
                        f"MODEL OBSERVATIONS · Gemini {scene['model_name']} · "
                        "not verified incidents; these observations do not create alerts."
                    )
                    st.write(scene["scene_description"] or "No scene summary returned.")
                    scene_cols = st.columns(3)
                    for column, title, field in (
                        (scene_cols[0], "Observed objects", "observed_objects"),
                        (scene_cols[1], "Activities", "activities"),
                        (scene_cols[2], "Potential hazards", "potential_hazards"),
                    ):
                        column.markdown(f"**{title}**")
                        if scene[field]:
                            for item in scene[field]:
                                column.markdown(f"- {item}")
                        else:
                            column.caption("None reported.")
                    st.markdown("**Scene-change timeline**")
                    if scene["scene_changes"]:
                        st.dataframe(
                            pd.DataFrame({
                                "Chronological model observation": scene["scene_changes"]
                            }),
                            use_container_width=True, hide_index=True,
                        )
                    else:
                        st.caption("No scene changes were returned.")
                    if scene["uncertainties"]:
                        st.warning("Uncertainties: " + "; ".join(scene["uncertainties"]))
                    evidence_ids = scene["evidence_frame_ids"] or scene["sampled_frame_ids"]
                    frame_by_id = {
                        frame["id"]: frame for frame in db.search_frames(video["id"])
                    }
                    evidence_frames = [
                        frame_by_id[frame_id] for frame_id in evidence_ids
                        if frame_id in frame_by_id
                    ]
                    if evidence_frames:
                        if not scene["evidence_frame_ids"]:
                            st.caption(
                                "Gemini did not nominate specific evidence frames; showing sampled frames submitted for analysis."
                            )
                        evidence_options = {
                            f"Frame #{frame['id']} · {frame['video_offset_s']:.2f}s · {frame['timestamp']}": frame
                            for frame in evidence_frames
                        }
                        selected_evidence = st.selectbox(
                            "VLM evidence frame", list(evidence_options),
                            key=f"vlm_frame_{video['id']}",
                        )
                        evidence_frame = evidence_options[selected_evidence]
                        if evidence_frame["image_path"] and Path(evidence_frame["image_path"]).is_file():
                            st.image(
                                evidence_frame["image_path"],
                                caption=f"Submitted visual evidence · frame #{evidence_frame['id']}",
                                width=480,
                            )
                elif scene["status"] == "disabled":
                    st.info(scene.get("error_message") or "Gemini analysis was disabled.")
                else:
                    st.warning(scene.get("error_message") or "Gemini analysis failed.")

    st.info("Simulated demo observations remain separate from YOLO detections. No objects are inferred from OpenCV alone.")
    with st.expander("Add a simulated demo observation"):
        video_options = {f"{v['filename']} ({v['id']})": v["id"] for v in videos}
        with st.form("simulated_observation"):
            selected = st.selectbox("Video", list(video_options))
            observed_at = st.datetime_input("Observation timestamp", value=datetime.now())
            description = st.text_input("Frame description", "A person is near the main gate.")
            object_type = st.selectbox("Object", ["person", "car", "truck", "unknown"])
            object_id = st.text_input("Simulated object ID", "person-new")
            zone_text = st.text_input("Visible zone", "main gate")
            activity = st.selectbox("Activity", ["standing", "remaining", "entering", "walking", "exiting"])
            if st.form_submit_button("Store simulated observation"):
                try:
                    vid = video_options[selected]
                    frame_id = db.add_frame(FrameInput(
                        video_id=vid, timestamp=observed_at, description=description, simulated=True
                    ))
                    item = ObservationInput(
                        video_id=vid, frame_id=frame_id, timestamp=observed_at,
                        object_id=object_id, object_type=object_type, zone=zone_text, activity=activity,
                        description=description, simulated=True,
                    )
                    db.add_observation(item)
                    created = EventEngine(db, loiter_seconds=loiter_threshold).process([item])
                    st.success(f"Simulated observation stored. {len(created)} event(s) generated.")
                except Exception as exc:
                    logging.exception("Could not save simulated observation")
                    st.error(f"Could not save observation: {exc}")

elif page == "Events & objects":
    st.subheader("Event memory · selected evidence context")
    st.caption(f"Video/session: {context_video_id or 'none'}")
    query = st.text_input("Search events", placeholder="truck, gate, midnight...")
    events = db.search_events(query, video_id=context_video_id)
    st.dataframe(pd.DataFrame(events) if events else pd.DataFrame(columns=["timestamp", "event_type", "description"]),
                 use_container_width=True, hide_index=True)
    st.subheader("Object timeline")
    observation_ids = {
        item["object_id"] for item in db.list_rows("observations", 2000)
        if item["video_id"] == context_video_id
    }
    detection_ids = {
        f"{item['video_id']}:{item['tracking_id']}"
        for item in db.search_detections(video_id=context_video_id, limit=5000)
        if item["tracking_id"] is not None
    }
    ids = sorted(observation_ids | detection_ids)
    if ids:
        selected_id = st.selectbox("Object ID", ids)
        timeline = db.get_object_timeline(selected_id)
        st.dataframe(pd.DataFrame(timeline), use_container_width=True, hide_index=True)
        frames = db.get_frame_history(selected_id)
        st.caption(f"{len(frames)} related frame(s) in history")
    else:
        st.info("No observations yet.")

elif page == "Security alerts":
    st.subheader("Alert center")
    alerts = get_alerts(db)
    if context_video_id:
        video_event_ids = {row["id"] for row in db.get_video_events(context_video_id)}
        alerts = [item for item in alerts if item.get("event_id") in video_event_ids]
    if not alerts:
        st.success("No alerts.")
    for alert in alerts:
        with st.container(border=True):
            st.markdown(f"**{alert['title']}**  ·  :red[{alert['severity'].upper()}]  ·  {alert['timestamp']}")
            st.write(alert["reason"])
            st.caption(f"Evidence: {alert['evidence']}")
            supporting = db.get_alert_evidence(alert["id"])
            if supporting and supporting["image_path"] and Path(supporting["image_path"]).is_file():
                st.image(supporting["image_path"], caption="Supporting analyzed frame", width=420)

elif page == "Drone telemetry":
    st.subheader("Flight telemetry · session-aligned")
    if context_video_id:
        st.caption(
            f"Selected video: {context_video_id}. Samples are matched to frames by timestamp within 2 seconds. "
            "Simulated telemetry and imported drone CSV data are labeled separately."
        )
    telemetry = db.search_telemetry(context_video_id)
    if telemetry:
        st.dataframe(pd.DataFrame(telemetry), use_container_width=True, hide_index=True)
        chart = pd.DataFrame(telemetry).sort_values("timestamp")
        st.line_chart(chart.set_index("timestamp")[["altitude_m", "speed_mps", "battery_pct"]])
    else:
        st.info("No telemetry samples are linked to this video/session.")
    if context_video_id:
        telemetry_export = write_video_exports(
            db, context_video_id, events=db.get_video_events(context_video_id),
            detections=db.search_detections(video_id=context_video_id, limit=5000),
            telemetry=telemetry,
        )["telemetry"][1]
        st.download_button(
            "Download telemetry CSV", telemetry_export,
            file_name=f"{context_video_id}_telemetry.csv", mime="text/csv",
        )
        st.markdown("**Import actual drone telemetry**")
        telemetry_csv = st.file_uploader(
            "CSV columns: timestamp (ISO 8601 UTC), latitude, longitude, altitude_m, speed_mps, flight_mode, battery_pct",
            type=["csv"], key=f"telemetry_csv_{context_video_id}",
        )
        if telemetry_csv is not None and st.button("Import telemetry CSV", key=f"import_telemetry_{context_video_id}"):
            try:
                added, skipped = import_telemetry_csv(
                    db, telemetry_csv.getvalue().decode("utf-8-sig"), context_video_id
                )
                st.success(f"Imported {added} drone sample(s); skipped {skipped} duplicate(s).")
                st.rerun()
            except Exception as exc:
                logging.exception("Telemetry CSV import failed")
                st.error(f"Could not import telemetry CSV: {exc}")
    with st.expander("Add simulated telemetry sample"):
        with st.form("telemetry_form"):
            timestamp = st.datetime_input("Timestamp", value=datetime.now())
            latitude = st.number_input("Latitude", value=37.4220, format="%.6f")
            longitude = st.number_input("Longitude", value=-122.0840, format="%.6f")
            altitude = st.number_input("Altitude (m)", min_value=0.0, value=40.0)
            speed = st.number_input("Speed (m/s)", min_value=0.0, value=0.0)
            mode = st.selectbox("Flight mode", ["HOVER", "PATROL", "RETURN", "LAND"])
            battery = st.number_input("Battery (%)", min_value=0.0, max_value=100.0, value=85.0)
            if st.form_submit_button("Save telemetry"):
                try:
                    db.add_telemetry(TelemetryInput(
                        video_id=context_video_id, source="simulated", timestamp=timestamp,
                        latitude=latitude, longitude=longitude, altitude_m=altitude,
                        speed_mps=speed, flight_mode=mode, battery_pct=battery,
                    ))
                    st.success("Simulated telemetry saved for the selected video.")
                except Exception as exc:
                    st.error(f"Invalid telemetry: {exc}")

elif page == "Ask analyst":
    st.subheader("Ask the surveillance analyst")
    st.caption(
        "Investigation combines SQLite detections, tracking, Gemini scene observations, "
        "timestamp-matched telemetry, and rule-derived events. Gemini observations are unverified "
        "and cannot independently trigger critical alerts."
    )
    question = st.text_input("Question", placeholder="What objects appeared in the video?")
    if st.button("Ask") and question:
        st.markdown(SurveillanceAnalyst(db).answer(question, context_video_id))
    st.markdown(
        "Try: *What objects appeared in the video?* · *What unusual activity happened in the storage area?* · "
        "*Show all truck detections* · *How long was the person observed near the gate?* · "
        "*Why was alert 1 generated?*"
    )
