import json
import re
from collections import Counter

from core.database import Database


class SurveillanceAnalyst:
    """Deterministic incident investigator over database-backed evidence."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def investigate(self, question: str, video_id: str | None) -> str:
        if not video_id:
            return "Select a video/session first so I can investigate its stored evidence."
        scene = self.db.get_scene_analysis(video_id)
        if not scene:
            return "No Gemini scene analysis is stored for this video."
        if scene["status"] != "complete":
            return scene.get("error_message") or (
                f"Gemini scene analysis status is {scene['status']} for this video."
            )

        query_terms = {
            term for term in re.findall(r"[a-z0-9]+", question.casefold())
            if len(term) > 2 and term not in {
                "what", "when", "where", "which", "this", "that", "were", "happened",
                "activity", "activities", "unusual", "visible", "show", "tell", "about",
                "video", "scene", "area",
            }
        }
        categories = (
            ("Scene", [scene["scene_description"]] if scene["scene_description"] else []),
            ("Object observations", scene["observed_objects"]),
            ("Activities", scene["activities"]),
            ("Potential hazards", scene["potential_hazards"]),
            ("Scene changes", scene["scene_changes"]),
        )
        all_items = [(label, item) for label, items in categories for item in items]
        matched_items = [
            pair for pair in all_items
            if not query_terms or any(term in pair[1].casefold() for term in query_terms)
        ]
        if not matched_items and query_terms:
            summary = scene["scene_description"] or "No scene summary was returned."
            response = (
                f"No stored Gemini observation matches {', '.join(sorted(query_terms))}. "
                f"Overall scene summary: {summary}"
            )
        else:
            response = "\n".join(
                f"- {label}: {item}" for label, item in (matched_items or all_items)
            ) or "Gemini returned no scene descriptions."

        response = (
            "**Gemini model observations — unverified, not incident determinations**\n"
            f"Model: {scene['model_name']}\n{response}"
        )
        if scene.get("uncertainties"):
            response += "\nUncertainties: " + "; ".join(scene["uncertainties"])

        evidence_ids = scene.get("evidence_frame_ids") or []
        if not evidence_ids:
            response += "\nGemini did not nominate specific evidence frames."
            evidence_ids = scene.get("sampled_frame_ids") or []
        evidence_set = set(evidence_ids)
        if evidence_set:
            frames = [
                row for row in self.db.search_frames(video_id)
                if row["id"] in evidence_set
            ]
            detections = [
                row for row in self.db.search_detections(video_id=video_id, limit=5000)
                if row["frame_id"] in evidence_set
            ]
            response += "\n\n**Supporting database evidence**"
            if detections:
                details = []
                for row in detections[:12]:
                    stable = row.get("smoothed_class_name") or row["class_name"]
                    details.append(
                        f"frame {row['frame_id']}: {stable} (raw YOLO {row['class_name']}, "
                        f"confidence {row['confidence']:.2f}, track "
                        f"{row['tracking_id'] if row['tracking_id'] is not None else 'unavailable'})"
                    )
                response += "\nYOLO: " + "; ".join(details)
            else:
                response += "\nYOLO: no detections stored in the cited frames."
            telemetry = [
                row for row in frames if row.get("telemetry_source")
            ]
            if telemetry:
                response += "\nTelemetry:"
                for row in telemetry[:6]:
                    response += (
                        f"\n- frame {row['id']} at {row['telemetry_timestamp']} "
                        f"({row['telemetry_source']}): altitude {row['telemetry_altitude_m']}m, "
                        f"speed {row['telemetry_speed_mps']}m/s, "
                        f"mode {row['telemetry_flight_mode']}, "
                        f"battery {row['telemetry_battery_pct']}%."
                    )
            response += "\nEvidence frame IDs: " + ", ".join(map(str, sorted(evidence_set)))

        events = self.db.get_video_events(video_id)
        relevant_events = []
        for event in events:
            event_frame_ids = event.get("evidence_frame_ids") or []
            if isinstance(event_frame_ids, str):
                event_frame_ids = json.loads(event_frame_ids)
            shares_evidence = (
                event.get("frame_id") in evidence_set
                or bool(evidence_set.intersection(event_frame_ids))
            )
            text_matches = not query_terms or any(
                term in f"{event['description']} {event['event_type']} {event['evidence']}".casefold()
                for term in query_terms
            )
            if shares_evidence or text_matches:
                relevant_events.append(event)
        if relevant_events:
            response += "\n\n**Related rule-derived SQLite events (separate evidence, not VLM alerts)**"
            response += "\n" + "\n".join(
                f"- {event['timestamp']}: {event['description']} "
                f"[{event['source']}; frames {event['evidence_frame_ids']}]"
                for event in relevant_events[:8]
            )
        else:
            response += "\nNo matching rule-derived event is stored for this video."
        return response

    def answer(self, question: str, video_id: str | None = None) -> str:
        q = question.casefold()
        alert_match = re.search(r"\balert\s*#?\s*(\d+)\b", q)
        if "alert" in q or "why" in q or "generated" in q:
            if alert_match:
                evidence = self.db.get_alert_evidence(int(alert_match.group(1)))
                if not evidence:
                    return f"No stored alert with ID {alert_match.group(1)} was found."
                return (
                    f"**{evidence['title']} ({evidence['severity']})** — {evidence['reason']}\n"
                    f"Evidence: {evidence['evidence']}"
                    + (f"\nSupporting frame: {evidence['image_path']}" if evidence["image_path"] else "")
                )
            alerts = self.db.list_rows("alerts", 100)
            if video_id:
                video_events = {row["id"] for row in self.db.get_video_events(video_id)}
                alerts = [item for item in alerts if item.get("event_id") in video_events]
            if not alerts:
                return "No alerts are stored for this video." if video_id else "No alerts are stored in the database."
            answers = []
            for item in alerts[:10]:
                evidence = self.db.get_alert_evidence(item["id"])
                frame_path = evidence.get("image_path") if evidence else None
                answers.append(
                    f"**Alert #{item['id']}: {item['title']} ({item['severity']})** — {item['reason']}\n"
                    f"Evidence: {item['evidence']}"
                    + (f"\nSupporting frame: {frame_path}" if frame_path else "")
                )
            return "\n\n".join(answers)

        if "how long" in q or "duration" in q or ("person" in q and ("gate" in q or "loiter" in q)):
            loiter_events = self.db.search_events(
                video_id=video_id, source="real_yolo" if video_id else None
            )
            loiter_events = [
                event for event in loiter_events
                if event["event_type"] in {"person_loitering", "gate_loitering"}
            ]
            if not loiter_events and video_id:
                loiter_events = [
                    event for event in self.db.get_video_events(video_id)
                    if event["event_type"] in {"person_loitering", "gate_loitering"}
                ]
            if loiter_events:
                return "\n".join(f"{event['description']} Evidence: {event['evidence']}" for event in loiter_events)
            if video_id and self.db.get_zone(video_id) is None:
                return "Loiter duration cannot be determined: no gate/perimeter zone was configured for this video."
            return "No loiter event with sufficient tracked-object and timestamp evidence is stored."

        if "truck" in q or "vehicle" in q or "car" in q or "motorcycle" in q or "bus" in q or "bicycle" in q:
            class_name = next(
                (name for name in ("truck", "car", "bus", "motorcycle", "bicycle", "vehicle") if name in q),
                None,
            )
            detected = self.db.search_detections(
                class_name=None if class_name == "vehicle" else class_name,
                video_id=video_id, limit=10000, raw_class=True,
            )
            if "enter" in q or "how many" in q or "count" in q or "times" in q:
                entries = self.db.search_events(video_id=video_id)
                entries = [
                    event for event in entries
                    if event["event_type"] in {
                        "vehicle_entered_zone", "vehicle_entry", "repeated_vehicle_appearance"
                    }
                    and (class_name is None or class_name in event["description"].casefold())
                ]
                if entries:
                    return f"Stored evidence records {len(entries)} vehicle entry/zone-entry event(s):\n" + "\n".join(
                        f"- {item['timestamp']}: {item['description']}. Evidence: {item['evidence']}"
                        for item in entries
                    )
                if detected:
                    return (
                        f"{len(detected)} {class_name or 'vehicle'} detection(s) are stored, but no zone-entry "
                        "event is supported by the configured zone and tracking history."
                    )
                # Preserve responses grounded in the simulated demo event records.
                simulated = self.db.search_events(class_name or "vehicle", video_id=video_id)
                if simulated:
                    return f"Stored simulated event evidence ({len(simulated)} result(s)):\n" + "\n".join(
                        f"- {item['timestamp']}: {item['description']}. Evidence: {item['evidence']}"
                        for item in simulated[:20]
                    )
                return "No matching vehicle entry evidence is stored."
            if detected:
                return "\n".join(
                    f"- {item['timestamp']}: {item.get('smoothed_class_name') or item['class_name']} "
                    f"(raw YOLO: {item['class_name']}) confidence {item['confidence']:.3f}, "
                    f"track {item['tracking_id'] if item['tracking_id'] is not None else 'unavailable'}, "
                    f"frame {item['frame_id']}."
                    for item in detected
                )
            events = self.db.search_events(class_name or "", video_id=video_id)
            return "\n".join(
                f"- {item['timestamp']}: {item['description']} [{item['event_type']}]"
                for item in events
            ) if events else "No matching vehicle detections or events are stored."

        if "object" in q or "appeared" in q or "video" in q:
            detections = self.db.search_detections(video_id=video_id, limit=5000)
            if detections:
                counts = Counter(item.get("smoothed_class_name") or item["class_name"] for item in detections)
                summary = ", ".join(f"{kind}: {count}" for kind, count in sorted(counts.items()))
                return f"YOLO detections stored for this video: {summary}. Total detections: {len(detections)}."
            observations = self.db.list_rows("observations", 500)
            if video_id:
                observations = [item for item in observations if item["video_id"] == video_id]
            objects = sorted({f"{item['object_type']} ({item['object_id']})" for item in observations})
            if objects:
                return "SIMULATED DEMO observations: " + ", ".join(objects)
            return "No object detections or simulated observations are stored for this video."

        if "midnight" in q or "gate" in q or "loiter" in q:
            events = self.db.search_events("gate", video_id=video_id)
            if not events:
                events = self.db.search_events("loiter", video_id=video_id)
            return "\n".join(
                f"- {item['timestamp']}: {item['description']}. Evidence: {item['evidence']}"
                for item in events
            ) if events else "No gate-related events are supported by stored evidence."

        if any(term in q for term in (
            "unusual", "storage", "smoke", "fire", "collision", "gathering",
            "hazard", "scene change", "activity", "activities",
        )):
            return self.investigate(question, video_id)

        events = self.db.search_events(question, video_id=video_id)
        if events:
            return "\n".join(f"- {item['timestamp']}: {item['description']}" for item in events)
        return "I couldn't match that to stored evidence. Try asking about objects, vehicle detections, gate duration, or an alert ID."
