"""Flask app for real-time stampede monitoring."""

from __future__ import annotations

import argparse
import base64
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, Optional, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

import importlib

try:
    import redis
except ImportError:
    redis = None


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
CRITICAL_FRAME_DIR = BASE_DIR / "logs" / "critical_frames"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CRITICAL_FRAME_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
LAST_METRICS: Dict[str, float] = {
    "crowd_count": 0.0,
    "risk_level": "NORMAL",
    "stampede_chance": 0.0,
    "csrnet_score": 0.0,
    "lstm_score": 0.0,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
CRITICAL_CHANCE_THRESHOLD = float(os.environ.get("CRITICAL_CHANCE_THRESHOLD", "0.80"))
DEFAULT_CRITICAL_LOG_FILE = BASE_DIR / "logs" / "critical_events.jsonl"
_PIPELINE_MODULES = None

LAST_SOURCE_HEALTH: Dict[str, object] = {
    "source": "0",
    "source_kind": "camera",
    "is_open": False,
    "read_ok": False,
    "status": "idle",
    "error": "stream not started",
    "updated_at_utc": datetime.utcnow().isoformat() + "Z",
}
LAST_SMS_ALERT: Dict[str, object] = {
    "enabled": False,
    "last_sent_utc": None,
    "last_error": None,
    "last_message": None,
}
_LAST_SMS_SENT_EPOCH = 0.0


class RedisStreamer:
    """Publish processed frames/events to Redis Streams for low-latency prototype workflows."""

    def __init__(self) -> None:
        self.enabled = False
        self.client = None
        self.frame_stream = os.environ.get("REDIS_FRAME_STREAM", "stampede.frames")
        self.event_stream = os.environ.get("REDIS_EVENT_STREAM", "stampede.events")

        if redis is None:
            return

        redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        try:
            self.client = redis.from_url(redis_url, socket_timeout=0.3)
            self.client.ping()
            self.enabled = True
        except Exception:
            self.client = None
            self.enabled = False

    def publish_event(self, event: Dict[str, object]) -> None:
        if not self.enabled or self.client is None:
            return
        try:
            payload = {k: str(v) for k, v in event.items() if v is not None}
            self.client.xadd(self.event_stream, payload, maxlen=10000, approximate=True)
        except Exception:
            pass

    def publish_frame(self, frame: np.ndarray, source: str, frame_index: int) -> None:
        if not self.enabled or self.client is None:
            return
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            return
        b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        try:
            self.client.xadd(
                self.frame_stream,
                {
                    "source": source,
                    "frame_index": str(frame_index),
                    "jpg_b64": b64,
                },
                maxlen=2000,
                approximate=True,
            )
        except Exception:
            pass


REDIS_STREAMER = RedisStreamer()


def _load_pipeline_modules() -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    global _PIPELINE_MODULES
    if _PIPELINE_MODULES is not None:
        return _PIPELINE_MODULES, None
    try:
        dbscan_mod = importlib.import_module("core.dbscan_cluster")
        density_mod = importlib.import_module("core.density")
        detector_mod = importlib.import_module("core.detector")
        event_mod = importlib.import_module("core.event_logger")
        lstm_mod = importlib.import_module("core.lstm_predictor")
        risk_mod = importlib.import_module("core.risk_engine")
        utils_mod = importlib.import_module("core.utils")
    except Exception as exc:
        return None, str(exc)

    _PIPELINE_MODULES = {
        "count_density_clusters": dbscan_mod.count_density_clusters,
        "compute_density_and_grid": density_mod.compute_density_and_grid,
        "run_csrnet_with_score": detector_mod.run_csrnet_with_score,
        "log_event": event_mod.log_event,
        "log_if_critical": event_mod.log_if_critical,
        "read_events": event_mod.read_events,
        "LSTMRiskPredictor": lstm_mod.LSTMRiskPredictor,
        "compute_refined_stampede_chance": risk_mod.compute_refined_stampede_chance,
        "compute_risk_level": risk_mod.compute_risk_level,
        "build_event": utils_mod.build_event,
    }
    return _PIPELINE_MODULES, None



def _update_source_health(
    source: str,
    source_kind: str,
    *,
    is_open: bool,
    read_ok: bool,
    status: str,
    error: str = "",
) -> None:
    LAST_SOURCE_HEALTH.update(
        {
            "source": str(source),
            "source_kind": source_kind,
            "is_open": bool(is_open),
            "read_ok": bool(read_ok),
            "status": status,
            "error": error,
            "updated_at_utc": datetime.utcnow().isoformat() + "Z",
        }
    )


def _send_sms_alert_if_needed(event: Dict[str, object]) -> None:
    global _LAST_SMS_SENT_EPOCH

    sms_enabled = os.environ.get("ALERT_SMS_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    LAST_SMS_ALERT["enabled"] = sms_enabled
    if not sms_enabled:
        return

    risk_level = str(event.get("risk_level", "NORMAL")).upper()
    stampede_chance = float(event.get("stampede_chance", 0.0) or 0.0)
    alert_needed = risk_level == "CRITICAL" or stampede_chance >= CRITICAL_CHANCE_THRESHOLD
    if not alert_needed:
        return

    cooldown_sec = float(os.environ.get("ALERT_SMS_COOLDOWN_SEC", "300"))
    now = time.time()
    if now - _LAST_SMS_SENT_EPOCH < cooldown_sec:
        return

    to_number = os.environ.get("ALERT_SMS_TO", "").strip()
    from_number = os.environ.get("ALERT_SMS_FROM", "").strip()
    account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    if not to_number or not from_number or not account_sid or not auth_token:
        LAST_SMS_ALERT["last_error"] = "missing ALERT_SMS_TO/ALERT_SMS_FROM/TWILIO_ACCOUNT_SID/TWILIO_AUTH_TOKEN"
        return

    body = (
        "Stampede alert: risk={risk}, chance={chance:.1f}%, crowd={crowd:.1f}, clusters={clusters}, source={source}".format(
            risk=risk_level,
            chance=stampede_chance * 100.0,
            crowd=float(event.get("crowd_count", 0.0) or 0.0),
            clusters=int(event.get("cluster_count", 0) or 0),
            source=str(event.get("source", "unknown")),
        )
    )

    endpoint = "https://api.twilio.com/2010-04-01/Accounts/{}/Messages.json".format(account_sid)
    payload = urlencode({"To": to_number, "From": from_number, "Body": body}).encode("utf-8")
    request_obj = Request(endpoint, data=payload, method="POST")
    request_obj.add_header("Content-Type", "application/x-www-form-urlencoded")

    import base64 as _base64

    credentials = _base64.b64encode("{}:{}".format(account_sid, auth_token).encode("utf-8")).decode("ascii")
    request_obj.add_header("Authorization", "Basic {}".format(credentials))

    try:
        with urlopen(request_obj, timeout=5) as response:
            status_code = getattr(response, "status", 200)
            if status_code >= 400:
                LAST_SMS_ALERT["last_error"] = "twilio http {}".format(status_code)
                return
    except Exception as exc:
        LAST_SMS_ALERT["last_error"] = str(exc)
        return

    _LAST_SMS_SENT_EPOCH = now
    LAST_SMS_ALERT["last_sent_utc"] = datetime.utcnow().isoformat() + "Z"
    LAST_SMS_ALERT["last_message"] = body
    LAST_SMS_ALERT["last_error"] = None


def _encode_status_frame(message: str) -> bytes:
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(canvas, "Stampede Monitor", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(canvas, message, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    ok, encoded = cv2.imencode(".jpg", canvas)
    if not ok:
        raise RuntimeError("Failed to encode status frame.")
    payload = encoded.tobytes()
    return b"--frame\r\n" + b"Content-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"


def _to_mjpeg_bytes(frame: np.ndarray) -> Optional[bytes]:
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return None
    payload = encoded.tobytes()
    return b"--frame\r\n" + b"Content-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"


def _resolve_source(video_source: str) -> Tuple[str, object]:
    if video_source.isdigit():
        return "camera", int(video_source)

    source_path = Path(video_source)
    if source_path.exists() and source_path.is_file():
        if source_path.suffix.lower() in IMAGE_EXTENSIONS:
            return "image", str(source_path)
        if source_path.suffix.lower() in VIDEO_EXTENSIONS:
            return "video", str(source_path)
        return "video", str(source_path)

    if video_source.startswith(("rtsp://", "http://", "https://")):
        return "stream", video_source

    return "unknown", video_source


def _fallback_crowd_count(gray_frame: np.ndarray) -> float:
    """Estimate crowd proxy count when density integration is too close to zero."""
    edges = cv2.Canny(gray_frame, 60, 140)
    edge_ratio = float(np.mean(edges > 0))
    texture = float(np.std(gray_frame))
    proxy_count = edge_ratio * 1200.0 + texture * 0.8
    return max(0.0, proxy_count)


def _save_critical_frame(frame: np.ndarray, frame_index: int) -> str:
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
    filename = "critical_{}_{}.jpg".format(timestamp, frame_index)
    output_path = CRITICAL_FRAME_DIR / filename
    cv2.imwrite(str(output_path), frame)
    return filename


class StampedePipeline:
    """Runtime orchestration class for per-frame analytics."""

    def __init__(self, source_name: str, show_heatmap: bool = True) -> None:
        self.frame_index = 0
        self.show_heatmap = show_heatmap
        self.source_name = source_name
        self.modules, self.import_error = _load_pipeline_modules()
        self.lstm_predictor = self.modules["LSTMRiskPredictor"]() if self.modules else None

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bw_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)

        if self.modules is not None and self.lstm_predictor is not None:
            density_map, csrnet_score = self.modules["run_csrnet_with_score"](bw_frame)
            grid, crowd_count, resized_density = self.modules["compute_density_and_grid"](density_map, frame.shape)

            crowd_count = max(0.0, float(crowd_count))
            if crowd_count < 1.0:
                crowd_count = _fallback_crowd_count(gray_frame)

            cluster_count = self.modules["count_density_clusters"](grid)
            max_cell_density = max(0.0, float(np.max(grid)))
            risk_level = self.modules["compute_risk_level"](max_cell_density, crowd_count, cluster_count)

            feature_vector = np.asarray([crowd_count, max_cell_density, float(cluster_count), float(csrnet_score)], dtype=np.float32)
            lstm_score = self.lstm_predictor.predict(feature_vector)
            stampede_chance = self.modules["compute_refined_stampede_chance"](
                risk_level=risk_level, csrnet_score=csrnet_score, dbscan_cluster_count=cluster_count, lstm_score=lstm_score
            )
            rendered = self._overlay(frame, resized_density)
        else:
            crowd_count = _fallback_crowd_count(gray_frame)
            cluster_count = 0
            max_cell_density = 0.0
            csrnet_score = 0.0
            lstm_score = 0.0
            stampede_chance = min(1.0, crowd_count / 600.0)
            risk_level = "CRITICAL" if stampede_chance >= CRITICAL_CHANCE_THRESHOLD else "NORMAL"
            rendered = frame.copy()

        event = (self.modules["build_event"] if self.modules else (lambda **kw: kw))(
            frame_index=self.frame_index,
            crowd_count=crowd_count,
            max_cell_density=max_cell_density,
            cluster_count=cluster_count,
            risk_level=risk_level,
        )
        event["source"] = self.source_name
        event["csrnet_score"] = float(csrnet_score)
        event["lstm_score"] = float(lstm_score)
        event["stampede_chance"] = float(stampede_chance)

        if risk_level == "CRITICAL":
            critical_file = _save_critical_frame(rendered, self.frame_index)
            event["critical_frame_file"] = critical_file
            event["critical_frame_url"] = "/critical_frames/{}".format(critical_file)

        if self.modules is not None:
            self.modules["log_event"](event)
            self.modules["log_if_critical"](event)
        REDIS_STREAMER.publish_event(event)
        REDIS_STREAMER.publish_frame(rendered, self.source_name, self.frame_index)
        _send_sms_alert_if_needed(event)

        LAST_METRICS.update(
            {
                "crowd_count": crowd_count,
                "risk_level": risk_level,
                "stampede_chance": float(stampede_chance),
                "csrnet_score": float(csrnet_score),
                "lstm_score": float(lstm_score),
                "critical_threshold": CRITICAL_CHANCE_THRESHOLD,
            }
        )

        self.frame_index += 1
        return rendered

    def _overlay(self, frame: np.ndarray, density_map: np.ndarray) -> np.ndarray:
        result = frame.copy()
        if self.show_heatmap:
            normalized = cv2.normalize(density_map, None, 0, 255, cv2.NORM_MINMAX)
            heatmap = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_JET)
            result = cv2.addWeighted(result, 0.65, heatmap, 0.35, 0)
        return result


def frame_generator(video_source: str, show_heatmap: bool = True) -> Generator[bytes, None, None]:
    source_kind, capture_source = _resolve_source(video_source)
    pipeline = StampedePipeline(source_name=str(video_source), show_heatmap=show_heatmap)
    _update_source_health(str(video_source), source_kind, is_open=False, read_ok=False, status="starting", error="")

    if source_kind == "image":
        static_frame = cv2.imread(str(capture_source))
        if static_frame is None:
            _update_source_health(str(video_source), source_kind, is_open=False, read_ok=False, status="error", error="unable to read image")
            yield _encode_status_frame("Unable to read image: {}".format(video_source))
            return
        _update_source_health(str(video_source), source_kind, is_open=True, read_ok=True, status="streaming", error="")
        while True:
            processed = pipeline.process_frame(static_frame)
            payload = _to_mjpeg_bytes(processed)
            if payload is not None:
                yield payload
            time.sleep(0.08)

    if source_kind in {"video", "camera", "stream"}:
        cap = cv2.VideoCapture(capture_source)
        if not cap.isOpened():
            _update_source_health(
                str(video_source),
                source_kind,
                is_open=False,
                read_ok=False,
                status="error",
                error="unable to open source (check path/camera/URL or network reachability)",
            )
            yield _encode_status_frame("Unable to open source: {}".format(video_source))
            return

        _update_source_health(str(video_source), source_kind, is_open=True, read_ok=False, status="opened", error="")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    if source_kind == "video":
                        _update_source_health(str(video_source), source_kind, is_open=True, read_ok=False, status="completed", error="video completed")
                        break
                    _update_source_health(
                        str(video_source),
                        source_kind,
                        is_open=True,
                        read_ok=False,
                        status="read_wait",
                        error="open but no frame read (network jitter/source offline)",
                    )
                    time.sleep(0.1)
                    continue

                _update_source_health(str(video_source), source_kind, is_open=True, read_ok=True, status="streaming", error="")
                processed = pipeline.process_frame(frame)
                payload = _to_mjpeg_bytes(processed)
                if payload is not None:
                    yield payload
        finally:
            cap.release()

        if source_kind == "video":
            while True:
                yield _encode_status_frame("Video completed: {}".format(video_source))
                time.sleep(0.8)
        return

    _update_source_health(str(video_source), source_kind, is_open=False, read_ok=False, status="error", error="unsupported source")
    yield _encode_status_frame("Unsupported source: {}".format(video_source))


_VIDEO_SOURCE = "0"
_SHOW_HEATMAP = True


@app.route("/", methods=["GET"])
def index() -> str:
    return render_template("index.html", current_source=_VIDEO_SOURCE, critical_threshold=CRITICAL_CHANCE_THRESHOLD)


@app.route("/configure_source", methods=["POST"])
def configure_source() -> Response:
    global _VIDEO_SOURCE

    source_mode = request.form.get("source_mode", "stream")
    selected_source = request.form.get("stream_url", "").strip()

    if source_mode == "camera":
        camera_index = request.form.get("camera_index", "0").strip()
        _VIDEO_SOURCE = camera_index if camera_index else "0"
        return redirect(url_for("index"))

    if source_mode == "upload":
        file_obj = request.files.get("media_file")
        if file_obj is not None and file_obj.filename:
            filename = secure_filename(file_obj.filename)
            destination = UPLOAD_DIR / filename
            file_obj.save(str(destination))
            _VIDEO_SOURCE = str(destination)
            return redirect(url_for("index"))

    if selected_source:
        _VIDEO_SOURCE = selected_source

    return redirect(url_for("index"))


@app.route("/video_feed")
def video_feed() -> Response:
    return Response(
        frame_generator(_VIDEO_SOURCE, show_heatmap=_SHOW_HEATMAP),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/metrics")
def metrics() -> Response:
    return jsonify(LAST_METRICS)


@app.route("/risk_status")
def risk_status() -> Response:
    return jsonify({"risk": LAST_METRICS.get("risk_level", "NORMAL")})


@app.route("/source_health")
def source_health() -> Response:
    return jsonify({"critical_threshold": CRITICAL_CHANCE_THRESHOLD, "source_health": LAST_SOURCE_HEALTH, "sms_alert": LAST_SMS_ALERT})


@app.route("/critical_events")
def critical_events() -> Response:
    modules, err = _load_pipeline_modules()
    if modules is None:
        return jsonify({"error": err, "events": []})
    events = modules["read_events"](DEFAULT_CRITICAL_LOG_FILE, limit=300)
    events = list(reversed(events))
    if request.args.get("format") == "html":
        return render_template("critical_events.html", events=events)
    return jsonify(events)


@app.route("/critical_frames/<path:filename>")
def critical_frame_file(filename: str) -> Response:
    return send_from_directory(str(CRITICAL_FRAME_DIR), filename)


def main(video_source: str, show_heatmap: bool) -> None:
    global _VIDEO_SOURCE, _SHOW_HEATMAP
    _VIDEO_SOURCE = video_source
    _SHOW_HEATMAP = show_heatmap
    app.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Stampede Detection and Early Warning System")
    parser.add_argument("--video", default="0", help="Video source path, camera index, or RTSP/HTTP stream URL.")
    parser.add_argument("--no-heatmap", action="store_true", help="Disable density heatmap overlay.")
    arguments = parser.parse_args()
    main(video_source=arguments.video, show_heatmap=not arguments.no_heatmap)
