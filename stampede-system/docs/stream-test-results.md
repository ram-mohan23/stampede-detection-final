# Public HTTP/RTSP stream validation

Date (UTC): 2026-03-03

## Sources tested
1. HTTP MP4: `http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4`
2. HTTPS MP4: `https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4`
3. RTSP: `rtsp://wowzaec2demo.streamlock.net/vod/mp4:BigBuckBunny_115k.mov`

## OpenCV ingest check
Command used:

```bash
cd stampede-system && python3 - <<'PY'
import cv2, json, time
from datetime import datetime

sources = [
    ("HTTP MP4 (GTV sample)", "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"),
    ("HTTPS MP4 (GTV sample)", "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4"),
    ("RTSP Wowza demo", "rtsp://wowzaec2demo.streamlock.net/vod/mp4:BigBuckBunny_115k.mov"),
]

results = []
for label, url in sources:
    entry = {"label": label, "url": url, "timestamp_utc": datetime.utcnow().isoformat()+"Z"}
    t0 = time.time()
    cap = cv2.VideoCapture(url)
    entry["opened"] = bool(cap.isOpened())
    frame_ok = False
    shape = None
    if cap.isOpened():
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None:
                frame_ok = True
                shape = list(frame.shape)
                break
    cap.release()
    entry["frame_read_ok"] = frame_ok
    entry["frame_shape"] = shape
    entry["elapsed_s"] = round(time.time()-t0, 3)
    results.append(entry)

print(json.dumps(results, indent=2))
PY
```

Observed result summary:
- HTTP MP4 opened and returned frames (`720x1280x3`).
- HTTPS MP4 opened and returned frames (`720x1280x3`).
- RTSP endpoint failed in this environment with `Network is unreachable` on port `554`.

## End-to-end Flask route check with HTTP stream
Command used:

```bash
cd stampede-system && python3 app.py --video http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4 >/tmp/stampede_http.log 2>&1 & echo $! > /tmp/stampede_http.pid
# wait for server, then:
curl -s -o /tmp/http_metrics_before.json -w '%{http_code}\n' http://127.0.0.1:5000/metrics
curl -s --max-time 8 http://127.0.0.1:5000/video_feed | head -c 2048 >/tmp/http_feed_chunk.bin
curl -s -o /tmp/http_metrics_after.json -w '%{http_code}\n' http://127.0.0.1:5000/metrics
kill $(cat /tmp/stampede_http.pid)
```

Observed result summary:
- `GET /metrics` returned `200` before and after stream read.
- `/video_feed` yielded MJPEG bytes (`2048` bytes sampled).
- Metrics changed after consuming stream (`csrnet_score` and `stampede_chance` moved off zero), confirming frame processing occurred.

## End-to-end Flask route check with RTSP stream
Command used:

```bash
cd stampede-system && python3 app.py --video rtsp://wowzaec2demo.streamlock.net/vod/mp4:BigBuckBunny_115k.mov >/tmp/stampede_rtsp.log 2>&1 & echo $! > /tmp/stampede_rtsp.pid
# wait for server, then:
curl -s --max-time 8 http://127.0.0.1:5000/video_feed | head -c 2048 >/tmp/rtsp_feed_chunk.bin
curl -s -o /tmp/rtsp_metrics.json -w '%{http_code}\n' http://127.0.0.1:5000/metrics
kill $(cat /tmp/stampede_rtsp.pid)
```

Observed result summary:
- Server routes were reachable (`200`).
- RTSP upstream failed to connect (`Network is unreachable` from OpenCV/FFmpeg transport to TCP port 554).
- App still responded gracefully and emitted status-frame bytes via `/video_feed`.

## Re-test run (UTC 2026-03-03 07:41)

Additional validation was repeated with the same public URLs and produced consistent results:
- HTTP/HTTPS public MP4 endpoints opened and yielded frames via OpenCV.
- RTSP endpoint remained unreachable in this environment (port `554` network path unavailable).

Fresh UI evidence was captured during this re-test:
- HTTP stream dashboard: `browser:/tmp/codex_browser_invocations/739259cce657c985/artifacts/artifacts/http-dashboard.png`
- HTTP critical events page: `browser:/tmp/codex_browser_invocations/739259cce657c985/artifacts/artifacts/http-critical-events.png`
- RTSP fallback dashboard: `browser:/tmp/codex_browser_invocations/df7739e4e7ec9393/artifacts/artifacts/rtsp-dashboard-fallback.png`
