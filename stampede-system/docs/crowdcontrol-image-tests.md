# CrowdControl image validation (relevant crowd scenes)

Date (UTC): 2026-03-03

Repository used: `https://github.com/hritvikpatel4/CrowdControl`

## Scope
Tested the app on CrowdControl `images/` assets with dense crowd content and did **not** use the previous green-field upload sample.

Images tested:
- `/workspace/CrowdControl/images/1023.jpg`
- `/workspace/CrowdControl/images/1008.jpg`
- `/workspace/CrowdControl/images/1029.jpg`

## Command used
```bash
cd /workspace/stampede-detection/stampede-system && python3 - <<'PY'
import subprocess, time, json, urllib.request, pathlib, signal

images=["1023.jpg","1008.jpg","1029.jpg"]
base=pathlib.Path('/workspace/CrowdControl/images')
outdir=pathlib.Path('/workspace/stampede-detection/stampede-system/test-artifacts')
outdir.mkdir(exist_ok=True)

def wait_ready(timeout=25):
    t=time.time()
    while time.time()-t<timeout:
        try:
            with urllib.request.urlopen('http://127.0.0.1:5000/metrics', timeout=1.2) as r:
                if r.status==200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False

def fetch_json(url):
    with urllib.request.urlopen(url, timeout=4) as r:
        return json.loads(r.read().decode('utf-8'))

def capture_frame(url, max_read=4000000):
    req=urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=8) as r:
        data=b''
        while len(data)<max_read:
            chunk=r.read(4096)
            if not chunk:
                break
            data+=chunk
            a=data.find(b'\xff\xd8')
            b=data.find(b'\xff\xd9', a+2 if a!=-1 else 0)
            if a!=-1 and b!=-1:
                return data[a:b+2]
    return b''

results=[]
for name in images:
    src=str(base/name)
    logf=open(outdir/f'{name}.log','wb')
    p=subprocess.Popen(['python3','app.py','--video',src], stdout=logf, stderr=subprocess.STDOUT)
    try:
        if not wait_ready():
            results.append({'image':name,'error':'server_not_ready'})
            continue
        jpg=capture_frame('http://127.0.0.1:5000/video_feed')
        if jpg:
            (outdir/f'processed_{name}').write_bytes(jpg)
        m=fetch_json('http://127.0.0.1:5000/metrics')
        h=fetch_json('http://127.0.0.1:5000/source_health')
        results.append({'image':name,'metrics':m,'source_health':h,'frame_saved':bool(jpg)})
    finally:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        logf.close()

(outdir/'crowdcontrol_test_results.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
PY
```

## Results
- `1023.jpg`: `crowd_count=479.01`, `stampede_chance=0.7983`, source health `image/streaming/open/read_ok=true`.
- `1008.jpg`: `crowd_count=470.36`, `stampede_chance=0.7839`, source health `image/streaming/open/read_ok=true`.
- `1029.jpg`: `crowd_count=473.28`, `stampede_chance=0.7888`, source health `image/streaming/open/read_ok=true`.

Raw JSON artifact:
- `stampede-system/test-artifacts/crowdcontrol_test_results.json`

Processed frame captures:
- `stampede-system/test-artifacts/processed_1023.jpg`
- `stampede-system/test-artifacts/processed_1008.jpg`
- `stampede-system/test-artifacts/processed_1029.jpg`
