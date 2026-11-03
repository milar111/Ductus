"""
send_to_plotter.py
------------------
Push a machine_instructions.txt to the ESP32 plotter over WiFi and (optionally)
start the job, then follow its progress from the terminal.

    python3 send_to_plotter.py 192.168.1.42
    python3 send_to_plotter.py 192.168.1.42 --file out.txt --start --watch
    python3 send_to_plotter.py 192.168.1.42 --status
    python3 send_to_plotter.py 192.168.1.42 --stop

The firmware also serves a full web UI -- just browse to http://<ip>/ -- so this
script is only here for scripting and for going straight from an export to the
machine without leaving the shell.

Standard library only, to match the rest of the project.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# ^ src/ so the pipeline modules find each other, then the repo root so
#   relative data paths still resolve when run as "python3 src/x.py".
try:
    import _paths; _paths.install()
except ImportError:
    pass
import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid

DEFAULT_FILE = "machine_instructions.txt"
TIMEOUT = 30


def _url(host, path):
    host = host.rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    return host + path


def _request(host, path, data=None, content_type=None, method=None):
    req = urllib.request.Request(_url(host, path), data=data, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            body = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Plotter refused {path}: {e.code} "
                         f"{e.read().decode('utf-8', 'replace').strip()}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Cannot reach the plotter at {host}: {e.reason}\n"
                         f"Check it is powered on and on the same network "
                         f"(its IP is printed to serial at 115200 baud).")
    try:
        return json.loads(body)
    except ValueError:
        return body


def multipart(path):
    """Build a multipart/form-data body -- what the firmware's upload expects."""
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path)[0] or "text/plain"
    with open(path, "rb") as f:
        payload = f.read()
    name = path.replace("\\", "/").split("/")[-1]
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="f"; filename="{name}"\r\n'.encode(),
        f"Content-Type: {ctype}\r\n\r\n".encode(),
        payload,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def describe(path):
    """Point count and bounding box, so you see what you are about to plot."""
    xs, ys, pts = [], [], 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a = line.split(",")
            if len(a) < 3:
                continue
            xs.append(float(a[0]))
            ys.append(float(a[1]))
            pts += 1
    if not pts:
        raise SystemExit(f"{path} contains no plottable points.")
    return pts, max(xs) - min(xs), max(ys) - min(ys)


def show_status(s):
    if not isinstance(s, dict):
        print(s)
        return
    done, total = s.get("done", 0), s.get("total", 0)
    pct = (100.0 * done / total) if total else 0.0
    print(f"  {s.get('state','?'):8s} {done:6d}/{total:<6d} {pct:5.1f}%  "
          f"X{s.get('x',0):7.1f} Y{s.get('y',0):7.1f}  "
          f"pen {'DOWN' if s.get('pen') else 'up  '}  {s.get('msg','')}")


def watch(host):
    """Poll until the job finishes, stops, or errors."""
    try:
        while True:
            s = _request(host, "/status")
            show_status(s)
            if not isinstance(s, dict) or s.get("state") not in ("running", "paused"):
                return
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopping the plotter...")
        _request(host, "/stop", data=b"", method="POST")


def main():
    p = argparse.ArgumentParser(description="Send a job to the VBSM ESP32 plotter")
    p.add_argument("host", help="Plotter IP or hostname, e.g. 192.168.1.42")
    p.add_argument("--file", default=DEFAULT_FILE, help=f"default: {DEFAULT_FILE}")
    p.add_argument("--latest", action="store_true",
                   help="send the newest exports/write_*.txt (what tools/write.py just wrote)")
    p.add_argument("--start", action="store_true", help="Begin plotting after upload")
    p.add_argument("--watch", action="store_true", help="Follow progress until done")
    p.add_argument("--status", action="store_true", help="Print status and exit")
    p.add_argument("--stop", action="store_true", help="Stop the running job and exit")
    p.add_argument("--home", action="store_true", help="Home / zero the axes and exit")
    args = p.parse_args()

    if args.status:
        show_status(_request(args.host, "/status"))
        return
    if args.stop:
        _request(args.host, "/stop", data=b"", method="POST")
        print("Stopped.")
        return
    if args.home:
        _request(args.host, "/home", data=b"", method="POST")
        print("Homed.")
        return

    if args.latest:
        import glob
        here = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        found = sorted(glob.glob(_os.path.join(here, "exports", "write_*.txt")), key=_os.path.getmtime)
        if not found:
            raise SystemExit("--latest: no exports/write_*.txt yet; run tools/write.py first.")
        args.file = found[-1]

    pts, w, h = describe(args.file)
    print(f"{args.file}: {pts} points, {w:.1f} x {h:.1f} mm")

    cfg = _request(args.host, "/config")
    if isinstance(cfg, dict):
        mx, my = cfg.get("maxX", 0), cfg.get("maxY", 0)
        print(f"Plotter work area: {mx:.0f} x {my:.0f} mm")
        if w > mx or h > my:
            if cfg.get("autoFit"):
                print("  Job is larger than the work area; the plotter will "
                      "scale it down to fit.")
            else:
                print("  WARNING: job is larger than the work area and "
                      "'scale to fit' is OFF -- it will be clipped at the edges.")

    body, ctype = multipart(args.file)
    print(f"Uploading {len(body)/1024:.1f} kB to {args.host} ...")
    r = _request(args.host, "/upload", data=body, content_type=ctype, method="POST")
    print(f"  {r.get('msg', r) if isinstance(r, dict) else r}")

    if args.start:
        r = _request(args.host, "/start", data=b"", method="POST")
        print(f"  {r.get('msg', r) if isinstance(r, dict) else r}")
        if args.watch:
            watch(args.host)
    elif args.watch:
        watch(args.host)
    else:
        print(f"Open http://{args.host}/ to preview and start it, "
              f"or re-run with --start.")


if __name__ == "__main__":
    main()
