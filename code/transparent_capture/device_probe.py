"""Read-only device probe for UA-P2-01 (capture hardware confirmation).

User-runnable, no admin rights, writes nothing outside outputs/iebins-repro/device_probe/.
Enumerates on the capture machine:
  1. USB/ imaging devices via WMI (Win32_PnPEntity) - depth-camera-looking IDs flagged.
  2. Installed depth-camera SDKs (RealSense SDK 2.0, Orbbec SDK / Astra, NVIDIA ZED,
     Azure Kinect, pyrealsense2/pyorbbecsdk/pyzed python packages).
  3. OpenCV-openable cameras (first 3 indices, 5-frame grab test at 640x480).

Run:
  outputs/envs/iebins/python.exe code/transparent_capture/device_probe.py

PASS criterion for UA-P2-01 step 1: script exits 0 and device_probe.json exists with
usb_devices / sdks / opencv_cameras sections filled (empty sections are valid results).
Reply to the agent with the printed summary line.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import datetime
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = _data_root.data_workspace() / "outputs" / "iebins-repro" / "device_probe"

DEPTH_HINTS = ("depth", "d435", "d455", "d405", "realsense", "astra", "orbbec",
               "kinect", "zed", "stereo", "dpu", "tof", "l515", "sr305", "gemini", "femto")
SDK_MARKERS = {
    "realsense_sdk2": ["Intel RealSense SDK", "Intel\\\\RSSDK"],
    "orbbec_sdk": ["OrbbecSDK", "Orbbec", "OpenNI"],
    "zed_sdk": ["ZED SDK", "stereolabs"],
    "azure_kinect": ["Azure Kinect"],
    "python_pkgs": ["pyrealsense2", "pyorbbecsdk", "pyzed"],
}


def probe_usb() -> list:
    rows = []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_PnPEntity | Where-Object {$_.Name} | "
             "Select-Object -ExpandProperty Name"],
            capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return [f"WMI_FAILED: {e}"]
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        flagged = any(h in line.lower() for h in DEPTH_HINTS)
        if flagged or "camera" in line.lower() or "imaging" in line.lower():
            rows.append({"name": line, "depth_camera_hint": flagged})
    return rows


def probe_sdks() -> dict:
    result = {}
    for key, markers in SDK_MARKERS.items():
        hits = []
        if key == "python_pkgs":
            for pkg in markers:
                r = subprocess.run([sys.executable, "-c",
                                    f"import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('{pkg}') else 1)"],
                                   capture_output=True, timeout=30)
                if r.returncode == 0:
                    hits.append(pkg)
        else:
            for marker in markers:
                r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                    f"Test-Path 'C:\\Program Files\\{marker}' -or "
                                    f"(Get-ChildItem 'C:\\Program Files' -Directory -ErrorAction SilentlyContinue | "
                                    f"Where-Object {{$_.Name -like '*{marker}*'}} | Select-Object -First 1 -ExpandProperty Name)"],
                                   capture_output=True, text=True, timeout=30)
                txt = (r.stdout or "").strip()
                if txt and txt.lower() not in ("false", ""):
                    hits.append(txt.splitlines()[-1])
        result[key] = hits
    return result


def probe_opencv() -> list:
    cams = []
    try:
        import cv2  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        return [f"OPENCV_IMPORT_FAILED: {e}"]
    for idx in range(3):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        opened = cap.isOpened()
        grabbed = False
        size = None
        if opened:
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    grabbed = True
                    size = list(frame.shape[:2])
                    break
        cap.release()
        cams.append({"index": idx, "opened": opened, "grabs_frames": grabbed, "frame_hw": size})
    return cams


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "usb_devices": probe_usb(),
        "sdks": probe_sdks(),
        "opencv_cameras": probe_opencv(),
    }
    out_json = OUT_DIR / "device_probe.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    n_depth = sum(1 for d in report["usb_devices"] if isinstance(d, dict) and d.get("depth_camera_hint"))
    sdk_hits = sum(len(v) for v in report["sdks"].values())
    open_cams = [c["index"] for c in report["opencv_cameras"] if isinstance(c, dict) and c.get("grabs_frames")]
    print(f"DEVICE-PROBE-REPORT {out_json}")
    print(f"depth_hint_devices={n_depth} sdk_hits={sdk_hits} opencv_grabbing_cameras={open_cams}")
    print("UA-P2-01 step 1: reply to the agent with the DEVICE-PROBE-REPORT line and attach the json if asked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
