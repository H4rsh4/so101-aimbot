"""Record the game screen and the cameras alongside a bench run, for review.

One ffmpeg process per stream writes ``<run_dir>/video/<name>.mkv``. Every
frame is stamped with the wall clock at the moment ffmpeg receives it
(``-use_wallclock_as_timestamps``, kept through ``-copyts``), and the run's
``meta.json`` stores the wall clock of the logs' ``t_s = 0``, so
:mod:`so101_aimbot.eval.trial_review` can put every frame on the logs' time
axis. Each stream also has its own transport delay (USB, Wi-Fi, the game's
render); the review measures it from the arm's moves.

The screen comes from the Desktop Duplication API on the GPU (ffmpeg
``ddagrab``) straight into NVENC, so it costs the pipeline, which captures
the canvas through GDI, almost nothing. The C920's MJPEG is copied as it
arrives and re-encoded after the round. ffmpeg runs below normal priority in
its own process group, so the arm's control loop keeps the CPU and Ctrl+C
reaches only the bench.

``pixi run trial-check`` lists the capture devices, records a few seconds of
every configured stream and saves a still of each.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from so101_aimbot.config import REPO_ROOT, load_config

CHECK_DIR = REPO_ROOT / "outputs" / "trial_check"


# --------------------------------------------------------------------- tools


def find_tool(name: str) -> str:
    """ffmpeg/ffprobe from the pixi environment (conda-forge opencv brings it), else PATH."""
    env = Path(sys.executable).parent
    for folder in (env / "Library" / "bin", env, env / "bin"):
        for candidate in (folder / f"{name}.exe", folder / name):
            if candidate.is_file():
                return str(candidate)
    found = shutil.which(name)
    if found is None:
        raise FileNotFoundError(f"{name} not found in the pixi environment or on PATH")
    return found


def list_video_devices(ffmpeg: str) -> list[str]:
    """DirectShow video devices, in the order OpenCV's CAP_DSHOW indexes them."""
    if sys.platform != "win32":
        return []
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True, text=True, errors="replace",
    )
    return parse_dshow_devices(proc.stderr)


def parse_dshow_devices(text: str) -> list[str]:
    return re.findall(r'"([^"]+)" \(video\)', text)


def encoder_works(ffmpeg: str, encoder: str) -> bool:
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
         "-c:v", encoder, "-f", "null", "-"],
        capture_output=True,
    )
    return proc.returncode == 0


def encoder_args(encoder: str, quality: int, fps: float) -> list[str]:
    """H.264 settings for review footage: no B-frames, so packets come in display order."""
    gop = str(max(1, int(round(2 * fps))))
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", str(quality),
                "-bf", "0", "-g", gop]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality), "-bf", "0", "-g", gop,
            "-pix_fmt", "yuv420p"]


# --------------------------------------------------------------------- clock


def wall_clock_offset() -> float:
    """``time.time() - time.perf_counter()``, to a few microseconds.

    ``time.time()`` on Windows ticks only every 1-16 ms, so it reads the
    precise system clock instead and keeps the tightest of a few samples.
    """
    precise = _precise_unix_time()
    best: tuple[float, float] | None = None
    for _ in range(7):
        before = time.perf_counter()
        wall = precise()
        after = time.perf_counter()
        if best is None or after - before < best[0]:
            best = (after - before, wall - 0.5 * (before + after))
    assert best is not None
    return best[1]


def _precise_unix_time():  # type: ignore[no-untyped-def]
    if sys.platform != "win32":
        return time.time
    get = ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime
    filetime = ctypes.c_uint64()

    def read() -> float:
        get(ctypes.byref(filetime))
        return filetime.value / 1e7 - 11644473600.0  # 100 ns ticks since 1601

    return read


# --------------------------------------------------------------------- exposure


def set_exposure(devices: list[str], device: str, value: float | str) -> bool:
    """Set a UVC camera's exposure (log2 s) or put it back to ``"auto"``.

    UVC cameras keep the setting after OpenCV lets go, so ffmpeg sees it.
    """
    import cv2

    if device not in devices:
        return False
    cap = cv2.VideoCapture(devices.index(device), cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            return False
        if value == "auto":
            return bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1))
        return bool(cap.set(cv2.CAP_PROP_EXPOSURE, float(value)))
    finally:
        cap.release()


# --------------------------------------------------------------------- streams


@dataclass
class StreamSpec:
    name: str
    kind: str  # "screen" or "camera"
    device: str | None = None
    input: dict[str, Any] = field(default_factory=dict)
    fps: float = 30.0
    exposure: float | None = None
    output_idx: int = 0
    # Screen only: NVENC takes ddagrab's D3D11 frames as they are when the
    # display is on the NVIDIA GPU. On another GPU (the laptop panel is on the
    # AMD iGPU) they must be copied to memory first: set gpu_frames: false.
    gpu_frames: bool = True

    @property
    def copies(self) -> bool:
        """MJPEG is stored as it arrives and re-encoded after the round."""
        return str(self.input.get("vcodec", "")).lower() == "mjpeg"


def specs_from_config(config: dict[str, Any]) -> list[StreamSpec]:
    specs: list[StreamSpec] = []
    screen = config.get("screen") or {}
    if screen.get("enabled", True):
        specs.append(StreamSpec(
            name="screen", kind="screen", fps=float(screen.get("fps", 60)),
            output_idx=int(screen.get("output_idx", 0)),
            gpu_frames=bool(screen.get("gpu_frames", True)),
        ))
    for name, cam in (config.get("cameras") or {}).items():
        if not cam or not cam.get("enabled", True):
            continue
        inp = dict(cam.get("input") or {})
        specs.append(StreamSpec(
            name=str(name), kind="camera", device=str(cam["device"]), input=inp,
            fps=float(inp.get("framerate", 30)), exposure=cam.get("exposure"),
        ))
    return specs


def capture_command(
    ffmpeg: str, spec: StreamSpec, path: Path, *, encoder: str, quality: int,
    progress: Path | None = None,
) -> list[str]:
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-loglevel", "warning"]
    if progress is not None:  # frame counts every half second, for ensure_running
        cmd += ["-progress", str(progress), "-stats_period", "0.5"]
    cmd += ["-use_wallclock_as_timestamps", "1"]
    if spec.kind == "screen":
        source = f"ddagrab=output_idx={spec.output_idx}:framerate={spec.fps:g}:draw_mouse=0"
        cmd += ["-f", "lavfi", "-i", source]
        codec = encoder_args(encoder, quality, spec.fps)
        if encoder != "h264_nvenc" or not spec.gpu_frames:
            # NVENC takes the D3D11 frames as they are, on its own GPU only.
            codec = ["-vf", "hwdownload,format=bgra", *codec]
    else:
        cmd += ["-f", "dshow", "-rtbufsize", "512M"]
        for key, value in spec.input.items():
            cmd += [f"-{key}", str(value)]
        cmd += ["-i", f"video={spec.device}"]
        codec = ["-c:v", "copy"] if spec.copies else encoder_args(encoder, quality, spec.fps)
    return [*cmd, "-map", "0:v:0", "-an", *codec, "-copyts", "-fps_mode", "passthrough",
            "-f", "matroska", "-y", str(path)]


def frame_times(ffprobe: str, path: Path) -> list[float]:
    """Wall-clock time of every frame, in display order (no B-frames, so packet order)."""
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    times = []
    for line in proc.stdout.splitlines():
        head = line.split(",")[0].strip()
        if head and head != "N/A":
            times.append(float(head))
    return sorted(times)


def stream_stats(times: list[float], nominal_fps: float) -> dict[str, Any]:
    if len(times) < 2:
        return {"frames": len(times), "fps": 0.0}
    gaps = [b - a for a, b in zip(times, times[1:])]
    span = times[-1] - times[0]
    expected = 1.0 / nominal_fps
    return {
        "frames": len(times),
        "first_unix_s": times[0],
        "last_unix_s": times[-1],
        "seconds": round(span, 3),
        "fps": round((len(times) - 1) / span, 2) if span > 0 else 0.0,
        "max_gap_ms": round(1e3 * max(gaps), 1),
        "long_gaps": sum(g > 2.5 * expected for g in gaps),
    }


# --------------------------------------------------------------------- capture


class TrialCapture:
    """Start, check and stop one ffmpeg recorder per stream."""

    def __init__(self, out_dir: Path, config: dict[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_config("recording")
        self.out_dir = Path(out_dir)
        self.ffmpeg = find_tool("ffmpeg")
        self.ffprobe = find_tool("ffprobe")
        self.specs = specs_from_config(self.config)
        wanted = str(self.config.get("encoder", "h264_nvenc"))
        self.encoder = wanted if encoder_works(self.ffmpeg, wanted) else "libx264"
        self.quality = int(self.config.get("quality", 23))
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self.logs: dict[str, Any] = {}
        self.exposure_set: list[str] = []
        self.devices: list[str] = []
        self.started_unix_s: float | None = None
        self.summary: dict[str, Any] = {}

    def path(self, spec: StreamSpec, *, raw: bool = False) -> Path:
        return self.out_dir / (f"{spec.name}_mjpeg.mkv" if raw else f"{spec.name}.mkv")

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cameras = [s for s in self.specs if s.kind == "camera"]
        if cameras:
            self.devices = list_video_devices(self.ffmpeg)
            missing = [s.device for s in cameras if s.device not in self.devices]
            if missing:
                raise RuntimeError(
                    f"Camera(s) not found: {missing}. DirectShow sees {self.devices}. "
                    "Fix configs/recording.yaml or set enabled: false."
                )
        if self.encoder != self.config.get("encoder", "h264_nvenc"):
            print(f"[capture] {self.config.get('encoder')} unavailable; encoding with {self.encoder}")
        for spec in cameras:
            if spec.exposure is not None and set_exposure(self.devices, spec.device or "", spec.exposure):
                self.exposure_set.append(spec.device or "")
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NEW_PROCESS_GROUP
        self.started_unix_s = time.time()
        for spec in self.specs:
            path = self.path(spec, raw=spec.copies)
            cmd = capture_command(self.ffmpeg, spec, path, encoder=self.encoder, quality=self.quality,
                                  progress=self._progress_path(spec))
            log = (self.out_dir / f"{spec.name}.log").open("wb")
            self.logs[spec.name] = log
            self.procs[spec.name] = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                creationflags=flags,
            )
        print(f"[capture] recording {', '.join(s.name for s in self.specs)} into {self.out_dir}")

    def _progress_path(self, spec: StreamSpec) -> Path:
        return self.out_dir / f"{spec.name}.progress"

    def frames_so_far(self, spec: StreamSpec) -> int:
        path = self._progress_path(spec)
        if not path.is_file():
            return 0
        counts = re.findall(r"^frame=(\d+)", path.read_text(errors="replace"), flags=re.M)
        return int(counts[-1]) if counts else 0

    def ensure_running(self, timeout_s: float = 8.0, min_frames: int = 5) -> None:
        """Wait until every stream has delivered frames; raise if one died or stalls."""
        deadline = time.monotonic() + timeout_s
        pending = {s.name: s for s in self.specs}
        while pending and time.monotonic() < deadline:
            for name, spec in list(pending.items()):
                proc = self.procs[name]
                if proc.poll() is not None:
                    raise RuntimeError(f"[capture] {name} stopped: {self._log_tail(name)}")
                if self.frames_so_far(spec) >= min_frames:
                    del pending[name]
            time.sleep(0.1)
        if pending:
            raise RuntimeError(
                f"[capture] no frames yet from {sorted(pending)}: "
                + "; ".join(self._log_tail(n) for n in pending)
            )

    def stop(self) -> dict[str, Any]:
        """Stop every recorder, re-encode copied MJPEG, put exposure back, write capture.json."""
        for name, proc in self.procs.items():
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b"q")
                    proc.stdin.flush()
                except OSError:
                    pass
        for name, proc in self.procs.items():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
            self.logs[name].close()
        for spec in self.specs:
            self._progress_path(spec).unlink(missing_ok=True)
        for device in self.exposure_set:
            set_exposure(self.devices, device, "auto")

        streams: dict[str, Any] = {}
        for spec in self.specs:
            path = self.path(spec)
            if spec.copies:
                self._reencode(spec)
            times = frame_times(self.ffprobe, path) if path.is_file() else []
            streams[spec.name] = {
                "file": path.name,
                "kind": spec.kind,
                "device": spec.device or f"ddagrab output {spec.output_idx}",
                "input": spec.input,
                "exposure": spec.exposure,
                "nominal_fps": spec.fps,
                **stream_stats(times, spec.fps),
                "log_tail": self._log_tail(spec.name),
            }
        self.summary = {
            "started_unix_s": self.started_unix_s,
            "encoder": self.encoder,
            "ffmpeg": self.ffmpeg,
            "timestamps": "wall clock when ffmpeg received each frame (Unix seconds)",
            "streams": streams,
        }
        (self.out_dir / "capture.json").write_text(json.dumps(self.summary, indent=2), encoding="utf-8")
        for name, info in streams.items():
            print(
                f"[capture] {name}: {info.get('frames', 0)} frames, {info.get('fps', 0)} fps, "
                f"longest gap {info.get('max_gap_ms', '-')} ms"
            )
        return self.summary

    def _reencode(self, spec: StreamSpec) -> None:
        raw, out = self.path(spec, raw=True), self.path(spec)
        if not raw.is_file():
            return
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(raw), "-map", "0:v:0",
               *encoder_args(self.encoder, self.quality, spec.fps), "-pix_fmt", "yuv420p",
               "-copyts", "-fps_mode", "passthrough", "-f", "matroska", "-y", str(out)]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode == 0 and out.is_file() and not self.config.get("keep_raw", False):
            raw.unlink()
        elif proc.returncode != 0:
            print(f"[capture] re-encoding {raw.name} failed; keeping it as is")
            raw.replace(out)

    def _log_tail(self, name: str) -> str:
        path = self.out_dir / f"{name}.log"
        if not path.is_file():
            return ""
        lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
        return " | ".join(lines[-3:])


# --------------------------------------------------------------------- check


def still(ffmpeg: str, video: Path, out: Path, at_fraction: float = 0.6) -> None:
    times = frame_times(find_tool("ffprobe"), video)
    index = int(len(times) * at_fraction)
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", "-update", "1", "-y", str(out)],
        check=False,
    )


def run_check(seconds: float) -> Path:
    out = CHECK_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    capture = TrialCapture(out)
    devices = list_video_devices(capture.ffmpeg)
    print("DirectShow video devices:")
    wanted = {s.device for s in capture.specs if s.kind == "camera"}
    for i, name in enumerate(devices):
        print(f"  [{i}] {name}{'   <- configured' if name in wanted else ''}")
    print(f"Encoder: {capture.encoder}")
    capture.start()
    try:
        capture.ensure_running()
        time.sleep(seconds)
    finally:
        summary = capture.stop()
    for name, info in summary["streams"].items():
        video = out / info["file"]
        if video.is_file():
            still(capture.ffmpeg, video, out / f"{name}.jpg")
    nominal = {s.name: s.fps for s in capture.specs}
    ok = True
    for name, info in summary["streams"].items():
        low = info.get("fps", 0) < 0.85 * nominal[name]
        ok &= not low
        flag = "  <- below nominal" if low else ""
        print(f"  {name:9s} {info.get('fps', 0):6.1f} fps (nominal {nominal[name]:g}){flag}")
    print(f"Stills and clips in {out}")
    if not ok:
        print("A stream is slow: for a camera, add light or lower its exposure in configs/recording.yaml.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the trial recording streams without the arm.")
    parser.add_argument("--check", action="store_true", help="Record a few seconds of each stream.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--list", action="store_true", help="Only list DirectShow video devices.")
    args = parser.parse_args()
    if args.list:
        for i, name in enumerate(list_video_devices(find_tool("ffmpeg"))):
            print(f"[{i}] {name}")
        return
    run_check(args.seconds)


if __name__ == "__main__":
    main()
