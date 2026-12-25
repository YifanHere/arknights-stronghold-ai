"""卫戍协议抓包 sidecar 桥接层（Node sidecar + JSON Lines IPC）。

职责：
  1. 定位本机 Node 与 packet_sidecar 编译产物；
  2. 以子进程启动 sidecar，发送 start 抓包指令；
  3. 后台守护线程持续读取 stdout JSON Lines，维护最新快照和本机 monotonic 到达时间；
  4. 对外提供 get_fresh_snapshot(max_age_sec)，子进程异常退出/超时自动标记不可用；
  5. 退出时优先发送优雅 stop/quit 命令，超时再 terminate，绝不遗留 ak-cap.exe 后台抓包进程。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


BUNDLED_NODE = Path(__file__).resolve().parents[2] / "runtime" / "node" / "node.exe"


def find_node_executable(configured: str | None = None) -> str | None:
    """显式配置、环境变量、随包运行时、PATH，最后探测常见安装位置。"""
    candidates: list[str] = []
    if configured and str(configured).strip():
        candidates.append(str(configured).strip())
    env_node = os.environ.get("STRONGHOLD_NODE_PATH")
    if env_node:
        candidates.append(env_node)
    candidates.append(str(BUNDLED_NODE))
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    candidates = []
    which = shutil.which("node") or shutil.which("node.exe")
    if which:
        candidates.append(which)
    roaming_app = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    fnm_dir = Path(roaming_app) / "fnm" / "node-versions"
    if fnm_dir.is_dir():
        try:
            candidates.extend(str(p) for p in sorted(fnm_dir.glob("v*/installation/node.exe"), reverse=True))
        except OSError:
            pass
    nvm_dir = Path(local_app) / "nvm"
    if nvm_dir.is_dir():
        try:
            candidates.extend(str(p) for p in sorted(nvm_dir.glob("v*/node.exe"), reverse=True))
        except OSError:
            pass
    candidates.append(r"C:\Program Files\nodejs\node.exe")
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


NODE_BACKENDS = {"live://auto": "auto", "live://etw": "etw", "live://npcap": "npcap"}


def node_backend(source: str) -> str:
    """Only route an explicit live preset to Node. File and custom sources remain native."""
    source = str(source or "").strip().lower()
    if source in ("", "auto"):
        return "auto"
    if source not in NODE_BACKENDS:
        raise ValueError("Node.js 仅支持自动、ETW 和 Npcap 实机源。离线回放或自定义地址请使用原生后端。")
    return NODE_BACKENDS[source]


def probe_node_sidecar(*, sidecar_dir: Path | None = None, ref_root: str | Path | None = None) -> dict[str, Any]:
    """File-only probe. Scanning a settings panel must not spawn the runtime or elevate."""
    bridge = PacketBridge(sidecar_dir=sidecar_dir, ref_root=ref_root)
    missing = []
    if not bridge.node_path:
        missing.append("Node.js 20+")
    if not bridge.script_path.is_file():
        missing.append("dist/sidecar.cjs")
    if not Path(bridge.capturer_path).is_file():
        missing.append("bin/ak-cap.exe")
    if not (bridge.ref_root / "data" / "chess-id-map.zh_CN.json").is_file():
        missing.append("参考数据 data/")
    ready = ("已内置 Node.js，组件齐全" if bridge.node_path == str(BUNDLED_NODE)
             else "组件齐全，启动时检查 Node.js 版本")
    return {"available": not missing, "missing": missing,
            "message": "缺少 " + "、".join(missing) if missing else ready}


def _configure_npcap_launch(opts: dict[str, Any]) -> None:
    if opts.get("backend") != "npcap":
        return
    from agent.packet_capture import npcap_allows_standard_access, probe_live_capture_environment

    if not opts.get("elevated") and npcap_allows_standard_access():
        opts["npcapDirect"] = True
    if opts.get("iface") or opts.get("ifIndex"):
        return
    # The native probe already ranks interfaces by egress and link state.
    try:
        adapters = probe_live_capture_environment().get("adapters", [])
        for item in adapters:
            if item.get("backend") == "npcap" and item.get("up") and not item.get("virtual") and item.get("name"):
                opts["iface"] = item["name"]
                break
    except (OSError, ValueError, RuntimeError):
        pass  # Let the upstream selector try if the optional interface probe failed.


class PacketBridge:
    """sidecar 子进程管理器。后台线程读取快照，主线程调用 get_fresh_snapshot。"""

    def __init__(
        self,
        *,
        sidecar_dir: str | Path | None = None,
        ref_root: str | Path | None = None,
        node_path: str | None = None,
        capturer_path: str | None = None,
        backend: str = "auto",
        iface: str | None = None,
        if_index: int = 0,
        elevated: bool | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> None:
        self.sidecar_dir = (Path(sidecar_dir) if sidecar_dir else Path(__file__).resolve().parents[1] / "packet_sidecar").resolve()
        self.script_path = self.sidecar_dir / "dist" / "sidecar.cjs"
        self.ref_root = Path(ref_root or os.environ.get("STRONGHOLD_REF_ROOT") or self.sidecar_dir).resolve()
        self.capturer_path = capturer_path or str(self.sidecar_dir / "bin" / "ak-cap.exe")
        self.node_path = find_node_executable(node_path)
        self.backend = backend
        self.iface = iface
        self.if_index = int(if_index or 0)
        if elevated is None:
            # 必须用 TokenElevation 判断当前 token 是否真正提升（IsUserAnAdmin 在 UAC 下只看用户组恒为 True，不准）
            elevated = False
            try:
                import ctypes
                adv = ctypes.windll.advapi32
                k32 = ctypes.windll.kernel32
                tok = ctypes.c_void_p()
                if adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(tok)):  # TOKEN_QUERY
                    elev_val = ctypes.c_int(0)
                    size = ctypes.c_uint(ctypes.sizeof(elev_val))
                    if adv.GetTokenInformation(tok, 20, ctypes.byref(elev_val), size, ctypes.byref(size)):  # TokenElevation=20
                        elevated = bool(elev_val.value)
                    k32.CloseHandle(tok)
            except Exception:
                elevated = False
        self.elevated = elevated
        self.extra_options = dict(extra_options or {})

        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_snapshot: dict[str, Any] | None = None
        self._latest_monotonic: float | None = None
        self._running = False
        self._last_error = ""
        self._start_error = ""
        self._last_logs: list[str] = []
        self._stderr_lines: list[str] = []

    # ------------------------------------------------------------------
    @property
    def is_process_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running and self.is_process_alive

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def start(
        self,
        *,
        startup_timeout_sec: float = 65.0,
        require_snapshot: bool = False,
        require_prep_or_phase: bool = False,
    ) -> bool:
        """启动 sidecar 并下发抓包任务。返回 False 表示抓包未就绪（调用方可降级视觉）。"""
        with self._lock:
            if self._running and self.is_process_alive:
                return True
        if self.is_process_alive:
            self.stop(timeout_sec=2.0)
        if not self.node_path:
            with self._lock:
                self._last_error = "未找到 Node.js 运行时（请安装 Node 或配置 STRONGHOLD_NODE_PATH）"
            return False
        if not self.script_path.is_file():
            with self._lock:
                self._last_error = f"sidecar 未构建：缺少 {self.script_path}"
            return False
        with self._lock:
            self._last_error = ""
            self._start_error = ""
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            env = None
            if self.node_path == str(BUNDLED_NODE):
                # Keep a developer's global loaders and module paths out of the packaged backend.
                env = {k: v for k, v in os.environ.items() if k.upper() not in {"NODE_OPTIONS", "NODE_PATH"}}
            self._proc = subprocess.Popen(
                [self.node_path, str(self.script_path)],
                env=env,
                cwd=str(self.sidecar_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except Exception as exc:  # pragma: no cover
            with self._lock:
                self._last_error = f"启动 sidecar 进程失败: {exc}"
            self._proc = None
            return False

        self._latest_snapshot = None
        self._latest_monotonic = None
        self._running = False
        self._reader_thread = threading.Thread(target=self._read_stdout_loop, args=(self._proc,), name="packet-sidecar-stdout", daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr_loop, args=(self._proc,), name="packet-sidecar-stderr", daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

        opts: dict[str, Any] = {
            "dataRoot": str(self.ref_root),
            "refRoot": str(self.ref_root),
            "capturerPath": self.capturer_path,
            "backend": self.backend,
        }
        if self.iface:
            opts["iface"] = self.iface
        if self.if_index:
            opts["ifIndex"] = self.if_index
        if self.elevated is not None:
            opts["elevated"] = self.elevated
        opts.update(self.extra_options)
        _configure_npcap_launch(opts)
        if not self._send({"cmd": "start", "options": opts}):
            self.stop()
            return False

        deadline = time.monotonic() + max(5.0, startup_timeout_sec)
        while time.monotonic() < deadline:
            if self._proc is None or self._proc.poll() is not None:
                with self._lock:
                    tail = "; ".join(self._stderr_lines[-4:])
                    if not self._last_error:
                        self._last_error = f"sidecar 提前退出 (code={self._proc.returncode if self._proc else None}) {tail}"
                self._cleanup_proc_only()
                return False
            with self._lock:
                start_err = self._start_error
                running = self._running
            if start_err:
                with self._lock:
                    self._last_error = start_err
                self.stop()
                return False
            if running:
                if not require_snapshot:
                    return True
                if self.get_fresh_snapshot(max_age_sec=10.0) is not None:
                    return True
            time.sleep(0.15)
        with self._lock:
            self._last_error = self._last_error or f"抓包等待超时（{startup_timeout_sec:.0f}s 未进入 running），已回退视觉"
        self.stop()
        return False

    def _send(self, obj: dict[str, Any]) -> bool:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        try:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return True
        except (OSError, ValueError, BrokenPipeError):
            return False

    def _read_stdout_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc is None or proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                t = obj.get("type")
                with self._lock:
                    if self._proc is not proc:
                        return
                    if t == "snapshot":
                        self._accept_snapshot(obj)
                    elif t == "status":
                        if obj.get("status") == "running":
                            self._running = True
                        elif obj.get("status") == "stopped":
                            self._running = False
                            self._invalidate()
                    elif t == "error":
                        self._invalidate()
                        msg = f"{obj.get('context') or ''}: {obj.get('message') or ''}".strip(": ")
                        self._last_error = msg
                        if obj.get("context") == "start":
                            self._start_error = msg
                    elif t == "log":
                        self._last_logs.append(str(obj.get("message") or ""))
                        if len(self._last_logs) > 50:
                            self._last_logs.pop(0)
        except (ValueError, OSError):
            pass
        finally:
            with self._lock:
                if self._proc is proc:
                    self._running = False
                    self._invalidate()

    def _read_stderr_loop(self, proc: subprocess.Popen[str]) -> None:
        if proc is None or proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                txt = raw.strip()
                if txt:
                    with self._lock:
                        self._stderr_lines.append(txt)
                        if len(self._stderr_lines) > 80:
                            self._stderr_lines.pop(0)
        except (ValueError, OSError):
            pass

    def _invalidate(self) -> None:
        self._latest_snapshot = None
        self._latest_monotonic = None

    def _accept_snapshot(self, obj: dict[str, Any]) -> None:
        # Called under _lock. Heartbeats repeat the last frame even after the game stops.
        if not self._running or obj.get("lifecyclePhase") != "playing":
            self._invalidate()
            return
        stamp = obj.get("lastFrameAtEpochMs")
        frame_age = obj.get("lastFrameAgeMs")
        if (type(stamp) is not int or stamp <= 0
                or type(frame_age) is not int or frame_age < 0 or frame_age > 86_400_000):
            self._invalidate()
            return
        now_ms = time.time_ns() // 1_000_000
        if stamp > now_ms + 1000 or stamp < now_ms - 86_400_000:
            self._invalidate()
            return
        received = time.monotonic()
        origin = received - max(frame_age, now_ms - stamp) / 1000.0
        if self._latest_snapshot is not None and self._latest_monotonic is not None:
            prev = self._latest_snapshot["lastFrameAtEpochMs"]
            if stamp < prev:
                return
            if stamp == prev:
                origin = min(origin, self._latest_monotonic)
        self._latest_monotonic = origin
        self._latest_snapshot = obj

    def get_fresh_snapshot(self, max_age_sec: float = 3.0) -> dict[str, Any] | None:
        """Expire by actual frame time including transport lag, independently of heartbeat rate."""
        with self._lock:
            if not self._running or not self.is_process_alive or self._latest_monotonic is None:
                return None
            if not math.isfinite(max_age_sec) or max_age_sec <= 0:
                return None
            if time.monotonic() - self._latest_monotonic > max_age_sec:
                return None
            return self._latest_snapshot

    def recent_stderr_tail(self, n: int = 10) -> list[str]:
        with self._lock:
            return list(self._stderr_lines[-n:])

    def _cleanup_proc_only(self) -> None:
        with self._lock:
            self._running = False
            self._invalidate()
            self._proc = None

    def stop(self, timeout_sec: float = 12.0) -> None:
        """优雅停抓包并回收 sidecar 子进程（内部会写 stop-file 让 ak-cap 自停）。"""
        with self._lock:
            proc = self._proc
            self._running = False
            self._invalidate()
        if proc is None:
            return
        try:
            if proc.poll() is None:
                self._send({"cmd": "quit"})
                try:
                    proc.wait(timeout=timeout_sec)
                except subprocess.TimeoutExpired:
                    try:
                        if proc.stdin:
                            proc.stdin.close()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            self._cleanup_proc_only()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            for thread in (self._reader_thread, self._stderr_thread):
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=1.0)
