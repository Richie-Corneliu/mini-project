"""Panel Kontrol Operasional Smart ATCS Banyumas (Desktop GUI).

Memisahkan logika state machine & manajemen proses (`ATCSController`) dari
antarmuka `tkinter` (`ATCSControlPanelApp`) agar dapat diuji secara headless.
"""
from __future__ import annotations

import ctypes
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
import urllib.error
import urllib.request
import webbrowser

try:
    import yaml
except Exception:  # pragma: no cover - optional fallback if PyYAML missing
    yaml = None

STATE_OFF = "OFF"
STATE_STARTING = "STARTING"
STATE_RUNNING = "RUNNING"

DEFAULT_HEALTH_URL = "http://127.0.0.1:8000/api/v1/traffic-data"
DEFAULT_SHUTDOWN_URL = "http://127.0.0.1:8000/api/v1/system/shutdown"
DEFAULT_DASHBOARD_URL = "http://127.0.0.1:8000"

POLL_INTERVAL_MS = 2000

THEME = {
    "bg": "#0b111a",
    "card": "#121a26",
    "header": "#0f294a",
    "yellow": "#eab308",
    "border": "#263345",
    "bottom_bar": "#070b11",
    "ink": "#f8fafc",
    "ink_secondary": "#94a3b8",
    "ink_muted": "#cbd5e1",
    "btn_on": "#16a34a",
    "btn_on_active": "#15803d",
    "btn_off": "#dc2626",
    "btn_off_active": "#b91c1c",
    "btn_dash": "#0f294a",
    "btn_dash_active": "#173a66",
    "btn_manual": "#eab308",
    "btn_manual_active": "#ca8a04",
    "btn_manual_fg": "#0f294a",
    "input_bg": "#182232",
    "btn_disabled_bg": "#1e293b",
    "btn_disabled_fg": "#64748b",
}

STATUS_META = {
    STATE_OFF: {
        "badge": "STATUS: OFF",
        "headline": "Project diberhentikan",
        "accent": "#dc2626",
        "text_color": "#ef4444",
        "badge_bg": "#450a0a",
        "badge_fg": "#fca5a5",
    },
    STATE_STARTING: {
        "badge": "STATUS: MENYALAKAN",
        "headline": "Memuat model AI & kamera CCTV...",
        "accent": "#d97706",
        "text_color": "#f59e0b",
        "badge_bg": "#451a03",
        "badge_fg": "#fcd34d",
    },
    STATE_RUNNING: {
        "badge": "STATUS: RUNNING",
        "headline": "Program dinyalakan",
        "accent": "#16a34a",
        "text_color": "#22c55e",
        "badge_bg": "#052e16",
        "badge_fg": "#86efac",
    },
}


def detect_lan_ip() -> str:
    """Return local LAN IPv4 address for display, falling back to 127.0.0.1."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.3)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip:
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def default_check_health(url: str, timeout: float = 1.5) -> bool:
    """Return True if the Smart ATCS HTTP endpoint responds with HTTP 2xx."""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def default_post_shutdown(url: str, timeout: float = 4.0) -> bool:
    """Send POST /api/v1/system/shutdown to trigger graceful stop."""
    try:
        req = urllib.request.Request(url, method="POST", data=b"")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def is_pid_running(pid: int) -> bool:
    """Check whether a process ID is currently alive."""
    if pid is None or int(pid) <= 0:
        return False
    pid = int(pid)
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def terminate_pid(pid: int) -> bool:
    """Forcefully terminate a hung process tree as fallback."""
    if pid is None or int(pid) <= 0:
        return False
    pid = int(pid)
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            res = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                creationflags=flags,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_node_choices(project_root: Path | str | None = None) -> list[tuple[str, str]]:
    """Read (node_id, nama) pairs from config/nodes.yaml; return [] on error."""
    if yaml is None:
        return []
    root = Path(project_root) if project_root else _default_project_root()
    nodes_file = root / "config" / "nodes.yaml"
    if not nodes_file.is_file():
        return []
    try:
        raw = yaml.safe_load(nodes_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    entries = raw.get("nodes")
    if not isinstance(entries, list):
        return []
    out: list[tuple[str, str]] = []
    for item in entries:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        nid = str(item["id"]).strip()
        if not nid:
            continue
        nama = str(item.get("nama") or nid).strip() or nid
        out.append((nid, nama))
    return out


def format_node_choice(node_id: str, nama: str) -> str:
    """Format node entry for Combobox display."""
    nid = str(node_id).strip()
    label = str(nama or nid).strip() or nid
    return f"{nid} - {label}" if label != nid else nid


class ATCSController:
    """Headless state machine and process lifecycle controller for Smart ATCS."""

    def __init__(
        self,
        project_root: Path | str | None = None,
        health_url: str = DEFAULT_HEALTH_URL,
        shutdown_url: str = DEFAULT_SHUTDOWN_URL,
        dashboard_url: str = DEFAULT_DASHBOARD_URL,
        health_checker=None,
        shutdown_poster=None,
        process_spawner=None,
        manual_spawner=None,
        pid_checker=None,
        pid_terminator=None,
        clock=None,
        sleeper=None,
        stop_timeout_sec: float = 10.0,
    ) -> None:
        self.project_root = Path(project_root) if project_root else _default_project_root()
        self.health_url = health_url
        self.shutdown_url = shutdown_url
        self.dashboard_url = dashboard_url
        self.logs_dir = self.project_root / "logs"
        self.pid_file = self.logs_dir / "atcs.pid"
        self.stdout_log = self.logs_dir / "launcher_stdout.log"
        self.stderr_log = self.logs_dir / "launcher_stderr.log"
        self.python_exe = self.project_root / "env" / "Scripts" / "python.exe"
        self.main_script = self.project_root / "main.py"
        self.manual_script = self.project_root / "scripts" / "manual_counter.py"
        self.manual_log = self.logs_dir / "manual_counter.log"

        self._health_checker = health_checker or default_check_health
        self._shutdown_poster = shutdown_poster or default_post_shutdown
        self._custom_spawner = process_spawner
        self._custom_manual_spawner = manual_spawner
        self._pid_checker = pid_checker or is_pid_running
        self._pid_terminator = pid_terminator or terminate_pid
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self.stop_timeout_sec = max(0.5, float(stop_timeout_sec))

        self._lock = threading.Lock()
        self.state = STATE_OFF
        self._proc = None
        self._manual_proc = None
        self.manual_node_id: str | None = None
        self._pending_browser_open = False
        self.last_error = ""
        self.last_checked_at = "--:--:--"

    def read_pid(self) -> int | None:
        try:
            raw = self.pid_file.read_text(encoding="utf-8").strip().splitlines()
            if not raw:
                return None
            val = int(raw[0].strip())
            return val if val > 0 else None
        except (OSError, ValueError):
            return None

    def write_pid(self, pid: int) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(f"{int(pid)}\n", encoding="ascii")

    def clear_pid(self) -> None:
        try:
            self.pid_file.unlink(missing_ok=True)
        except OSError:
            pass

    def _spawn_default(self):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out_f = open(self.stdout_log, "a", encoding="utf-8")
        err_f = open(self.stderr_log, "a", encoding="utf-8")
        try:
            return subprocess.Popen(
                [str(self.python_exe), "main.py", "--api", "--multi"],
                cwd=str(self.project_root),
                stdout=out_f,
                stderr=err_f,
                creationflags=flags,
            )
        finally:
            out_f.close()
            err_f.close()

    def _is_starting_process_alive(self) -> bool:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    return True
                return False
            except Exception:
                pass
        pid = self.read_pid()
        return bool(pid and self._pid_checker(pid))

    def refresh_status(self) -> dict:
        """Poll backend health and update state machine."""
        healthy = bool(self._health_checker(self.health_url))
        checked_at = time.strftime("%H:%M:%S")
        manual_running = self.is_manual_counting_running()
        with self._lock:
            self.last_checked_at = checked_at
            if healthy:
                just_started = self._pending_browser_open
                self._pending_browser_open = False
                self.state = STATE_RUNNING
                self.last_error = ""
                return {
                    "state": STATE_RUNNING,
                    "healthy": True,
                    "just_started": just_started,
                    "error": "",
                    "checked_at": checked_at,
                    "manual_running": manual_running,
                    "manual_node_id": self.manual_node_id,
                }

            if self.state == STATE_STARTING:
                if not self._is_starting_process_alive():
                    self._proc = None
                    self.clear_pid()
                    self._pending_browser_open = False
                    self.state = STATE_OFF
                    self.last_error = (
                        "Proses berhenti sebelum port 8000 siap. "
                        "Periksa logs/app.log atau logs/launcher_stderr.log."
                    )
                return {
                    "state": self.state,
                    "healthy": False,
                    "just_started": False,
                    "error": self.last_error,
                    "checked_at": checked_at,
                    "manual_running": manual_running,
                    "manual_node_id": self.manual_node_id,
                }

            pid = self.read_pid()
            if pid and not self._pid_checker(pid):
                self.clear_pid()
            self._proc = None
            self._pending_browser_open = False
            self.state = STATE_OFF
            return {
                "state": STATE_OFF,
                "healthy": False,
                "just_started": False,
                "error": self.last_error,
                "checked_at": checked_at,
                "manual_running": manual_running,
                "manual_node_id": self.manual_node_id,
            }

    def start(self) -> dict:
        """Start main.py --api --multi hidden if not already running."""
        if self._health_checker(self.health_url):
            with self._lock:
                self.state = STATE_RUNNING
                self._pending_browser_open = False
                self.last_error = ""
            return {
                "ok": True,
                "state": STATE_RUNNING,
                "already_running": True,
                "open_browser": True,
                "message": "Program sudah aktif.",
            }

        with self._lock:
            if self.state == STATE_STARTING and self._is_starting_process_alive():
                return {
                    "ok": True,
                    "state": STATE_STARTING,
                    "already_running": False,
                    "open_browser": False,
                    "message": "Sedang menyalakan...",
                }

            existing_pid = self.read_pid()
            if existing_pid and self._pid_checker(existing_pid):
                self.state = STATE_STARTING
                self._pending_browser_open = True
                self.last_error = ""
                return {
                    "ok": True,
                    "state": STATE_STARTING,
                    "already_running": False,
                    "open_browser": False,
                    "pid": existing_pid,
                    "message": "Menunggu server siap...",
                }

            if self._custom_spawner is None:
                if not self.python_exe.is_file():
                    self.state = STATE_OFF
                    self.last_error = f"Python env tidak ditemukan: {self.python_exe}"
                    return {
                        "ok": False,
                        "state": STATE_OFF,
                        "already_running": False,
                        "open_browser": False,
                        "message": self.last_error,
                    }
                if not self.main_script.is_file():
                    self.state = STATE_OFF
                    self.last_error = f"File main.py tidak ditemukan: {self.main_script}"
                    return {
                        "ok": False,
                        "state": STATE_OFF,
                        "already_running": False,
                        "open_browser": False,
                        "message": self.last_error,
                    }

            try:
                proc = (
                    self._custom_spawner(self.project_root)
                    if self._custom_spawner is not None
                    else self._spawn_default()
                )
            except OSError as exc:
                self.state = STATE_OFF
                self.last_error = f"Gagal menjalankan server: {exc}"
                return {
                    "ok": False,
                    "state": STATE_OFF,
                    "already_running": False,
                    "open_browser": False,
                    "message": self.last_error,
                }

            self._proc = proc
            pid = getattr(proc, "pid", None)
            if pid:
                self.write_pid(int(pid))
            self.state = STATE_STARTING
            self._pending_browser_open = True
            self.last_error = ""
            return {
                "ok": True,
                "state": STATE_STARTING,
                "already_running": False,
                "open_browser": False,
                "pid": pid,
                "message": "Memuat model AI & kamera CCTV...",
            }

    def stop(self) -> dict:
        """Request graceful shutdown via HTTP, wait up to timeout, fallback terminate."""
        with self._lock:
            self._pending_browser_open = False
            proc = self._proc
            tracked_pids: list[int] = []
            proc_pid = getattr(proc, "pid", None) if proc is not None else None
            if proc_pid:
                tracked_pids.append(int(proc_pid))
            file_pid = self.read_pid()
            if file_pid and file_pid not in tracked_pids:
                tracked_pids.append(int(file_pid))

        api_called = bool(self._shutdown_poster(self.shutdown_url))

        deadline = self._clock() + self.stop_timeout_sec
        while self._clock() < deadline:
            alive_pids = [p for p in tracked_pids if self._pid_checker(p)]
            healthy = bool(self._health_checker(self.health_url))
            if not alive_pids and not healthy:
                break
            self._sleeper(0.5)

        forced = False
        for pid in tracked_pids:
            if self._pid_checker(pid):
                if proc is not None and getattr(proc, "pid", None) == pid:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                if self._pid_checker(pid):
                    self._pid_terminator(pid)
                forced = True

        if forced:
            self._sleeper(0.5)

        with self._lock:
            self._proc = None
            self.clear_pid()
            self.state = STATE_OFF
            self.last_error = ""

        return {
            "ok": True,
            "state": STATE_OFF,
            "api_called": api_called,
            "forced": forced,
        }

    def build_manual_counting_cmd(self, node_id: str | None = None) -> list[str]:
        """Build command-line arguments for scripts/manual_counter.py."""
        cmd = [
            str(self.python_exe),
            str(self.manual_script),
            "--api-url",
            self.dashboard_url,
        ]
        nid = str(node_id).strip() if node_id else ""
        if nid:
            cmd.extend(["--node", nid])
        return cmd

    def _spawn_manual_default(self, cmd: list[str]):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log_f = open(self.manual_log, "a", encoding="utf-8")
        try:
            return subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                stdout=log_f,
                stderr=log_f,
                creationflags=flags,
            )
        finally:
            log_f.close()

    def is_manual_counting_running(self) -> bool:
        """Return True if the manual_counter.py child process is still alive."""
        with self._lock:
            proc = self._manual_proc
            if proc is None:
                return False
            try:
                if proc.poll() is None:
                    return True
            except Exception:
                pass
            self._manual_proc = None
            self.manual_node_id = None
            return False

    def start_manual_counting(self, node_id: str | None = None) -> dict:
        """Launch scripts/manual_counter.py for the selected node without duplicates."""
        clean_node = str(node_id).strip() if node_id else ""
        target_node = clean_node or None
        with self._lock:
            if self._manual_proc is not None:
                try:
                    if self._manual_proc.poll() is None:
                        return {
                            "ok": False,
                            "running": True,
                            "already_running": True,
                            "node_id": self.manual_node_id,
                            "message": "Jendela Manual Counting sudah berjalan.",
                        }
                except Exception:
                    pass
                self._manual_proc = None
                self.manual_node_id = None

            if self._custom_manual_spawner is None:
                if not self.python_exe.is_file():
                    return {
                        "ok": False,
                        "running": False,
                        "already_running": False,
                        "node_id": None,
                        "message": f"Python env tidak ditemukan: {self.python_exe}",
                    }
                if not self.manual_script.is_file():
                    return {
                        "ok": False,
                        "running": False,
                        "already_running": False,
                        "node_id": None,
                        "message": f"File manual_counter.py tidak ditemukan: {self.manual_script}",
                    }

            cmd = self.build_manual_counting_cmd(target_node)
            try:
                proc = (
                    self._custom_manual_spawner(cmd, self.project_root)
                    if self._custom_manual_spawner is not None
                    else self._spawn_manual_default(cmd)
                )
            except OSError as exc:
                return {
                    "ok": False,
                    "running": False,
                    "already_running": False,
                    "node_id": None,
                    "message": f"Gagal membuka Manual Counting: {exc}",
                }

            self._manual_proc = proc
            self.manual_node_id = target_node
            return {
                "ok": True,
                "running": True,
                "already_running": False,
                "pid": getattr(proc, "pid", None),
                "node_id": target_node,
                "cmd": cmd,
                "message": "Jendela Manual Counting dibuka.",
            }

    def stop_manual_counting(self) -> bool:
        """Terminate manual_counter.py if still running when panel closes."""
        with self._lock:
            proc = self._manual_proc
            self._manual_proc = None
            self.manual_node_id = None
        if proc is None:
            return False
        try:
            if proc.poll() is not None:
                return False
        except Exception:
            return False
        try:
            proc.terminate()
            if hasattr(proc, "wait"):
                try:
                    proc.wait(timeout=2.0)
                    return True
                except Exception:
                    pass
            if proc.poll() is None and hasattr(proc, "kill"):
                proc.kill()
        except OSError:
            pid = getattr(proc, "pid", None)
            if pid:
                self._pid_terminator(int(pid))
        return True


class ATCSControlPanelApp:
    """Tkinter desktop GUI for starting, monitoring, and stopping Smart ATCS."""

    def __init__(
        self,
        root: tk.Tk,
        controller: ATCSController | None = None,
        lan_ip: str | None = None,
    ) -> None:
        self.root = root
        self.controller = controller or ATCSController()
        self.lan_ip = lan_ip or detect_lan_ip()

        self._busy_action = False
        self._poll_in_flight = False
        self._poll_after_id: str | None = None
        self._closing = False
        self._node_choices = load_node_choices(self.controller.project_root)
        self._choice_to_node_id: dict[str, str | None] = {}

        self._configure_window()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close_requested)

        self._render_state(
            STATE_OFF,
            detail="Tekan tombol ON untuk menjalankan server dan kamera.",
            checked_at="--:--:--",
        )
        self._render_manual_state(False)
        self._trigger_poll()
        self._schedule_next_poll()

    def _configure_window(self) -> None:
        self.root.title("Smart ATCS Banyumas - Panel Kontrol")
        width, height = 460, 455
        self.root.configure(bg=THEME["bg"])
        self.root.resizable(False, False)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        pos_x = max(0, (screen_w - width) // 2)
        pos_y = max(0, (screen_h - height) // 2)
        self.root.geometry(f"{width}x{height}+{pos_x}+{pos_y}")

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=THEME["header"], height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        header_inner = tk.Frame(header, bg=THEME["header"])
        header_inner.pack(fill="both", expand=True, padx=18, pady=(10, 8))

        tk.Label(
            header_inner,
            text="SMART ATCS BANYUMAS",
            bg=THEME["header"],
            fg="#ffffff",
            font=("Segoe UI", 13, "bold"),
            anchor="w",
        ).pack(fill="x")

        tk.Label(
            header_inner,
            text="Panel Kontrol Operasional CCTV",
            bg=THEME["header"],
            fg=THEME["ink_muted"],
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x")

        tk.Frame(self.root, bg=THEME["yellow"], height=3).pack(fill="x", side="top")

        body = tk.Frame(self.root, bg=THEME["bg"])
        body.pack(fill="both", expand=True, padx=18, pady=(14, 12))

        self.status_card = tk.Frame(
            body,
            bg=THEME["card"],
            highlightthickness=2,
            highlightbackground="#dc2626",
            bd=0,
        )
        self.status_card.pack(fill="x", pady=(0, 14))

        card_inner = tk.Frame(self.status_card, bg=THEME["card"])
        card_inner.pack(fill="both", expand=True, padx=14, pady=12)

        self.badge_label = tk.Label(
            card_inner,
            text="STATUS: OFF",
            bg="#450a0a",
            fg="#fca5a5",
            font=("Consolas", 9, "bold"),
            padx=8,
            pady=2,
        )
        self.badge_label.pack(anchor="w")

        self.headline_label = tk.Label(
            card_inner,
            text="Project diberhentikan",
            bg=THEME["card"],
            fg="#ef4444",
            font=("Segoe UI", 15, "bold"),
            anchor="w",
            pady=4,
        )
        self.headline_label.pack(fill="x")

        self.detail_label = tk.Label(
            card_inner,
            text="",
            bg=THEME["card"],
            fg=THEME["ink_secondary"],
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
            wraplength=392,
        )
        self.detail_label.pack(fill="x")

        btn_row = tk.Frame(body, bg=THEME["bg"])
        btn_row.pack(fill="x", pady=(0, 10))
        btn_row.columnconfigure(0, weight=1, uniform="ctrl")
        btn_row.columnconfigure(1, weight=1, uniform="ctrl")

        self.btn_on = tk.Button(
            btn_row,
            text="ON (Nyalakan)",
            command=self._handle_on_click,
            bg=THEME["btn_on"],
            fg="#ffffff",
            activebackground=THEME["btn_on_active"],
            activeforeground="#ffffff",
            disabledforeground=THEME["btn_disabled_fg"],
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            bd=0,
            height=2,
            cursor="hand2",
        )
        self.btn_on.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_off = tk.Button(
            btn_row,
            text="OFF (Matikan)",
            command=self._handle_off_click,
            bg=THEME["btn_off"],
            fg="#ffffff",
            activebackground=THEME["btn_off_active"],
            activeforeground="#ffffff",
            disabledforeground=THEME["btn_disabled_fg"],
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            bd=0,
            height=2,
            cursor="hand2",
        )
        self.btn_off.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        self.btn_dashboard = tk.Button(
            body,
            text="Buka WebGIS Dashboard",
            command=self._open_dashboard,
            bg=THEME["btn_dash"],
            fg="#fde047",
            activebackground=THEME["btn_dash_active"],
            activeforeground="#ffffff",
            disabledforeground=THEME["btn_disabled_fg"],
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=THEME["yellow"],
            height=2,
            cursor="hand2",
        )
        self.btn_dashboard.pack(fill="x", pady=(0, 12))

        manual_card = tk.Frame(
            body,
            bg=THEME["card"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            bd=0,
        )
        manual_card.pack(fill="x")

        manual_inner = tk.Frame(manual_card, bg=THEME["card"])
        manual_inner.pack(fill="both", expand=True, padx=12, pady=10)

        manual_head = tk.Frame(manual_inner, bg=THEME["card"])
        manual_head.pack(fill="x", pady=(0, 8))

        tk.Label(
            manual_head,
            text="ALAT VALIDASI / MANUAL COUNTING",
            bg=THEME["card"],
            fg=THEME["ink_muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(side="left")

        self.manual_status_label = tk.Label(
            manual_head,
            text="",
            bg=THEME["card"],
            fg=THEME["yellow"],
            font=("Consolas", 8, "bold"),
            anchor="e",
        )
        self.manual_status_label.pack(side="right")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "ATCS.TCombobox",
            fieldbackground=THEME["input_bg"],
            background=THEME["header"],
            foreground=THEME["ink"],
            arrowcolor=THEME["yellow"],
            bordercolor=THEME["border"],
            lightcolor=THEME["border"],
            darkcolor=THEME["border"],
            selectbackground=THEME["header"],
            selectforeground=THEME["ink"],
            padding=4,
        )
        style.map(
            "ATCS.TCombobox",
            fieldbackground=[("readonly", THEME["input_bg"])],
            foreground=[("readonly", THEME["ink"])],
            selectbackground=[("readonly", THEME["input_bg"])],
            selectforeground=[("readonly", THEME["ink"])],
        )

        manual_row = tk.Frame(manual_inner, bg=THEME["card"])
        manual_row.pack(fill="x")

        combo_values = [
            format_node_choice(nid, nama) for nid, nama in self._node_choices
        ]
        self._choice_to_node_id = {
            format_node_choice(nid, nama): nid for nid, nama in self._node_choices
        }
        if not combo_values:
            combo_values = ["(Otomatis / Default)"]
            self._choice_to_node_id["(Otomatis / Default)"] = None

        self.manual_node_var = tk.StringVar(value=combo_values[0])
        self.manual_combo = ttk.Combobox(
            manual_row,
            textvariable=self.manual_node_var,
            values=combo_values,
            state="readonly",
            style="ATCS.TCombobox",
            font=("Segoe UI", 9),
        )
        self.manual_combo.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_manual = tk.Button(
            manual_row,
            text="Manual Counting",
            command=self._handle_manual_counting_click,
            bg=THEME["btn_manual"],
            fg=THEME["btn_manual_fg"],
            activebackground=THEME["btn_manual_active"],
            activeforeground=THEME["btn_manual_fg"],
            disabledforeground=THEME["btn_disabled_fg"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_manual.pack(side="right")

        bottom_bar = tk.Frame(self.root, bg=THEME["bottom_bar"], height=28)
        bottom_bar.pack(fill="x", side="bottom")
        bottom_bar.pack_propagate(False)

        self.port_status_label = tk.Label(
            bottom_bar,
            text="● Port 8000: Tidak Aktif",
            bg=THEME["bottom_bar"],
            fg="#ef4444",
            font=("Consolas", 8),
            anchor="w",
        )
        self.port_status_label.pack(side="left", padx=12)

        self.last_check_label = tk.Label(
            bottom_bar,
            text="Cek terakhir: --:--:--",
            bg=THEME["bottom_bar"],
            fg=THEME["ink_secondary"],
            font=("Consolas", 8),
            anchor="e",
        )
        self.last_check_label.pack(side="right", padx=12)

    def _render_state(
        self,
        state: str,
        detail: str = "",
        checked_at: str | None = None,
        action_note: str | None = None,
    ) -> None:
        meta = STATUS_META.get(state, STATUS_META[STATE_OFF])
        self.status_card.configure(highlightbackground=meta["accent"])
        self.badge_label.configure(
            text=meta["badge"],
            bg=meta["badge_bg"],
            fg=meta["badge_fg"],
        )
        self.headline_label.configure(
            text=action_note or meta["headline"],
            fg=meta["text_color"],
        )

        if detail:
            detail_text = detail
        elif state == STATE_RUNNING:
            detail_text = (
                f"Akses lokal: {self.controller.dashboard_url}  |  "
                f"LAN: http://{self.lan_ip}:8000"
            )
        elif state == STATE_STARTING:
            detail_text = (
                "Dashboard WebGIS akan terbuka otomatis setelah port 8000 siap."
            )
        else:
            detail_text = "Tekan tombol ON untuk menjalankan server dan kamera."
        self.detail_label.configure(text=detail_text)

        if self._busy_action:
            self._set_button_state(self.btn_on, False, THEME["btn_on"])
            self._set_button_state(self.btn_off, False, THEME["btn_off"])
            self._set_button_state(self.btn_dashboard, False, THEME["btn_dash"])
        else:
            self._set_button_state(self.btn_on, state == STATE_OFF, THEME["btn_on"])
            self._set_button_state(
                self.btn_off, state in (STATE_STARTING, STATE_RUNNING), THEME["btn_off"]
            )
            self._set_button_state(
                self.btn_dashboard, state == STATE_RUNNING, THEME["btn_dash"]
            )

        port_text = {
            STATE_OFF: "● Port 8000: Tidak Aktif",
            STATE_STARTING: "● Port 8000: Menunggu siap...",
            STATE_RUNNING: "● Port 8000: Aktif",
        }.get(state, "● Port 8000: Tidak Aktif")
        self.port_status_label.configure(text=port_text, fg=meta["text_color"])
        if checked_at is not None:
            self.last_check_label.configure(text=f"Cek terakhir: {checked_at}")

    @staticmethod
    def _set_button_state(btn: tk.Button, enabled: bool, active_bg: str) -> None:
        if enabled:
            btn.configure(state="normal", bg=active_bg, cursor="hand2")
        else:
            btn.configure(
                state="disabled",
                bg=THEME["btn_disabled_bg"],
                cursor="arrow",
            )

    def _render_manual_state(self, running: bool, note: str = "") -> None:
        if running:
            self.btn_manual.configure(
                state="disabled",
                text="Sedang Berjalan",
                bg=THEME["btn_disabled_bg"],
                cursor="arrow",
            )
            self.manual_combo.configure(state="disabled")
            self.manual_status_label.configure(
                text=note or "● Sedang berjalan",
                fg=THEME["yellow"],
            )
        else:
            self.btn_manual.configure(
                state="normal",
                text="Manual Counting",
                bg=THEME["btn_manual"],
                cursor="hand2",
            )
            self.manual_combo.configure(state="readonly")
            self.manual_status_label.configure(
                text=note,
                fg="#ef4444" if note else THEME["ink_secondary"],
            )

    def _handle_manual_counting_click(self) -> None:
        selected_label = self.manual_node_var.get()
        node_id = self._choice_to_node_id.get(selected_label)
        res = self.controller.start_manual_counting(node_id)
        if res.get("ok"):
            self._render_manual_state(True)
        elif res.get("already_running"):
            self._render_manual_state(True, note="● Sudah berjalan")
        else:
            self._render_manual_state(False, note="Gagal membuka")
            messagebox.showerror(
                "Manual Counting",
                res.get("message", "Gagal membuka jendela Manual Counting."),
                parent=self.root,
            )

    def _open_dashboard(self) -> None:
        try:
            webbrowser.open(self.controller.dashboard_url)
        except Exception:
            pass

    def _schedule_next_poll(self) -> None:
        if self._closing:
            return
        self._poll_after_id = self.root.after(POLL_INTERVAL_MS, self._on_poll_timer)

    def _on_poll_timer(self) -> None:
        self._poll_after_id = None
        if self._closing:
            return
        self._trigger_poll()
        self._schedule_next_poll()

    def _trigger_poll(self) -> None:
        if self._poll_in_flight or self._busy_action or self._closing:
            return
        self._poll_in_flight = True

        def _worker() -> None:
            try:
                res = self.controller.refresh_status()
            except Exception:
                res = None
            if not self._closing:
                try:
                    self.root.after(0, lambda: self._on_poll_done(res))
                except tk.TclError:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_poll_done(self, res: dict | None) -> None:
        self._poll_in_flight = False
        if self._closing or self._busy_action or res is None:
            return
        self._render_state(
            res["state"],
            detail=res.get("error", ""),
            checked_at=res.get("checked_at"),
        )
        self._render_manual_state(bool(res.get("manual_running")))
        if res.get("just_started"):
            self._open_dashboard()

    def _handle_on_click(self) -> None:
        if self._busy_action:
            return
        self._busy_action = True
        self._render_state(
            STATE_STARTING,
            detail="Menjalankan layanan deteksi AI & server WebGIS...",
        )

        def _worker() -> None:
            res = self.controller.start()
            if not self._closing:
                try:
                    self.root.after(0, lambda: self._on_start_done(res))
                except tk.TclError:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_start_done(self, res: dict) -> None:
        self._busy_action = False
        if self._closing:
            return
        state = res.get("state", STATE_OFF)
        detail = "" if res.get("ok") else res.get("message", "Gagal menyalakan sistem.")
        self._render_state(state, detail=detail)
        if res.get("open_browser"):
            self._open_dashboard()
        self._trigger_poll()

    def _handle_off_click(self, close_after: bool = False) -> None:
        if self._busy_action:
            return
        self._busy_action = True
        self._render_state(
            STATE_STARTING,
            detail="Menyimpan data statistik harian & menutup kamera...",
            action_note="Mematikan sistem dengan aman...",
        )

        def _worker() -> None:
            res = self.controller.stop()
            try:
                self.root.after(0, lambda: self._on_stop_done(res, close_after))
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_stop_done(self, res: dict, close_after: bool) -> None:
        self._busy_action = False
        if close_after:
            self._destroy_window()
            return
        detail = (
            "Sistem dihentikan (paksa karena tidak merespons dalam 10 detik)."
            if res.get("forced")
            else "Data statistik harian tersimpan. Tekan ON untuk menyalakan kembali."
        )
        self._render_state(STATE_OFF, detail=detail)

    def _on_close_requested(self) -> None:
        if self._busy_action:
            return
        if self.controller.state in (STATE_RUNNING, STATE_STARTING):
            choice = messagebox.askyesnocancel(
                "Smart ATCS Masih Berjalan",
                "Smart ATCS saat ini masih aktif.\n\n"
                "Yes: Matikan sistem dengan aman dulu lalu tutup jendela.\n"
                "No: Biarkan sistem tetap berjalan di latar belakang.\n"
                "Cancel: Batal menutup jendela.",
                parent=self.root,
            )
            if choice is None:
                return
            if choice is True:
                self._handle_off_click(close_after=True)
                return
        self._destroy_window()

    def _destroy_window(self) -> None:
        self._closing = True
        self.controller.stop_manual_counting()
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> int:
    root = tk.Tk()
    ATCSControlPanelApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
