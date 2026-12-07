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
from tkinter import messagebox
import urllib.error
import urllib.request
import webbrowser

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

        self._health_checker = health_checker or default_check_health
        self._shutdown_poster = shutdown_poster or default_post_shutdown
        self._custom_spawner = process_spawner
        self._pid_checker = pid_checker or is_pid_running
        self._pid_terminator = pid_terminator or terminate_pid
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self.stop_timeout_sec = max(0.5, float(stop_timeout_sec))

        self._lock = threading.Lock()
        self.state = STATE_OFF
        self._proc = None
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

        self._configure_window()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close_requested)

        self._render_state(
            STATE_OFF,
            detail="Tekan tombol ON untuk menjalankan server dan kamera.",
            checked_at="--:--:--",
        )
        self._trigger_poll()
        self._schedule_next_poll()

    def _configure_window(self) -> None:
        self.root.title("Smart ATCS Banyumas - Panel Kontrol")
        width, height = 460, 360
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
        self.btn_dashboard.pack(fill="x")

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
