"""Start and stop RSAsk for development (written by Claude, AI): the backend runs on
this computer, the two model services on the GPU server, and an SSH tunnel joins them.

    python scripts/rsask.py up      # model services if needed, tunnel, backend, page
    python scripts/rsask.py down    # stop what `up` started here, then the services
    python scripts/rsask.py status  # what runs where

Ctrl+C stops `up`: the backend and the tunnel close, but the model services keep
running, so the next `up` takes seconds; `down` frees the GPUs. On the server,
services/ctl.sh does the work. Settings come from .env (RSASK_SSH_HOST,
RSASK_REMOTE_DIR, RSASK_SAM3_URL, RSASK_REMOTESAM_URL; see .env.example).
"""

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
RUN_FILE = ROOT / "outputs" / "run" / "up.json"  # what `up` started; `down` reads it
# Local checks skip the proxy: the Mac's system proxy catches 127.0.0.1 too (week 2).
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# BatchMode: fail at once instead of waiting for a password nobody will type.
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


class Stop(Exception):
    """SIGTERM (from `down`) or SIGHUP (terminal closed): shut down as for Ctrl+C."""


@dataclass(frozen=True)
class Service:
    name: str  # as in services/ctl.sh
    title: str  # its FastAPI title, which tells what answers on a port
    local_port: int  # this end of the tunnel: the port in RSASK_*_URL
    remote_port: int  # where it listens on the server (services/ctl.sh)


@dataclass(frozen=True)
class Settings:
    host: str  # the GPU server's name in ~/.ssh/config
    remote_dir: str  # the project on the server, from its home directory or absolute
    services: tuple[Service, ...]
    port: int  # the backend's


def load_settings(port: int) -> Settings:
    """The RSASK_ settings, from the environment or else .env; nothing else is kept."""
    file = {
        key: value
        for key, value in dotenv_values(ROOT / ".env").items()
        if key.startswith("RSASK_")
    }

    def setting(key: str, default: str) -> str:
        return os.environ.get(key) or file.get(key) or default

    def local_port(key: str, default: str) -> int:
        url = urlsplit(setting(key, default))
        if url.hostname not in ("127.0.0.1", "localhost") or url.port is None:
            sys.exit(f"{key} 要写成 http://127.0.0.1:端口（这个脚本只管隧道）")
        return url.port

    sam3 = local_port("RSASK_SAM3_URL", "http://127.0.0.1:8101")
    remotesam = local_port("RSASK_REMOTESAM_URL", "http://127.0.0.1:8102")
    return Settings(
        host=setting("RSASK_SSH_HOST", "double_4090"),
        remote_dir=setting("RSASK_REMOTE_DIR", "project/RSAsk"),
        services=(
            Service("sam3", "RSAsk SAM 3 service", sam3, 8101),
            Service("remotesam", "RSAsk RemoteSAM service", remotesam, 8102),
        ),
        port=port,
    )


# ---- Local checks -------------------------------------------------------------------


def get_json(port: int, path: str) -> dict | None:
    """GET http://127.0.0.1:{port}{path}; None unless JSON comes back."""
    try:
        with LOCAL.open(f"http://127.0.0.1:{port}{path}", timeout=3) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def title_on(port: int) -> str | None:
    """The FastAPI title of what answers on the port, which tells which service it is.
    /health alone is not enough: VS Code once forwarded SAM 3 to RemoteSAM's port."""
    try:
        return get_json(port, "/openapi.json")["info"]["title"]
    except (TypeError, KeyError):
        return None


def taken(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def holder(port: int) -> str:
    """lsof's lines for what listens on the port, for error messages."""
    command = ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"]
    found = subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return found or "（lsof 看不到是谁，可能是别的用户的程序）"


def wait_for(
    check: Callable[[], bool], seconds: float, process: subprocess.Popen | None = None
) -> bool:
    """Poll check() until it holds; False on timeout, or once process has exited."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        if process is not None and process.poll() is not None:
            return False
        time.sleep(0.5)
    return False


# ---- Processes ----------------------------------------------------------------------


def stop(process: subprocess.Popen | None, seconds: float) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()  # uvicorn shuts down cleanly on SIGTERM
    try:
        process.wait(seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's process
    return True


def command_of(pid: int) -> str:
    """The command line of a process, to check that a saved PID is still ours."""
    found = subprocess.run(
        ["ps", "-o", "command=", "-p", str(pid)], capture_output=True
    )
    return found.stdout.decode(errors="replace")


def running_up() -> dict | None:
    """What a running `up` saved about itself, or None."""
    try:
        run = json.loads(RUN_FILE.read_text())
    except (OSError, ValueError):
        return None
    pid = run.get("pid")
    return run if pid and alive(pid) and "rsask.py" in command_of(pid) else None


def save_run(**state: int | None) -> None:
    RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUN_FILE.write_text(json.dumps(state))


# ---- The server and the tunnel ------------------------------------------------------


def on_server(settings: Settings, action: str) -> int:
    """services/ctl.sh {action} on the server; its output goes to this terminal."""
    folder = shlex.quote(settings.remote_dir.removeprefix("~/"))  # ssh starts at home
    command = f"cd {folder} && bash services/ctl.sh {action}"
    result = subprocess.run([*SSH, settings.host, command], stdin=subprocess.DEVNULL)
    if result.returncode == 255:  # ssh's own failure, not the script's
        print(f"连不上服务器 {settings.host}，ssh 的报错在上面。")
    return result.returncode


def connect(settings: Settings, services: list[Service]) -> subprocess.Popen | None:
    """Open the tunnel and wait until each service answers through it."""
    forwards = []
    for service in services:
        ends = f"127.0.0.1:{service.local_port}:127.0.0.1:{service.remote_port}"
        forwards += ["-L", ends]
    tunnel = subprocess.Popen(
        [
            *SSH,
            "-N",
            *("-o", "ExitOnForwardFailure=yes"),  # a taken port fails at once (README)
            *("-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"),
            *forwards,
            settings.host,
        ],
        stdin=subprocess.DEVNULL,
        # Its own session: Ctrl+C reaches only this script, which closes all in order.
        start_new_session=True,
    )

    def through() -> bool:
        return all(title_on(s.local_port) == s.title for s in services)

    if wait_for(through, 20, tunnel):
        ends = "，".join(f"本机 {s.local_port} → {s.name}" for s in services)
        print(f"隧道通了：{ends}")
        return tunnel
    stop(tunnel, 5)
    print(
        "隧道没通：服务器连不上，或者端口被占（ssh 的报错在上面），"
        "或者模型服务停了。"
    )
    return None


def reconnect(settings: Settings, services: list[Service]) -> subprocess.Popen:
    """The tunnel dropped (network, sleep, server restart): retry until it works."""
    delay = 2
    while True:
        print(f"隧道断了，{delay} 秒后重连…（Ctrl+C 退出）")
        time.sleep(delay)
        tunnel = connect(settings, services)
        if tunnel is not None:
            return tunnel
        delay = min(delay * 2, 60)


# ---- up, down, status -------------------------------------------------------------


def up(settings: Settings, browser: bool) -> int:
    if run := running_up():
        url = f"http://127.0.0.1:{run['port']}/"
        print(f"已经有一个 up 在跑（PID {run['pid']}），页面在 {url}")
        return 1
    if taken(settings.port):
        print(f"本机端口 {settings.port} 被占着，后端起不来：\n{holder(settings.port)}")
        print("先关掉它（上次的 up 是被强制结束的，就跑 down），")
        print("或者换个端口：python scripts/rsask.py up --port 8001")
        return 1
    save_run(pid=os.getpid(), port=settings.port)
    tunnel = backend = None
    try:
        print(f"== 1/3 服务器 {settings.host} 上的模型服务")
        if on_server(settings, "start") != 0:
            print("模型服务没起来，原因见上面。")
            return 1

        print("== 2/3 隧道")
        missing = []
        for service in settings.services:
            title = title_on(service.local_port)
            if title == service.title:
                print(f"{service.name}：本机 {service.local_port} 已经通了，接着用")
            elif taken(service.local_port):
                what = f"，回应的是 {title}" if title else ""
                print(f"{service.name}：本机端口 {service.local_port} 被占着{what}：")
                print(holder(service.local_port))
                print("VS Code 连着服务器时会自动转发端口：")
                print("关掉它的 remote.autoForwardPorts（README“模型服务”）。")
                return 1
            else:
                missing.append(service)
        if missing and (tunnel := connect(settings, missing)) is None:
            return 1

        print("== 3/3 后端")
        backend = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.app:app"]
            + ["--host", "127.0.0.1", "--port", str(settings.port)],
            cwd=ROOT,
            start_new_session=True,
        )
        save_run(
            pid=os.getpid(),
            port=settings.port,
            backend=backend.pid,
            tunnel=tunnel.pid if tunnel else None,
        )

        def healthy() -> bool:
            return (get_json(settings.port, "/health") or {}).get("status") == "ok"

        if not wait_for(healthy, 90, backend):
            print("后端没起来，日志在上面。")
            return 1
        url = f"http://127.0.0.1:{settings.port}/"
        print(f"RSAsk 起来了：{url}（Ctrl+C 关掉后端和隧道，模型服务留着）")
        if browser:
            webbrowser.open(url)

        while True:
            time.sleep(1)
            if backend.poll() is not None:
                print(f"后端退出了（返回码 {backend.returncode}），日志在上面。")
                return 1
            if tunnel is not None and tunnel.poll() is not None:
                tunnel = reconnect(settings, missing)
                save_run(
                    pid=os.getpid(),
                    port=settings.port,
                    backend=backend.pid,
                    tunnel=tunnel.pid,
                )
    except (KeyboardInterrupt, Stop):
        print("\n正在关…")
        return 0
    finally:
        # From here on, a second Ctrl+C can't cut the cleanup short.
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
        stop(backend, 20)  # first, so no question is left halfway through a tool
        stop(tunnel, 5)
        RUN_FILE.unlink(missing_ok=True)
        if backend is not None or tunnel is not None:
            print(
                "后端和隧道关了。模型服务还在服务器上；"
                "要让出显卡：python scripts/rsask.py down"
            )


def down(settings: Settings) -> int:
    try:
        saved = json.loads(RUN_FILE.read_text())
    except (OSError, ValueError):
        saved = {}
    if run := running_up():
        print(f"关掉本机的 up（PID {run['pid']}）：后端和隧道")
        os.kill(run["pid"], signal.SIGTERM)
        if not wait_for(lambda: not alive(run["pid"]), 40):
            os.kill(run["pid"], signal.SIGKILL)
    # What an `up` that was killed outright left behind.
    for key, mark in (
        ("backend", "backend.app:app"),
        ("tunnel", "ExitOnForwardFailure"),
    ):
        pid = saved.get(key)
        if pid and alive(pid) and mark in command_of(pid):
            print(f"关掉 up 留下的进程（PID {pid}）")
            os.kill(pid, signal.SIGTERM)
            wait_for(lambda: not alive(pid), 20)
    RUN_FILE.unlink(missing_ok=True)
    for port in (settings.port, *(s.local_port for s in settings.services)):
        if taken(port):
            print(f"本机端口 {port} 还开着，不是 up 起的，没动它：")
            print(holder(port))

    print(f"== 服务器 {settings.host}：停模型服务")
    return on_server(settings, "stop")


def status(settings: Settings) -> int:
    print("== 本机")
    if run := running_up():
        print(f"up 在跑（PID {run['pid']}）")
    health = get_json(settings.port, "/health") or {}
    if health.get("status") == "ok":
        tools = len(health.get("tools", []))
        print(f"后端：在跑，端口 {settings.port}，{tools} 个工具")
    else:
        print(f"后端：端口 {settings.port} 上没有")
    for service in settings.services:
        title = title_on(service.local_port)
        if title == service.title:
            state = "通"
        elif title:
            state = f"端口上回应的是 {title}，不是它"
        elif taken(service.local_port):
            state = "端口开着但没回应（隧道在，服务可能没起）"
        else:
            state = "没通，隧道没开"
        print(f"{service.name}：本机 {service.local_port}，{state}")
    print(f"== 服务器 {settings.host}")
    return on_server(settings, "status")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start and stop RSAsk: backend here, models on the GPU server."
    )
    parser.add_argument("action", choices=("up", "down", "status"))
    parser.add_argument("--port", type=int, default=8000, help="the backend's port")
    parser.add_argument(
        "--no-browser", action="store_true", help="up: don't open the page"
    )
    args = parser.parse_args()
    settings = load_settings(args.port)
    # Each line at once, also into a file or a pipe, so it stays in order with what
    # ssh and the backend print.
    sys.stdout.reconfigure(line_buffering=True)

    def on_signal(signum: int, frame: object) -> None:
        raise Stop

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    # Ctrl+C works even if whatever started this script ignored SIGINT.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        if args.action == "up":
            code = up(settings, browser=not args.no_browser)
        elif args.action == "down":
            code = down(settings)
        else:
            code = status(settings)
    except (KeyboardInterrupt, Stop):
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
