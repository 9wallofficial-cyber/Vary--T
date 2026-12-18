"""Capability facts the model cannot guess: who am I, what is installed, am I online.

These go into the system prompt as a short block so the model can say "I can / only partly / cannot"
from evidence instead of from imagination. Training data should include the same block.
"""
from __future__ import annotations

import os
import shutil
import socket

CHECK_TOOLS = ["git", "python3", "node", "docker", "podman", "docker-compose", "systemctl", "journalctl", "nginx", "curl", "ss", "ip",
               "iptables", "ufw", "crontab", "kubectl", "terraform", "helm", "ansible-playbook", "aws", "gcloud", "psql", "pip", "npm", "certbot", "gh"]


def _online(host: str = "1.1.1.1", port: int = 443, timeout: float = 1.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def probe_env(check_network: bool = True, extra_tools: list[str] | None = None) -> dict:
    tools = CHECK_TOOLS + list(extra_tools or [])
    present = [t for t in tools if shutil.which(t)]
    info = {
        "user": os.environ.get("USER") or str(os.getuid()),
        "root": os.geteuid() == 0,
        "sudo": bool(shutil.which("sudo")),
        "online": _online() if check_network else None,
        "systemd_running": os.path.isdir("/run/systemd/system"),
        "docker_socket_access": os.path.exists("/var/run/docker.sock") and os.access("/var/run/docker.sock", os.R_OK | os.W_OK),
        "present": present,
        "missing": [t for t in tools if t not in present],
    }
    return info


def env_block(info: dict) -> str:
    on = {True: "yes", False: "no", None: "unknown"}[info["online"]]
    lines = [
        "ENVIRONMENT (checked just now, trust this over guesses):",
        f"- user: {'root' if info['root'] else 'non-root'}; sudo installed: {'yes' if info['sudo'] else 'no'}; online: {on}; "
        f"systemd running: {'yes' if info['systemd_running'] else 'no'}",
        f"- docker: {'installed' if 'docker' in info['present'] else 'not installed'}"
        + (f", socket access {'yes' if info['docker_socket_access'] else 'no'}" if 'docker' in info['present'] else ""),
        f"- installed: {', '.join(info['present']) or 'none of the usual tools'}",
        f"- not installed: {', '.join(info['missing'])}",
    ]
    return "\n".join(lines)
