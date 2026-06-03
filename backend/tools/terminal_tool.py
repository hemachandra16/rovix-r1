"""
backend/tools/terminal_tool.py

Safe sandboxed terminal execution for the Rovix AI.
Only a whitelist of safe command prefixes is allowed.
Output is captured and returned as a string.
"""

import os
import sys
import platform
import subprocess
import shlex
import logging

logger = logging.getLogger("rovix.terminal")


# ------------------------------------------------------------------ #
#  Built-in diagnostic — no subprocess, runs in-process
# ------------------------------------------------------------------ #

def check_environment() -> dict:
    """
    Return a diagnostic snapshot of the current execution environment.
    This runs entirely in-process — no subprocess needed.
    Safe to call on any platform (local, Docker, HuggingFace Spaces, etc.).
    """
    lines = [
        f"Working Directory : {os.getcwd()}",
        f"Python Executable : {sys.executable}",
        f"Python Version    : {sys.version.split()[0]}",
        f"Platform          : {platform.system()}",
        f"Platform Version  : {platform.version()}",
        f"Machine           : {platform.machine()}",
        f"PATH              : {os.environ.get('PATH', '(not set)')}",
    ]
    output = "\n".join(lines)
    logger.info("[TERMINAL] check_environment executed")
    return {
        "command": "check environment",
        "output": output,
        "error": None,
        "blocked": False,
    }

# ------------------------------------------------------------------ #
#  Allowed command prefixes (whitelist)
# ------------------------------------------------------------------ #
ALLOWED_PREFIXES = [
    "pip install",
    "pip show",
    "pip list",
    "pip --version",
    "python --version",
    "python3 --version",
    "ros2 topic",
    "ros2 node",
    "ros2 service",
    "ros2 param",
    "ros2 run",
    "ros2 launch",
    "ros2 pkg",
    "ros2 interface",
    "ros2 bag",
    "colcon build",
    "colcon test",
    "apt list",
    "apt show",
    "echo ",
    "ls ",
    "ls",
    "pwd",
    "cat ",
    "which ",
    "uname",
    "hostname",
    "env",
    "printenv",
    "python -c",
    "python3 -c",
]

BLOCKED_PATTERNS = [
    "rm ",
    "rmdir",
    "del ",
    "dd ",
    "mkfs",
    "shutdown",
    "reboot",
    "sudo rm",
    "format",
    "curl ",
    "wget ",
    "> /dev",
    ":(){ :|:& };:",    # fork bomb
    "__import__",
    "os.system",
    "subprocess",
]

MAX_OUTPUT_CHARS = 3000
TIMEOUT_SECONDS  = 15


# ------------------------------------------------------------------ #
#  Permission guard — commands that modify system state
# ------------------------------------------------------------------ #

# These patterns trigger a confirmation prompt BEFORE execution.
# The actual blocking/confirmation logic lives in pipeline.py.
RISKY_PATTERNS = [
    # Destructions / removals
    "sudo",
    "rm ",
    "del ",
    "rmdir",
    "shutdown",
    "reboot",
    "format",
    "apt remove",
    "pip uninstall",
    "mkfs",
    "passwd",
    "chmod 777",
    "chown ",
    # Installs — all modify system state and require confirmation
    "pip install",
    "pip3 install",
    "apt install",
    "apt-get install",
    "winget install",
    "choco install",
    "npm install",
    "yarn add",
]


def requires_permission(cmd: str) -> bool:
    """
    Return True if the command contains a pattern that modifies system state
    and should require explicit user confirmation before execution.

    This is distinct from is_safe_command() — risky commands may still be
    in the whitelist but need a confirmation step.
    """
    cmd_lower = cmd.strip().lower()
    for pattern in RISKY_PATTERNS:
        if pattern in cmd_lower:
            logger.info(f"[TERMINAL] Risky pattern detected: {pattern!r} in {cmd_lower!r}")
            return True
    return False


def is_safe_command(cmd: str) -> bool:
    """Return True if the command matches the whitelist and has no blocked patterns."""
    cmd_lower = cmd.strip().lower()

    # Block anything matching blocked patterns first
    for pattern in BLOCKED_PATTERNS:
        if pattern in cmd_lower:
            return False

    # Allow only whitelisted prefixes
    for prefix in ALLOWED_PREFIXES:
        if cmd_lower.startswith(prefix.lower()):
            return True

    return False


def execute_terminal(command: str) -> dict:
    """
    Execute a sandboxed terminal command.

    Returns:
        {
          "command": str,
          "output": str,
          "error": str | None,
          "blocked": bool
        }
    """
    command = command.strip()

    if not command:
        return {"command": "", "output": "", "error": "Empty command.", "blocked": False}

    if not is_safe_command(command):
        logger.warning(f"[TERMINAL] Blocked unsafe command: {command!r}")
        return {
            "command": command,
            "output": "",
            "error": f"Command not allowed: '{command}'. Only safe commands (pip, ros2, python, etc.) are permitted.",
            "blocked": True,
        }

    logger.info(f"[TERMINAL] Executing: {command!r}")

    try:
        args = shlex.split(command, posix=True) if os.name != 'nt' else command.split()
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
        stdout = result.stdout.strip()[:MAX_OUTPUT_CHARS]
        stderr = result.stderr.strip()[:MAX_OUTPUT_CHARS]

        combined_output = stdout
        if stderr and result.returncode != 0:
            combined_output = (stdout + "\n" + stderr).strip()

        logger.info(f"[TERMINAL] returncode={result.returncode}, output={combined_output[:80]!r}")

        return {
            "command": command,
            "output": combined_output or "(no output)",
            "error":  stderr if result.returncode != 0 else None,
            "blocked": False,
        }

    except subprocess.TimeoutExpired:
        return {
            "command": command,
            "output": "",
            "error": f"Command timed out after {TIMEOUT_SECONDS}s.",
            "blocked": False,
        }
    except FileNotFoundError:
        return {
            "command": command,
            "output": "",
            "error": f"Command not found: '{command.split()[0]}'",
            "blocked": False,
        }
    except Exception as exc:
        return {
            "command": command,
            "output": "",
            "error": str(exc),
            "blocked": False,
        }
