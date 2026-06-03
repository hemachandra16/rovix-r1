"""
backend/tools/install_tool.py

OS-aware, web-verified install request handler for Rovix.

Pipeline (TOOLS → CONTEXT → SINGLE LLM, no model chains):
    1. Detect OS
    2. Check if package is a robotics framework (never pip-install those)
    3. Build focused search query
    4. Search web for verified install command
    5. Extract OS-appropriate command via single Groq call
    6. Return result dict — pipeline always shows confirmation prompt

Called only from pipeline.py — isolated, no side-effects.
"""

import os
import platform
import logging

logger = logging.getLogger("rovix.install")

# ------------------------------------------------------------------ #
#  Trigger keywords
# ------------------------------------------------------------------ #

INSTALL_TRIGGERS = [
    "install", "setup", "download", "add library", "add package",
    "get package", "add module",
]

# ------------------------------------------------------------------ #
#  Robotics framework detection
#  These packages MUST NOT be installed via pip on any OS.
# ------------------------------------------------------------------ #

ROBOTICS_PACKAGES = {
    "ros", "ros2", "roscore", "roslaunch", "rosrun", "roscpp", "rospy",
    "gazebo", "rviz", "moveit", "nav2", "cartographer", "slam_toolbox",
    "colcon", "rosdep", "ament", "robot_state_publisher", "tf2",
    "ros-humble", "ros-iron", "ros-jazzy", "ros-noetic", "ros-melodic",
    "ros-foxy", "ros-galactic", "ros-rolling",
}


def detect_current_os() -> str:
    """Return 'Windows', 'Linux', or 'macOS' based on platform."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "macOS"
    if sys_name == "Windows":
        return "Windows"
    return "Linux"   # default for containers / HuggingFace / Ubuntu


def is_robotics_package(package_name: str) -> bool:
    """Return True if the package name matches a known robotics framework."""
    name_lower = package_name.lower().strip()
    # Direct keyword match
    if any(name_lower == kw or name_lower.startswith(kw) for kw in ROBOTICS_PACKAGES):
        return True
    # Fuzzy — "ros 2", "ros2 humble", "gazebo sim" etc.
    ROBOTICS_HINTS = ["ros", "gazebo", "moveit", "nav2", "colcon", "rviz", "ament"]
    return any(hint in name_lower for hint in ROBOTICS_HINTS)


def get_robotics_instructions(package_name: str, current_os: str) -> str:
    """
    Return formatted, OS-specific installation instructions for a robotics framework.
    Never instructs the user to run pip for frameworks that don't support it.
    """
    name_lower = package_name.lower()

    # Detect ROS distro hint from the package name
    distro = "humble"   # safe default (LTS)
    for d in ["humble", "iron", "jazzy", "noetic", "melodic", "foxy", "galactic", "rolling"]:
        if d in name_lower:
            distro = d
            break

    if "gazebo" in name_lower:
        if current_os == "Windows":
            return (
                "**Gazebo** is not natively supported on Windows.\n\n"
                "Recommended approach:\n"
                "1. Install WSL2 (Windows Subsystem for Linux)\n"
                "2. Inside WSL2, run:\n"
                "```bash\ncurl -sSL https://get.gazebosim.org | sh\n```"
            )
        return (
            "**Gazebo** installation on Linux:\n\n"
            "```bash\n"
            "sudo apt update\n"
            "sudo apt install gazebo\n"
            "```\n\n"
            "Or for the latest Gazebo Sim (Ionic):\n"
            "```bash\n"
            "sudo apt install gz-ionic\n"
            "```"
        )

    # ROS / ROS2
    if "ros" in name_lower:
        if current_os == "Windows":
            return (
                f"**ROS2 {distro.capitalize()}** cannot be installed via pip on Windows.\n\n"
                "**Option A — Chocolatey (recommended):**\n"
                "```bash\n"
                "# 1. Install Chocolatey (run as Administrator in PowerShell):\n"
                "Set-ExecutionPolicy Bypass -Scope Process -Force\n"
                "iex ((New-Object System.Net.WebClient).DownloadString('https://chocolatey.org/install.ps1'))\n\n"
                f"# 2. Install ROS2 {distro.capitalize()}:\n"
                f"choco install ros-{distro}-desktop\n"
                "```\n\n"
                "**Option B — WSL2 (easier, fully supported):**\n"
                "```bash\n"
                "# In WSL2 Ubuntu terminal:\n"
                "sudo apt update && sudo apt install software-properties-common curl\n"
                f"sudo apt install ros-{distro}-desktop\n"
                f"echo 'source /opt/ros/{distro}/setup.bash' >> ~/.bashrc\n"
                "```\n\n"
                f"*Official guide: https://docs.ros.org/en/ros2_documentation/{distro}/Installation.html*"
            )

        if current_os == "macOS":
            return (
                f"**ROS2 {distro.capitalize()}** on macOS is experimental.\n\n"
                "**Recommended approach — Docker:**\n"
                "```bash\n"
                f"docker pull osrf/ros:{distro}-desktop\n"
                f"docker run -it osrf/ros:{distro}-desktop\n"
                "```\n\n"
                "Or use Homebrew (limited support):\n"
                "```bash\n"
                f"brew install ros2/{distro}/ros-{distro}-desktop\n"
                "```\n\n"
                f"*Official guide: https://docs.ros.org/en/ros2_documentation/{distro}/Installation/macOS-Install-Binary.html*"
            )

        # Linux (default)
        return (
            f"**ROS2 {distro.capitalize()}** installation on Linux (Ubuntu):\n\n"
            "```bash\n"
            "# 1. Set up sources\n"
            "sudo apt update && sudo apt install software-properties-common curl\n"
            "sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \\\n"
            "  -o /usr/share/keyrings/ros-archive-keyring.gpg\n"
            "echo \"deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \\\n"
            "  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main\" \\\n"
            "  | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null\n\n"
            "# 2. Install\n"
            "sudo apt update\n"
            f"sudo apt install ros-{distro}-desktop\n\n"
            "# 3. Source the environment\n"
            f"echo 'source /opt/ros/{distro}/setup.bash' >> ~/.bashrc\n"
            "source ~/.bashrc\n"
            "```\n\n"
            f"*Official guide: https://docs.ros.org/en/ros2_documentation/{distro}/Installation.html*"
        )

    # Generic robotics framework fallback
    return (
        f"**{package_name}** is a robotics framework that cannot be installed via pip.\n\n"
        "Please check the official documentation for your OS-specific installation steps:\n"
        f"- Search: `{package_name} install {current_os} official guide`"
    )


# ------------------------------------------------------------------ #
#  Groq — lazy client
# ------------------------------------------------------------------ #

_groq_client = None


def _get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in .env")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


# ------------------------------------------------------------------ #
#  Command-extraction prompt (OS-aware, single LLM call)
# ------------------------------------------------------------------ #

def _build_extract_prompt(current_os: str) -> str:
    """Build an OS-aware extraction system prompt."""
    if current_os == "Windows":
        pm_note = (
            "This user is on Windows. Prefer: pip install for Python, "
            "winget install for system tools, choco install as fallback."
        )
    elif current_os == "macOS":
        pm_note = (
            "This user is on macOS. Prefer: pip install for Python, "
            "brew install for system tools."
        )
    else:
        pm_note = (
            "This user is on Linux. Prefer: pip install for Python packages, "
            "sudo apt install for system/ROS packages."
        )

    return f"""You are a package installation assistant for a robotics AI.

{pm_note}

Given web search results, extract the single most reliable install command for the requested package.

Rules:
- NEVER use pip for ROS, Gazebo, or robotics system packages.
- Return ONLY the shell command on a single line. Nothing else.
- No markdown, no explanation, just the raw command.
- If no command can be found, return: UNKNOWN

Examples:
  pip install numpy
  pip install torch torchvision torchaudio
  pip install matplotlib
  winget install Python.Python.3
  sudo apt install build-essential
"""


# ------------------------------------------------------------------ #
#  Public API
# ------------------------------------------------------------------ #

def is_install_shorthand(user_message: str) -> bool:
    """
    Return True if the message looks like a short natural-language install request.
    Does NOT match questions (?) or long sentences (> 6 words).
    """
    msg = user_message.strip().lower()
    if "?" in msg:
        return False
    if len(msg.split()) > 6:
        return False
    return any(msg.startswith(trigger) for trigger in INSTALL_TRIGGERS)


def translate_install_request(user_message: str) -> dict:
    """
    Convert a natural-language install request into a verified, OS-appropriate result.

    Returns:
        {
            "command":       str | None,   # shell command, None if robotics/unknown
            "verified":      bool,
            "source_url":    str,
            "is_robotics":   bool,         # True → show instructions, no command run
            "instructions":  str | None,   # human-readable install guide (robotics only)
            "os":            str,          # 'Windows' | 'Linux' | 'macOS'
            "raw_message":   str,
        }
    """
    logger.info(f"[INSTALL REQUEST] {user_message!r}")
    print(f"[INSTALL REQUEST] {user_message}")

    # Step 1 — Detect OS
    current_os = detect_current_os()
    logger.info(f"[INSTALL] Detected OS: {current_os}")

    # Step 2 — Extract package name
    msg_lower = user_message.strip().lower()
    package_name = msg_lower
    for trigger in sorted(INSTALL_TRIGGERS, key=len, reverse=True):
        if msg_lower.startswith(trigger):
            package_name = msg_lower[len(trigger):].strip()
            break
    if not package_name:
        package_name = user_message.strip()

    # Step 3 — Robotics framework check (never pip these)
    if is_robotics_package(package_name):
        logger.info(f"[INSTALL] Robotics package detected: {package_name!r} — providing guide")
        print(f"[INSTALL] Robotics framework: providing OS-specific instructions for {current_os}")
        instructions = get_robotics_instructions(package_name, current_os)
        return {
            "command":      None,
            "verified":     True,
            "source_url":   "",
            "is_robotics":  True,
            "instructions": instructions,
            "os":           current_os,
            "raw_message":  user_message,
        }

    # Step 4 — Web search for install instructions
    search_query = (
        f"how to install {package_name} {current_os} "
        f"site:pypi.org OR pytorch.org OR readthedocs.io OR docs.ros.org"
    )
    logger.info(f"[INSTALL] Search query: {search_query!r}")
    try:
        from backend.tools.web_search import search_web, summarise_search_results
        results = search_web(search_query, max_results=3)
    except Exception as exc:
        logger.warning(f"[INSTALL] Web search failed: {exc}")
        results = []

    source_url = results[0].get("url", "") if results else ""
    context    = summarise_search_results(results, limit=3) if results else ""

    # Step 5 — Extract best command via single Groq call
    verified = bool(context)
    if context:
        try:
            client = _get_groq()
            system_prompt = _build_extract_prompt(current_os)
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": (
                        f"Package to install: {package_name}\n"
                        f"Operating System: {current_os}\n\n"
                        f"Search results:\n{context[:2000]}"
                    )},
                ],
                max_tokens=60,
                temperature=0.0,
            )
            command = response.choices[0].message.content.strip()
            if command.upper() == "UNKNOWN" or not command:
                verified = False
                command  = f"pip install {package_name}"
        except Exception as exc:
            logger.warning(f"[INSTALL] Groq extraction failed: {exc}")
            command  = f"pip install {package_name}"
            verified = False
    else:
        # No web results — OS-aware fallback
        if current_os == "Windows":
            command = f"pip install {package_name}"        # winget needs real app ID — pip is safer guess
        elif current_os == "macOS":
            command = f"pip install {package_name}"
        else:
            command = f"pip install {package_name}"
        verified = False

    logger.info(f"[SEARCH VERIFIED COMMAND] {command!r}  (verified={verified}, os={current_os})")
    print(f"[SEARCH VERIFIED COMMAND] {command}")

    return {
        "command":      command,
        "verified":     verified,
        "source_url":   source_url,
        "is_robotics":  False,
        "instructions": None,
        "os":           current_os,
        "raw_message":  user_message,
    }
