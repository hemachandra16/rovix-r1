"""
backend/ros/ros_agent.py

Autonomous ROS2 workspace agent.
Plans, executes, and recovers from errors using Groq LLM + Tavily search.
Communicates with the frontend via a WebSocket send callback.
"""

import os
import re
import json
import asyncio
import platform
import subprocess
import logging
import time
import base64

from groq import Groq
from dotenv import load_dotenv

# Reuse existing Tavily helper
from backend.tools.web_search import search_web

# Load .env so GROQ_ROS_API_KEY is available even if pipeline.py fails to import
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

logger = logging.getLogger("rovix.ros_agent")

# ------------------------------------------------------------------ #
#  Constants
# ------------------------------------------------------------------ #

MODEL = "openai/gpt-oss-120b"
MAX_OUTPUT_CHARS = 500          # Token mgmt — only send last N chars to LLM
COMMAND_TIMEOUT  = 600          # Seconds (10 min — needed for large installs like ROS2)
RATE_LIMIT_WAIT  = 60           # Seconds to wait on 429
MAX_RETRIES      = 1            # One retry per failed command

# ------------------------------------------------------------------ #
#  Safety classification
# ------------------------------------------------------------------ #

DANGEROUS_PATTERNS = [
    "sudo apt install",
    "sudo apt remove",
    "sudo apt-get install",
    "sudo apt-get remove",
    "pip install",
    "pip3 install",
    "rm ",
    "rm -",
    "rmdir",
    "del ",
    "/etc/",
    "/usr/",
    "colcon build",
    "chmod",
    "chown",
    "shutdown",
    "reboot",
    "mkfs",
    "dd ",
    "format",
]

SAFE_PATTERNS = [
    "cd ",
    "ls",
    "pwd",
    "mkdir",
    "cat ",
    "echo ",
    "ros2 topic",
    "ros2 node",
    "ros2 service",
    "ros2 param",
    "ros2 interface",
    "ros2 pkg",
    "ros2 bag",
    "source ",
    ". ",
    "printenv",
    "env",
    "which ",
    "whoami",
    "hostname",
    "uname",
    "head ",
    "tail ",
    "grep ",
    "find ",
    "tree",
    "touch ",
    "cp ",
    "mv ",
    "export ",
]


def _is_dangerous(cmd: str) -> bool:
    """Return True if the command matches a dangerous pattern."""
    cmd_lower = cmd.strip().lower()
    for pat in DANGEROUS_PATTERNS:
        if pat in cmd_lower:
            return True
    return False


# ------------------------------------------------------------------ #
#  ROSAgent
# ------------------------------------------------------------------ #

class ROSAgent:
    """
    Stateful agent bound to a single WebSocket session.

    Parameters
    ----------
    send_fn : async callable(dict)
        Called to send JSON messages back to the frontend.
    """

    def __init__(self, send_fn):
        self._send = send_fn

        # Groq client
        api_key = os.getenv("GROQ_ROS_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_ROS_API_KEY not set in .env")
        self._groq = Groq(api_key=api_key)

        # OS / shell config
        self._os_type = platform.system()
        if self._os_type == "Windows":
            if self._wsl_available():
                self._shell = ["wsl", "bash", "-i", "-c"]
                self._workspace = "~/ros2_ws"
                self._shell_name = "bash (WSL)"
            else:
                self._shell = ["powershell", "-Command"]
                self._workspace = "D:/ros2_ws"
                self._shell_name = "PowerShell"
        else:
            self._shell = ["bash", "-i", "-c"]
            self._workspace = "~/ros2_ws"
            self._shell_name = "bash"

        logger.info(f"[ROSAgent] OS={self._os_type}  shell={self._shell_name}")

    @staticmethod
    def _wsl_available() -> bool:
        """Check if WSL is installed and usable."""
        try:
            result = subprocess.run(
                ["wsl", "--status"],
                capture_output=True, text=True, timeout=5,
            )
            # wsl --status returns 0 when installed and running
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return False

    # -------------------------------------------------------------- #
    #  Helpers — send typed messages
    # -------------------------------------------------------------- #

    async def _msg(self, content: str, style: str = "status"):
        await self._send({
            "type": "agent_message",
            "content": content,
            "style": style,
        })

    async def _terminal(self, data: str):
        await self._send({
            "type": "terminal_output",
            "data": data,
        })

    async def _request_permission(self, command: str, reason: str):
        await self._send({
            "type": "permission_request",
            "command": command,
            "reason": reason,
        })

    async def _done(self):
        await self._send({"type": "agent_done"})

    # -------------------------------------------------------------- #
    #  Groq LLM call (with rate-limit handling)
    # -------------------------------------------------------------- #

    def _call_groq(self, system: str, user: str) -> str:
        """Synchronous Groq chat completion with 429 retry."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        while True:
            try:
                resp = self._groq.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    max_tokens=4096,
                    temperature=0.3,
                    reasoning_effort="medium",
                )
                return resp.choices[0].message.content.strip()
            except Exception as exc:
                err_str = str(exc)
                if "413" in err_str:
                    logger.error("[ROSAgent] Payload too large for Groq API")
                    raise
                if "429" in err_str or "rate" in err_str.lower():
                    logger.warning(f"[ROSAgent] Rate-limited, waiting {RATE_LIMIT_WAIT}s")
                    time.sleep(RATE_LIMIT_WAIT)
                    continue
                raise

    async def _call_groq_async(self, system: str, user: str) -> str:
        """Run the blocking Groq call in executor so we don't block the loop."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._call_groq, system, user)

    # -------------------------------------------------------------- #
    #  Subprocess execution
    # -------------------------------------------------------------- #

    def _run_command(self, cmd: str) -> dict:
        """
        Execute cmd via subprocess.
        Returns {"stdout": str, "stderr": str, "ok": bool}.
        """
        # bash -i loads ~/.bashrc which has 'source /opt/ros/humble/setup.bash'
        # so ros2 is always in PATH without manual prepending
        full_cmd = self._shell + [cmd]
        try:
            result = subprocess.run(
                full_cmd,
                capture_output=True,
                text=True,
                timeout=COMMAND_TIMEOUT,
            )
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            # Keep only last lines to stay small
            stdout_lines = stdout.splitlines()
            if len(stdout_lines) > 20:
                stdout = "\n".join(stdout_lines[-20:])
            stderr_lines = stderr.splitlines()
            if len(stderr_lines) > 20:
                stderr = "\n".join(stderr_lines[-20:])
            return {
                "stdout": stdout,
                "stderr": stderr,
                "ok": result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {"stdout": "", "stderr": f"Command timed out after {COMMAND_TIMEOUT}s", "ok": False}
        except FileNotFoundError:
            return {"stdout": "", "stderr": f"Command not found: {cmd.split()[0]}", "ok": False}
        except Exception as exc:
            return {"stdout": "", "stderr": str(exc), "ok": False}

    async def _run_command_async(self, cmd: str) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._run_command, cmd)

    # -------------------------------------------------------------- #
    #  Error recovery via Tavily
    # -------------------------------------------------------------- #

    async def _search_fix(self, error_msg: str) -> str:
        """Search Tavily for a fix and ask Groq to generate a corrected command."""
        query = f"ros2 {error_msg[:120]} fix ubuntu 2025"
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, search_web, query, 3)

        if not results:
            return ""

        context_parts = []
        for r in results[:3]:
            context_parts.append(f"Source: {r.get('title','')}\n{r.get('content','')[:300]}")
        context = "\n\n".join(context_parts)

        fix = await self._call_groq_async(
            system="You are a ROS2 debugging expert. Given the error and web search results, "
                   "output ONLY the corrected shell command. No explanation.",
            user=f"Error:\n{error_msg[:300]}\n\nSearch results:\n{context}",
        )
        return fix.strip()

    # -------------------------------------------------------------- #
    #  Code-block extraction from plan text
    # -------------------------------------------------------------- #

    @staticmethod
    def _find_content_for_file(plan: str, file_path: str, code_blocks: list) -> str | None:
        """
        Search the plan text for a code block whose content belongs to
        *file_path*.  Returns the block content string, or None.

        Strategy (tried in order):
        1. Look for the file's basename in the ~200 chars before each
           non-shell code block.  First match wins.
        2. If only ONE non-shell code block exists, use it.
        """
        SHELL_TAGS = ("powershell", "bash", "sh", "shell", "cmd", "bat")
        basename = os.path.basename(file_path)

        # Build list of (lang_tag, content, start_position) tuples
        blocks_with_meta = [
            (m.group(1).lower(), m.group(2).strip(), m.start())
            for m in re.finditer(r'```(\w*)\n(.*?)```', plan, re.DOTALL)
        ]

        # Strategy 1: filename appears in text right before the code block
        for lang, content, start in blocks_with_meta:
            if lang in SHELL_TAGS:
                continue
            context = plan[max(0, start - 200):start]
            if basename in context or file_path.replace("\\", "/") in context:
                return content

        # Strategy 2: only one non-shell block → must be the file content
        non_shell = [
            content for lang, content, _ in blocks_with_meta
            if lang not in SHELL_TAGS
        ]
        if len(non_shell) == 1:
            return non_shell[0]

        return None

    @staticmethod
    def _extract_files_from_user_text(user_text: str) -> dict:
        """
        Parse user_text for STEP markers that create files.
        Looks for patterns like:
            STEP N - Create file ~/path/to/file with ... content:
            <file content here>
            STEP N+1 - ...

        Returns a dict mapping file_path -> file_content.
        This is deterministic (no LLM involved) and works without code fences.
        """
        pattern = (
            r'STEP\s+\d+\s*-\s*'
            r'[Cc]reate\s+(?:file\s+)?(~?/\S+)\s+with.*?content.*?:\n'
            r'(.*?)'
            r'(?=\nSTEP\s+\d+|\Z)'
        )
        matches = re.findall(pattern, user_text, re.DOTALL | re.IGNORECASE)
        result = {}
        for file_path, content in matches:
            stripped = content.strip()
            if stripped:
                result[file_path] = stripped
        return result

    @staticmethod
    def _strip_file_contents_for_llm(user_text: str) -> str:
        """
        Replace file contents in STEP markers with a short placeholder.
        This dramatically reduces token count for Phase 1 LLM calls
        while keeping the step structure intact for plan generation.

        The original user_text is preserved elsewhere for file extraction.
        """
        pattern = (
            r'(STEP\s+\d+\s*-\s*[Cc]reate\s+(?:file\s+)?~?/\S+\s+with.*?content.*?:)\n'
            r'.*?'
            r'(?=\nSTEP\s+\d+|\Z)'
        )
        return re.sub(
            pattern,
            r'\1\n[file content provided by user — do not reproduce]',
            user_text,
            flags=re.DOTALL | re.IGNORECASE,
        )

    # -------------------------------------------------------------- #
    #  File writing helper
    # -------------------------------------------------------------- #

    async def _write_file(self, path: str, content: str):
        """Write a file. Python open() on PowerShell, base64 on Linux/WSL."""

        if self._shell_name == "PowerShell":
            # Windows (no WSL): use Python-native file I/O
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                await self._msg(f"📄 Wrote file: `{path}`", "status")
            except Exception as exc:
                await self._msg(f"⚠️ Failed to write {path}: {exc}", "error")
        else:
            # Linux / WSL: encode content as base64 to avoid corruption
            # through subprocess → WSL → bash layers

            # Normalize LLM-guessed home paths (e.g. /home/user/) to ~/
            # so bash expands ~ to the correct home at runtime
            path = re.sub(r'^/home/[^/]+/', '~/', path)
            encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
            mkdir_cmd = f"mkdir -p $(dirname {path})"
            write_cmd = f"echo '{encoded}' | base64 -d > {path}"

            await self._run_command_async(mkdir_cmd)
            result = await self._run_command_async(write_cmd)
            if result["ok"]:
                await self._msg(f"📄 Wrote file: `{path}`", "status")
            else:
                await self._msg(f"⚠️ Failed to write {path}: {result['stderr']}", "error")

    # -------------------------------------------------------------- #
    #  Main entry point — called when a user message arrives
    # -------------------------------------------------------------- #

    async def handle_message(self, user_text: str, recv_fn):
        """
        Full agent flow: plan → wait for confirmation → execute → done.

        Parameters
        ----------
        user_text : str
            The user's original request.
        recv_fn : async callable() -> dict
            Called to receive the next message from the frontend.
        """
        try:
            # ── Step 1: PLANNING ──────────────────────────────────
            await self._msg("🧠 Generating implementation plan...", "status")

            shell_hint = (
                f"Generate {self._shell_name} commands. "
                + ("Use PowerShell syntax (New-Item, Set-Content, Get-ChildItem, etc.), NOT bash.\n"
                   if self._shell_name == "PowerShell" else
                   "Use standard bash/Linux commands. "
                   "ALWAYS use ~ for the home directory in paths. "
                   "NEVER expand ~ to /home/username or any absolute home path.\n")
            )

            plan_system = (
                "You are an expert ROS2 engineer. The user is on "
                f"{self._os_type} using {self._shell_name}. "
                f"The ROS2 workspace is at {self._workspace}.\n"
                f"{shell_hint}"
                "Generate a numbered implementation plan with:\n"
                "- Clear step descriptions\n"
                "- Exact shell commands in fenced code blocks (```powershell or ```bash)\n"
                "- For file-write steps, just note the file path. "
                "Do NOT reproduce file content — the user has already provided it.\n"
                "- Mark steps that need user permission with ⚠️\n"
                "Use Markdown formatting."
            )

            # Strip file contents from user_text to reduce tokens for Phase 1
            plan_input = self._strip_file_contents_for_llm(user_text)
            logger.info(f"[ROSAgent] Stripped user_text: {len(user_text)} -> {len(plan_input)} chars")
            plan = await self._call_groq_async(plan_system, plan_input)

            await self._send({
                "type": "agent_message",
                "content": plan,
                "style": "plan",
            })

            # Wait for user confirmation
            await self._msg("⏳ Waiting for your confirmation to proceed...", "status")
            while True:
                msg = await recv_fn()
                msg_type = msg.get("type", "")
                content = msg.get("content", "").strip().lower()

                if msg_type == "user_message":
                    if content in ("proceed", "yes", "go", "ok", "continue",
                                   "do it", "start", "approve", "confirmed", "y"):
                        break
                    else:
                        # User asked a follow-up question — answer it
                        answer = await self._call_groq_async(
                            plan_system,
                            f"The user asked about the plan:\n{msg.get('content','')}\n\n"
                            f"Original plan:\n{plan}",
                        )
                        await self._msg(answer, "plan")
                        await self._msg("⏳ Send 'proceed' when ready.", "status")

            # ── Step 2: EXECUTION ─────────────────────────────────
            await self._msg("🚀 Starting execution...", "status")
            logger.info(f"[ROSAgent] user_text preview: {repr(user_text[:300])}")

            # Extract all fenced code blocks from plan AND user_text combined
            # The LLM often doesn't re-include large file contents in its plan,
            # so we must also search the original user prompt for code blocks
            _combined_text = plan + "\n" + user_text
            code_blocks = re.findall(r'```\w*\n(.*?)```', _combined_text, re.DOTALL)
            logger.info(f"[ROSAgent] Extracted {len(code_blocks)} code blocks from plan+user_text")

            # Pre-extract files from user STEP markers (deterministic, no LLM)
            _user_files = self._extract_files_from_user_text(user_text)
            logger.info(f"[ROSAgent] Found {len(_user_files)} file(s) in user STEP markers")

            # Ask Groq to break plan into executable steps (JSON array)
            # File content is resolved separately from plan code blocks,
            # so we do NOT ask Phase 2 to re-embed it (avoids 413 + truncation)
            steps_raw = await self._call_groq_async(
                system=(
                    "You are a ROS2 engineer. Given this plan, output a JSON array of steps. "
                    "Each step is an object with keys:\n"
                    '  "description": short text,\n'
                    '  "command": shell command to run (or null if file-write step),\n'
                    '  "file_path": absolute path to write (or null if not a file-write step)\n'
                    "Do NOT include file content in the JSON. "
                    "Output ONLY valid JSON array, no markdown fences, no explanation."
                ),
                user=f"Plan:\n{plan}",
            )

            # Parse steps
            try:
                cleaned = steps_raw.strip()
                # Strip markdown fences if the model added them
                fence_match = re.search(r'\[.*\]', cleaned, re.DOTALL)
                if fence_match:
                    cleaned = fence_match.group(0)
                steps = json.loads(cleaned)
            except json.JSONDecodeError:
                await self._msg("⚠️ Failed to parse execution steps. Raw output:\n\n"
                                + steps_raw[:800], "error")
                await self._done()
                return

            completed = []
            for i, step in enumerate(steps):
                desc = step.get("description", f"Step {i+1}")
                cmd = step.get("command")
                file_path = step.get("file_path")
                file_content = None

                # Priority 0: direct extraction from user STEP markers (most reliable,
                # deterministic, no LLM dependency, no code fences needed)
                if file_path and _user_files:
                    target_basename = os.path.basename(file_path)
                    for user_path, user_content in _user_files.items():
                        if os.path.basename(user_path) == target_basename:
                            file_content = user_content
                            logger.info(f"[ROSAgent] Resolved content for {file_path} via user STEP markers")
                            break

                # Priority 1: smart search in plan+user_text code blocks
                if file_path and not file_content:
                    file_content = self._find_content_for_file(_combined_text, file_path, code_blocks)
                    if file_content:
                        logger.info(f"[ROSAgent] Resolved content for {file_path} via plan+user_text search")

                # Priority 2: code_block_index from LLM JSON
                if file_path and not file_content:
                    cb_idx = step.get("code_block_index")
                    if cb_idx is not None and 0 <= cb_idx < len(code_blocks):
                        file_content = code_blocks[cb_idx].strip()

                # Priority 3 (last resort): file_content from LLM JSON
                if file_path and not file_content:
                    file_content = step.get("file_content")

                await self._msg(f"**Step {i+1}/{len(steps)}:** {desc}", "status")

                # --- File write step ---
                if file_path and file_content:
                    await self._write_file(file_path, file_content)
                    completed.append(desc)
                    continue

                # --- File path given but content missing: WARN ---
                if file_path and not file_content and not cmd:
                    await self._msg(
                        f"⚠️ Could not find content for `{file_path}` in the plan. "
                        f"Skipping this step.", "error"
                    )
                    continue

                # --- Command step ---
                if not cmd:
                    completed.append(desc)
                    continue

                # Safety check
                if _is_dangerous(cmd):
                    reason = f"Step {i+1}: {desc}"
                    await self._request_permission(cmd, reason)

                    # Wait for permission response
                    perm_msg = await recv_fn()
                    perm_type = perm_msg.get("type", "")

                    if perm_type == "permission_denied":
                        await self._msg(f"⏭️ Skipped (denied): `{cmd}`", "status")
                        continue
                    elif perm_type != "permission_granted":
                        # Treat unexpected messages as denial
                        content_text = perm_msg.get("content", "")
                        if content_text.lower() in ("deny", "denied", "no", "skip", "n"):
                            await self._msg(f"⏭️ Skipped: `{cmd}`", "status")
                            continue
                        # Otherwise assume granted

                # Normalize LLM-guessed home paths in commands (bash only)
                if self._shell_name != "PowerShell":
                    cmd = re.sub(r'/home/[^/]+/', '~/', cmd)

                # Execute
                await self._terminal(f"$ {cmd}\r\n")
                result = await self._run_command_async(cmd)

                output_text = result["stdout"] or result["stderr"] or "(no output)"
                await self._terminal(output_text + "\r\n")

                if result["ok"]:
                    completed.append(desc)
                    continue

                # ── Error recovery ────────────────────────────────
                error_text = result["stderr"] or result["stdout"]
                await self._msg(
                    f"⚠️ Error detected, searching for a fix...\n```\n{error_text[:300]}\n```",
                    "status",
                )

                fix_cmd = await self._search_fix(error_text)
                if fix_cmd and fix_cmd != cmd:
                    await self._msg(f"🔧 Retrying with: `{fix_cmd}`", "status")

                    # Permission check on the fix command too
                    if _is_dangerous(fix_cmd):
                        await self._request_permission(fix_cmd, "Auto-generated fix command")
                        perm_msg = await recv_fn()
                        if perm_msg.get("type") == "permission_denied":
                            await self._msg(f"⏭️ Skipped fix: `{fix_cmd}`", "status")
                            await self._msg(f"❌ Step {i+1} failed.", "error")
                            continue

                    await self._terminal(f"$ {fix_cmd}\r\n")
                    retry = await self._run_command_async(fix_cmd)
                    retry_out = retry["stdout"] or retry["stderr"] or "(no output)"
                    await self._terminal(retry_out + "\r\n")

                    if retry["ok"]:
                        await self._msg("✅ Fix successful!", "status")
                        completed.append(desc)
                        continue

                # Give up on this step
                await self._msg(
                    f"❌ Step {i+1} failed after retry. Stopping execution.\n"
                    f"```\n{error_text[:400]}\n```",
                    "error",
                )
                break

            # ── Step 3: COMPLETION ────────────────────────────────
            summary_parts = [f"✅ {s}" for s in completed]
            summary = "## Completed Steps\n" + "\n".join(summary_parts) if summary_parts else "No steps completed."

            await self._send({
                "type": "agent_message",
                "content": summary,
                "style": "success",
            })
            await self._done()

        except Exception as exc:
            logger.error(f"[ROSAgent] Unhandled error: {exc}", exc_info=True)
            try:
                await self._msg(f"❌ Agent error: {exc}", "error")
                await self._done()
            except Exception:
                pass
