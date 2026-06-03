"""
backend/ros/ros_router.py

WebSocket endpoint for the ROS Workspace agent.
Route: GET /ws/ros
"""

import json
import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.ros.ros_agent import ROSAgent

logger = logging.getLogger("rovix.ros_router")

router = APIRouter()


@router.websocket("/ws/ros")
async def ros_workspace_ws(ws: WebSocket):
    """
    Handles the full lifecycle of a ROS agent WebSocket session.
    - Accept connection
    - Start ROSAgent session
    - Relay messages between frontend and agent
    - Handle disconnect cleanly
    """
    await ws.accept()
    logger.info("[ROS-WS] Client connected")

    # Queue for incoming frontend messages that the agent needs to read
    inbox: asyncio.Queue = asyncio.Queue()

    # ── send / recv helpers ──────────────────────────────────────
    async def send_json(msg: dict):
        """Send a JSON message to the frontend. Silently drops on closed socket."""
        try:
            await ws.send_text(json.dumps(msg))
        except Exception:
            pass

    async def recv_json() -> dict:
        """
        Wait for the next message from the frontend (via the inbox queue).
        This is called by the agent when it needs user input (e.g. permission).
        """
        return await inbox.get()

    # ── Create agent ─────────────────────────────────────────────
    try:
        agent = ROSAgent(send_fn=send_json)
    except EnvironmentError as exc:
        await send_json({"type": "agent_message", "content": f"❌ {exc}", "style": "error"})
        await ws.close()
        return

    # ── Main receive loop ────────────────────────────────────────
    agent_task: asyncio.Task | None = None

    try:
        while True:
            raw = await ws.receive_text()

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await send_json({
                    "type": "agent_message",
                    "content": "⚠️ Invalid JSON received.",
                    "style": "error",
                })
                continue

            msg_type = msg.get("type", "")

            # If an agent task is running and waiting for input, forward to inbox
            if agent_task and not agent_task.done():
                await inbox.put(msg)
                continue

            # New user request — start agent flow
            if msg_type == "user_message":
                user_text = msg.get("content", "").strip()
                if not user_text:
                    continue
                logger.info(f"[ROS-WS] New request: {user_text[:100]!r}")
                agent_task = asyncio.create_task(
                    agent.handle_message(user_text, recv_fn=recv_json)
                )
            else:
                await send_json({
                    "type": "agent_message",
                    "content": "Send a message to start a ROS workspace session.",
                    "style": "status",
                })

    except WebSocketDisconnect:
        logger.info("[ROS-WS] Client disconnected")
    except Exception as exc:
        logger.error(f"[ROS-WS] Unexpected error: {exc}", exc_info=True)
        try:
            await send_json({"type": "agent_message", "content": f"❌ Server error: {exc}", "style": "error"})
        except Exception:
            pass
    finally:
        # Cancel any running agent task
        if agent_task and not agent_task.done():
            agent_task.cancel()
            try:
                await agent_task
            except (asyncio.CancelledError, Exception):
                pass
        logger.info("[ROS-WS] Session cleaned up")
