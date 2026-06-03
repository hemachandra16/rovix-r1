"""
Minimal FastAPI server for testing the ROS Workspace agent.
Only exposes the /ws/ros WebSocket endpoint + CORS for the frontend.
"""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.ros.ros_router import router as ros_router

# ── Logging ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-5s  %(name)s  %(message)s",
)
logger = logging.getLogger("rovix.test_server")

# ── App ──
app = FastAPI(title="Rovix R1 — ROS Agent Test Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ros_router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "ros-agent-test"}


logger.info("✅ ROS Agent test server ready. WebSocket at /ws/ros")
