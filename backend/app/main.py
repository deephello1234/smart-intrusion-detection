from contextlib import asynccontextmanager
import asyncio
import cv2

from fastapi import FastAPI, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.api.intrusion import router as intrusion_router
from app.api.websocket import connect, disconnect
from app.database import engine
from app.models.intrusion_event import Base
from app.services.video_processor import process_video
from app.services import camera
import os

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Wait for PostgreSQL
    while True:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            Base.metadata.create_all(bind=engine)

            print("✅ Database connected")
            break

        except Exception as e:
            print("Waiting for database...", e)
            await asyncio.sleep(2)

    # Start background video processing
    asyncio.create_task(
        process_video(0)   # Change to RTSP URL or video file if needed
    )

    print("✅ Video processor started")

    yield

    print("Shutting down...")


app = FastAPI(
    title="Smart Intrusion Detection",
    lifespan=lifespan,
)

app.include_router(intrusion_router)
os.makedirs("snapshots", exist_ok=True)
os.makedirs("clips", exist_ok=True)

app.mount(
    "/snapshots",
    StaticFiles(directory="snapshots"),
    name="snapshots",
)

app.mount(
    "/clips",
    StaticFiles(directory="clips"),
    name="clips",
)



@app.get("/")
def home():
    return {
        "status": "running",
        "service": "Smart Intrusion Detection",
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):

    await connect(websocket)

    try:
        while True:
            await websocket.receive_text()

    except Exception:
        await disconnect(websocket)


def generate_frames():

    import time

    while True:

        if camera.latest_frame is None:
            time.sleep(0.01)
            continue

        success, buffer = cv2.imencode(
            ".jpg",
            camera.latest_frame,
        )

        if not success:
            time.sleep(0.01)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )

@app.get("/video")
def video_feed():

    return StreamingResponse(
        generate_frames(),
        media_type=(
            "multipart/x-mixed-replace;"
            " boundary=frame"
        ),
    )