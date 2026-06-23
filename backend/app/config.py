from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    # Database
    DATABASE_URL: str = (
        "postgresql://postgres:postgres@db:5432/intrusion"
    )

    # Camera
    CAMERA_SOURCE: str = "0"

    # Storage
    SNAPSHOT_DIR: str = "storage/snapshots"
    VIDEO_DIR: str = "storage/videos"

    # YOLO
    YOLO_MODEL: str = "yolov8n.pt"

    class Config:
        env_file = ".env"


settings = Settings()