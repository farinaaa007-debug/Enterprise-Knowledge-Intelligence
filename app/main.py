from fastapi import FastAPI
from app.api.routes import router


app = FastAPI(
    title="Enterprise Knowledge Intelligence",
    description="Document-based Knowledge Intelligence API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Enterprise Knowledge Intelligence API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


app.include_router(router, prefix="/api")