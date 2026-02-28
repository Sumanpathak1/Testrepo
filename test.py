"""
FastAPI application for Course Summarizer.
"""
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
from pathlib import Path

from agents import OrchestratorAgent
from models import CourseInput, ProcessingJob, ProcessingStatus
from utils import app_logger
from config import settings

# Initialize FastAPI app
app = FastAPI(
    title="Course Summarizer API",
    description="AI-powered course content processor with multi-agent system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job storage (use Redis/DB in production)
jobs: Dict[str, ProcessingJob] = {}


class ProcessRequest(BaseModel):
    """Request model for processing a course."""
    course_input: CourseInput


class JobResponse(BaseModel):
    """Response model for job status."""
    job_id: str
    status: ProcessingStatus
    progress_percentage: float
    current_step: Optional[str] = None
    error_message: Optional[str] = None
    outputs: Optional[Dict[str, Any]] = None


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Course Summarizer API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "process": "/api/v1/process",
            "job_status": "/api/v1/jobs/{job_id}",
            "download": "/api/v1/download/{file_type}/{file_id}"
        }
    }


@app.post("/api/v1/process", response_model=JobResponse)
async def process_course(
    request: ProcessRequest,
    background_tasks: BackgroundTasks
):
    """
    Start processing a course.

    This endpoint starts an asynchronous job to process the course.
    Use the returned job_id to check status and retrieve results.
    """
    try:
        # Create job
        job_id = f"job_{hash(request.course_input.course_name)}_{len(jobs)}"
        job = ProcessingJob(
            id=job_id,
            course_id=request.course_input.course_name,
            status=ProcessingStatus.PENDING
        )

        jobs[job_id] = job

        # Start processing in background
        background_tasks.add_task(
            _process_course_task,
            job_id,
            request.course_input
        )

        app_logger.info(f"Started processing job: {job_id}")

        return JobResponse(
            job_id=job_id,
            status=job.status,
            progress_percentage=job.progress_percentage,
            current_step=job.current_step
        )

    except Exception as e:
        app_logger.error(f"Error starting job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str):
    """
    Get the status of a processing job.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    return JobResponse(
        job_id=job_id,
        status=job.status,
        progress_percentage=job.progress_percentage,
        current_step=job.current_step,
        error_message=job.error_message,
        outputs=job.outputs if job.status == ProcessingStatus.COMPLETED else None
    )


@app.get("/api/v1/jobs")
async def list_jobs():
    """
    List all processing jobs.
    """
    return {
        "jobs": [
            {
                "job_id": job.id,
                "course_id": job.course_id,
                "status": job.status.value,
                "progress": job.progress_percentage,
                "started_at": job.started_at.isoformat() if job.started_at else None
            }
            for job in jobs.values()
        ],
        "total": len(jobs)
    }


@app.delete("/api/v1/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete a job and its results.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    del jobs[job_id]

    return {"message": f"Job {job_id} deleted successfully"}


@app.get("/api/v1/download/{file_type}/{file_name}")
async def download_file(file_type: str, file_name: str):
    """
    Download a generated file.

    file_type: infographic, mindmap, video, etc.
    file_name: name of the file
    """
    # Construct file path
    file_path = settings.output_dir / file_name

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Determine media type
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".svg": "image/svg+xml",
        ".mp4": "video/mp4",
        ".pdf": "application/pdf",
        ".json": "application/json"
    }

    media_type = media_types.get(file_path.suffix, "application/octet-stream")

    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=file_name
    )


@app.get("/api/v1/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {
        "status": "healthy",
        "environment": settings.app_env,
        "llm_provider": settings.default_llm_provider
    }


async def _process_course_task(job_id: str, course_input: CourseInput):
    """
    Background task to process a course.
    """
    job = jobs[job_id]

    try:
        job.status = ProcessingStatus.IN_PROGRESS
        app_logger.info(f"Processing started for job: {job_id}")

        # Create orchestrator and process
        orchestrator = OrchestratorAgent()
        result = await orchestrator.execute(course_input.dict())

        # Update job with results
        job.status = ProcessingStatus.COMPLETED
        job.progress_percentage = 100
        job.outputs = result

        app_logger.info(f"Processing completed for job: {job_id}")

    except Exception as e:
        app_logger.error(f"Error processing job {job_id}: {e}")
        job.status = ProcessingStatus.FAILED
        job.error_message = str(e)


# WebSocket endpoint for real-time progress updates (optional)
from fastapi import WebSocket

@app.websocket("/ws/jobs/{job_id}")
async def websocket_job_progress(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint for real-time job progress updates.
    """
    await websocket.accept()

    try:
        while True:
            if job_id not in jobs:
                await websocket.send_json({"error": "Job not found"})
                break

            job = jobs[job_id]

            await websocket.send_json({
                "job_id": job_id,
                "status": job.status.value,
                "progress": job.progress_percentage,
                "current_step": job.current_step
            })

            # Exit if job is completed or failed
            if job.status in [ProcessingStatus.COMPLETED, ProcessingStatus.FAILED]:
                break

            await asyncio.sleep(1)  # Update every second

    except Exception as e:
        app_logger.error(f"WebSocket error: {e}")
    finally:
        await websocket.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True if settings.app_env == "development" else False
    )
