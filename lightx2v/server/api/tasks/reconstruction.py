from fastapi import APIRouter, HTTPException

from ...schema import ReconstructionTaskRequest, TaskResponse
from ...task_manager import task_manager

router = APIRouter()


@router.post("/", response_model=TaskResponse)
async def create_reconstruction_task(message: ReconstructionTaskRequest):
    try:
        task_id = task_manager.create_task(message)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return TaskResponse(
        task_id=task_id,
        task_status="pending",
        save_result_path=message.save_result_path,
    )
