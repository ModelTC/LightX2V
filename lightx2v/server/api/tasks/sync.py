from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ..deps import get_services
from .submission import run_image_task


async def _upload_sync_result(message, image):
    services = get_services()
    assert services.file_service is not None, "File service is not initialized"

    try:
        await services.file_service.upload_to_presigned_url(
            presigned_url=message.presigned_url,
            file_content=image.content,
            content_type=image.media_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"Failed to upload sync result to presigned URL: {str(e)}")

    return {
        "task_id": message.task_id,
        "task_status": "completed",
        "uploaded_to_presigned_url": True,
        "presigned_url": message.presigned_url,
    }


def create_router(request_type):
    router = APIRouter()

    image_responses = {f"image/{fmt}": {"schema": {"type": "string", "format": "binary"}} for fmt in ("png", "jpeg", "webp")}

    @router.post("/sync", responses={200: {"content": image_responses}})
    async def create_image_task_sync(
        request: Request,
        message: request_type,
        timeout_seconds: int = 600,
        poll_interval_seconds: float = 0.5,
    ):
        """Generate an image synchronously, returning encoded bytes or a presigned upload receipt."""
        if message.presigned_url and not message.presigned_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail=f"Invalid presigned_url: {message.presigned_url}")
        image, _ = await run_image_task(request, message, timeout_seconds=timeout_seconds, poll_interval_seconds=poll_interval_seconds)
        if message.presigned_url:
            return await _upload_sync_result(message, image)
        return Response(content=image.content, media_type=image.media_type, headers={"Content-Disposition": f'inline; filename="result.{image.image_format}"'})

    return router
