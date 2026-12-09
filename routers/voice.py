"""T1/T2: POST /api/voice/transcribe (multipart "audio") -> {text, language, duration, model}."""

from fastapi import APIRouter, File, Header, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from services import features, voice
from services.limits import check_and_count

router = APIRouter(prefix="/api/voice", tags=["voice"])


@router.post("/transcribe")
async def transcribe(request: Request, audio: UploadFile = File(...), x_client_id: str | None = Header(None)):
    if not features.enabled("voice"):
        raise HTTPException(404, "Voice input is turned off")
    check_and_count("voice", x_client_id, request.client.host if request.client else None)
    data = await audio.read(voice.MAX_BYTES + 1)
    try:
        return await run_in_threadpool(voice.transcribe, data, audio.filename or "question.webm")
    except voice.VoiceError as e:
        raise HTTPException(e.status, str(e)) from e
