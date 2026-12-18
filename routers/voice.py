"""T1/T2: POST /api/voice/transcribe (multipart "audio", optional "doc_id") -> {text, language, duration, model}."""

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from models.database import Document, get_db
from services import features, vocabulary, voice
from services.access import readable_by
from services.limits import check_and_count

router = APIRouter(prefix="/api/voice", tags=["voice"])


@router.post("/transcribe")
async def transcribe(request: Request, audio: UploadFile = File(...), doc_id: str | None = Form(None),
                     x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    if not features.enabled("voice"):
        raise HTTPException(404, "Voice input is turned off")
    check_and_count("voice", x_client_id, request.client.host if request.client else None)
    data = await audio.read(voice.MAX_BYTES + 1)
    # Bias recognition toward the open document's own terms (only for documents this client can see).
    prompt = None
    if doc_id:
        doc = db.query(Document).filter(Document.id == doc_id, readable_by(x_client_id)).first()
        if doc:
            prompt = vocabulary.document_prompt(doc.id, doc.filename)
    try:
        return await run_in_threadpool(voice.transcribe, data, audio.filename or "question.webm", prompt)
    except voice.VoiceError as e:
        raise HTTPException(e.status, str(e)) from e
