"""What this backend can serve today: feature flags, free capacity left, GPU state (TRD §5.4)."""

from fastapi import APIRouter

from services import accounts, features, gpu, persistence, quota

router = APIRouter(prefix="/api/features", tags=["features"])


@router.get("")
@router.get("/")
def get_features():
    flags = features.snapshot()
    if flags.get("accounts"):
        flags["accounts"] = accounts.enabled()        # A1 needs the secret it shares with the web app
    return {"features": flags, "quota": quota.snapshot(), "gpu": gpu.status(), "retention_days": persistence.keeps_for()}
