"""What this backend can serve today: feature flags, free capacity left, GPU state (TRD §5.4)."""

from fastapi import APIRouter

from services import features, gpu, quota

router = APIRouter(prefix="/api/features", tags=["features"])


@router.get("")
@router.get("/")
def get_features():
    return {"features": features.snapshot(), "quota": quota.snapshot(), "gpu": gpu.status()}
