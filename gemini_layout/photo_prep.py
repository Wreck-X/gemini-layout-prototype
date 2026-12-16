"""A photo goes through the same steps the margati upload form runs, using margati-AI's own code:

1. upright: EXIF orientation applied, then POST /uploads/image-orientation's check (one flash-lite call
   on a 768px JPEG copy), turned only when its confidence is at least 0.6, as the form does;
2. scan: POST /uploads/image-deskew's `deskew_image` (OpenCV: page corners, flatten, crop to text,
   level, even paper). When it returns nothing the photo stays as it is, as in the form.

The form also lets a student switch back to the original photo or place the four corners by hand
(/uploads/image-flatten); this does what happens when they accept the automatic result.

margati-AI is imported from MARGATI_AI_DIR (default ../margati-AI). Its config comes from CONFIG_PATH,
set here from MARGATI_AI_CONFIG when unset.
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple

from PIL import Image, ImageOps

_ROOT = Path(os.environ.get("MARGATI_AI_DIR", Path(__file__).resolve().parents[2] / "margati-AI"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if not os.environ.get("CONFIG_PATH") and os.environ.get("MARGATI_AI_CONFIG"):
    os.environ["CONFIG_PATH"] = os.environ["MARGATI_AI_CONFIG"]

# The form's numbers (margati-web src/features/upload/lib/assignment-image.ts).
ORIENTATION_CHECK_MAX_SIDE = 768
ORIENTATION_CHECK_JPEG_QUALITY = 80
MIN_AUTO_ROTATE_CONFIDENCE = 0.6
JPEG_QUALITY = 92


def _jpeg(img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


async def prepare_photo(data: bytes, filename: str = "photo.jpg") -> Tuple[bytes, Dict[str, Any]]:
    """The photo as the form would submit it after its automatic steps, and what each step did."""
    from src.lib.image_deskew import deskew_image
    from src.modules.file_upload.image_orientation_controller import (
        ImageOrientationRequest,
        image_orientation_controller,
    )

    info: Dict[str, Any] = {}
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")

    small = img.copy()
    small.thumbnail((ORIENTATION_CHECK_MAX_SIDE, ORIENTATION_CHECK_MAX_SIDE))
    try:
        guess = await image_orientation_controller(
            SimpleNamespace(state=SimpleNamespace(request_id=None)),
            ImageOrientationRequest(filename=filename, mime_type="image/jpeg",
                                    data=base64.b64encode(_jpeg(small, ORIENTATION_CHECK_JPEG_QUALITY)).decode()),
        )
        turns = guess.quarter_turns % 4
        info["orientation"] = {"quarter_turns": turns, "confidence": guess.confidence,
                               "applied": bool(turns and guess.confidence >= MIN_AUTO_ROTATE_CONFIDENCE)}
        if info["orientation"]["applied"]:
            img = img.rotate(-90 * turns, expand=True)  # clockwise
    except Exception as exc:  # noqa: BLE001 - the form leaves the photo as it is when the check fails
        info["orientation"] = {"error": str(exc), "applied": False}

    upright = _jpeg(img, JPEG_QUALITY)
    scanned = deskew_image(upright, filename, "image/jpeg")
    info["deskew"] = scanned.method if scanned else "none"
    return (scanned.image.data if scanned else upright), info
