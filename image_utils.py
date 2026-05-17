"""Image utility functions — no heavy dependencies, safe to import standalone."""
from io import BytesIO

from fastapi import HTTPException
from PIL import Image


def strip_exif(data: bytes, content_type: str) -> bytes:
    """Re-encode image without EXIF/GPS/IPTC metadata.
    Raises HTTP 400 if Pillow cannot decode the image."""
    fmt_map = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
    fmt = fmt_map.get(content_type, "JPEG")
    try:
        img = Image.open(BytesIO(data))
        img.load()  # force full decode so truncated files fail here
    except Exception:
        raise HTTPException(400, "La imagen está corrupta o no se puede procesar.")
    if fmt == "JPEG" and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    out = BytesIO()
    save_kwargs: dict = {"format": fmt}
    if fmt == "JPEG":
        save_kwargs["quality"] = 90
        save_kwargs["subsampling"] = 0
    img.save(out, **save_kwargs)
    return out.getvalue()
