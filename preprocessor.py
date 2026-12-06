"""Document preprocessing: high-DPI PDF rasterization, skew correction, and illumination cleanup.

All operations execute 100% offline on the local CPU using PyMuPDF (`fitz`) and
OpenCV (`cv2`), producing crisp, level PNG pages optimized for math OCR and
subsequent geometric contour analysis.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 / 2.x
except ImportError:  # pragma: no cover
    import fitz

logger = logging.getLogger(__name__)


def _imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image via NumPy buffer so Unicode/accented paths work on Windows."""
    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    if raw_bytes.size == 0:
        return None
    return cv2.imdecode(raw_bytes, flags)


def _imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    """Write a PNG/image via cv2.imencode so Unicode/accented paths work on Windows."""
    ext = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)


def pdf_to_images(
    pdf_path: str | Path,
    dpi: int = 300,
    output_dir: str | Path | None = None,
) -> list[str]:
    """Convert all pages of a scanned PDF into high-resolution PNG files using PyMuPDF.

    Args:
        pdf_path: Path to the source PDF exam file.
        dpi: Target rasterization DPI (default 300 for sharp math subscripts/superscripts).
        output_dir: Optional directory for rendered PNGs; defaults to a temporary directory.

    Returns:
        Ordered list of absolute file paths to the generated PNG images.
    """
    source = Path(pdf_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"PDF file not found: {source}")

    if output_dir is None:
        target_dir = Path(tempfile.mkdtemp(prefix="scan_pages_"))
    else:
        target_dir = Path(output_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

    base_zoom = dpi / 72.0
    # Normalize oversized scanner media boxes (e.g., 2100x3200 pt PDFs) to A4-equivalent 300 DPI (~3600 px max edge)
    # while keeping standard A4 595x842 pt pages at exact target DPI.
    max_edge_px = max(1800.0, 3600.0 * (dpi / 300.0))
    image_paths: list[str] = []

    with fitz.open(source) as doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF contains zero pages: {source}")

        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            page_max_pt = max(float(page.rect.width), float(page.rect.height), 1.0)
            page_zoom = min(base_zoom, max_edge_px / page_max_pt)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(page_zoom, page_zoom), alpha=False)
            out_path = target_dir / f"{source.stem}_page_{page_index + 1:03d}.png"
            pixmap.save(str(out_path))
            image_paths.append(str(out_path))
            logger.debug(
                "Rendered page %d/%d (%dx%d px) -> %s",
                page_index + 1,
                doc.page_count,
                pixmap.width,
                pixmap.height,
                out_path,
            )

    return image_paths


def _estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 12.0) -> float:
    """Estimate page skew angle in degrees using probabilistic Hough line detection
    with a fallback to projection-profile variance maximization.

    Positive return values correspond to counter-clockwise rotation needed to
    level the document.
    """
    # Invert binary image so text lines and horizontal rule strokes are foreground.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    # Connect adjacent characters horizontally into coherent text-line bands.
    h, w = binary.shape
    kernel_w = max(25, w // 55)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(binary, horiz_kernel, iterations=1)

    edges = cv2.Canny(dilated, 50, 150, apertureSize=3)
    min_line_len = max(80, w // 8)
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 1800.0,  # 0.1 degree precision
        threshold=80,
        minLineLength=min_line_len,
        maxLineGap=20,
    )

    segments: list[tuple[float, float, float]] = []
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue
            if dx < 0:
                dx, dy = -dx, -dy
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if abs(angle) <= max_angle_deg:
                length = float(np.hypot(dx, dy))
                ymid = 0.5 * (y1 + y2)
                segments.append((angle, length, ymid))

    if len(segments) >= 5:
        # Length-weighted histogram mode (0.25 deg bins) + vertical page consensus
        # prevents slanted geometric lines on an Annexe page from rotating the scan.
        bin_step = 0.25
        bin_scores: dict[int, float] = {}
        for angle, length, _ in segments:
            bin_id = int(round(angle / bin_step))
            bin_scores[bin_id] = bin_scores.get(bin_id, 0.0) + length

        peak_bin = max(bin_scores, key=lambda b: bin_scores[b])
        peak_angle = peak_bin * bin_step
        inliers = [seg for seg in segments if abs(seg[0] - peak_angle) <= 1.0]
        if inliers:
            total_w = sum(seg[1] for seg in inliers)
            consensus_angle = sum(seg[0] * seg[1] for seg in inliers) / total_w
            vertical_bands = {min(9, max(0, int(seg[2] * 10 / max(h, 1)))) for seg in inliers}
            if abs(consensus_angle) > 0.5 and len(vertical_bands) < 3:
                return 0.0
            return float(consensus_angle)

    # Fallback only when page contains distributed text-line glyphs; otherwise a sparse
    # geometric Annexe figure with slanted polygon edges could trigger +/-12 deg tilt.
    nl, _, cc_stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    glyph_bands: set[int] = set()
    glyph_count = 0
    for cid in range(1, nl):
        cw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        cy = float(cc_stats[cid, cv2.CC_STAT_TOP]) + ch * 0.5
        if 8 <= ch <= 75 and 4 <= cw <= 90:
            glyph_count += 1
            glyph_bands.add(min(9, max(0, int(cy * 10 / max(h, 1)))))
    if glyph_count < 15 or len(glyph_bands) < 3:
        return 0.0

    # Coarse-to-fine horizontal projection variance scoring on downscaled image.
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(binary, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    best_angle = 0.0
    best_score = -1.0
    sh, sw = small.shape
    center = (sw / 2.0, sh / 2.0)

    for candidate in np.linspace(-max_angle_deg, max_angle_deg, 49):
        rot_mat = cv2.getRotationMatrix2D(center, float(candidate), 1.0)
        rotated = cv2.warpAffine(
            small, rot_mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0
        )
        row_sums = np.sum(rotated, axis=1, dtype=np.float64)
        score = float(np.var(row_sums))
        if score > best_score:
            best_score = score
            best_angle = float(candidate)

    return best_angle


def _rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate an image smoothly while preserving crisp paper-white borders."""
    if abs(angle_deg) < 0.15:
        return image

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos_val = abs(rot_matrix[0, 0])
    sin_val = abs(rot_matrix[0, 1])
    new_w = int((h * sin_val) + (w * cos_val))
    new_h = int((h * cos_val) + (w * sin_val))

    rot_matrix[0, 2] += (new_w / 2.0) - center[0]
    rot_matrix[1, 2] += (new_h / 2.0) - center[1]

    border_val = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image,
        rot_matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _normalize_illumination_and_contrast(
    image: np.ndarray,
    clahe_clip_limit: float = 2.0,
) -> np.ndarray:
    """Remove uneven scanner shadows and gently boost ink legibility without
    destroying thin vector arrows, fraction bars, or geometric construction lines.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Estimate low-frequency illumination field (page shadows/vignetting).
    kernel_size = max(31, (min(gray.shape[:2]) // 35) | 1)
    dilated_bg = cv2.dilate(
        gray,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
    )
    background = cv2.medianBlur(dilated_bg, kernel_size)
    background = np.maximum(background, 1)

    # Divide original luminance by estimated paper background to flatten shadows.
    normalized = np.clip((gray.astype(np.float32) / background.astype(np.float32)) * 255.0, 0, 255).astype(
        np.uint8
    )

    # Apply mild CLAHE for local ink crispness without introducing hard binarization artifacts.
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(normalized)

    # Gentle bilateral denoise preserves sharp mathematical symbols and grid ticks.
    cleaned = cv2.bilateralFilter(enhanced, d=5, sigmaColor=25, sigmaSpace=25)
    return cleaned


def clean_and_deskew(
    image_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    max_skew_angle_deg: float = 12.0,
    clahe_clip_limit: float = 2.0,
) -> str:
    """Detect scan skew, level the page, remove shadows, and save a cleaned PNG.

    Args:
        image_path: Path to the raw scanned page image.
        output_dir: Directory for cleaned output; defaults to the source image directory.
        max_skew_angle_deg: Guardrail preventing erroneous large rotations.
        clahe_clip_limit: Strength of adaptive contrast enhancement.

    Returns:
        Absolute file path to the cleaned and deskewed PNG image.
    """
    source = Path(image_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Image file not found: {source}")

    raw_img = _imread_unicode(source, cv2.IMREAD_COLOR)
    if raw_img is None:
        raise ValueError(f"OpenCV failed to decode image: {source}")

    gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    skew_angle = _estimate_skew_angle(gray, max_angle_deg=max_skew_angle_deg)
    logger.debug("Estimated skew angle for %s: %.2f deg", source.name, skew_angle)

    leveled = _rotate_image(raw_img, skew_angle)
    cleaned = _normalize_illumination_and_contrast(
        leveled, clahe_clip_limit=clahe_clip_limit
    )

    target_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else source.parent
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = target_dir / f"{source.stem}_cleaned.png"

    success = _imwrite_unicode(cleaned_path, cleaned)
    if not success:
        raise IOError(f"Failed to write cleaned image to {cleaned_path}")

    return str(cleaned_path)


def ingest_input_pages(
    input_path: str | Path,
    *,
    dpi: int = 300,
    work_dir: str | Path,
) -> list[str]:
    """Accept a PDF, single image, or directory of images and return ordered page PNGs."""
    source = Path(input_path).expanduser().resolve()
    work = Path(work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        images = sorted(
            str(p)
            for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No supported image files found in directory: {source}")
        return images

    if source.suffix.lower() == ".pdf":
        return pdf_to_images(source, dpi=dpi, output_dir=work / "raw_pages")

    if source.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
        return [str(source)]

    raise ValueError(
        f"Unsupported input format '{source.suffix}'. Provide a PDF, image, or image directory."
    )
