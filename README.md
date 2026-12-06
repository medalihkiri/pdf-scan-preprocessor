# pdf-scan-preprocessor

Offline Python CLI and library for high-DPI PDF rasterization, automatic skew correction, shadow removal, and contrast normalization before OCR.

## Features

- **PDF Rasterization (`PyMuPDF`)**: Renders PDF pages at target DPI (default `300`) with longest-edge clamping (`<= 3,600 px`) to prevent RAM spikes on oversized scans.
- **Consensus Skew Correction (`OpenCV`)**: Combines Hough line detection and projection-profile variance to deskew crooked pages (`<= 12°`).
- **Shadow Removal & CLAHE**: Background illumination division, local CLAHE contrast enhancement, and gentle bilateral denoising.
- **Windows Unicode Path Safe**: Uses `np.fromfile` / `cv2.imencode` for non-ASCII paths.

## How to Use

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. CLI

```bash
# Rasterize a PDF, deskew pages, and write cleaned PNGs
python cli.py ./document.pdf -o ./cleaned_pages --dpi 300

# Process an existing folder of scanned images
python cli.py ./scans_folder -o ./cleaned_pages --max-skew 12 --clahe 2.0
```

### 3. Python API

```python
from preprocessor import ingest_input_pages, clean_and_deskew

pages = ingest_input_pages("document.pdf", dpi=300, work_dir="./work")
cleaned = [clean_and_deskew(p, output_dir="./cleaned") for p in pages]
```
