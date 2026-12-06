import argparse
from pathlib import Path
from preprocessor import clean_and_deskew, ingest_input_pages


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rasterize PDFs and deskew/normalize scanned page images."
    )
    parser.add_argument("input", help="Path to a PDF, image file, or image directory.")
    parser.add_argument(
        "-o", "--output", default="./cleaned_pages", help="Output directory."
    )
    parser.add_argument("--dpi", type=int, default=300, help="PDF rasterization DPI.")
    parser.add_argument(
        "--max-skew", type=float, default=12.0, help="Max deskew angle in degrees."
    )
    parser.add_argument(
        "--clahe", type=float, default=2.0, help="CLAHE contrast clip limit."
    )
    args = parser.parse_args()

    out_dir = Path(args.output).resolve()
    raw_pages = ingest_input_pages(args.input, dpi=args.dpi, work_dir=out_dir)

    cleaned = []
    for page in raw_pages:
        result = clean_and_deskew(
            page,
            output_dir=out_dir,
            max_skew_angle_deg=args.max_skew,
            clahe_clip_limit=args.clahe,
        )
        cleaned.append(result)
        print(f"[OK] {Path(result).name}")

    print(f"Processed {len(cleaned)} page(s) -> {out_dir}")


if __name__ == "__main__":
    main()
