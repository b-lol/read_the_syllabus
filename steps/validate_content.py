# Path — for handling file and directory paths
from pathlib import Path
# pdfinfo_from_path — reads PDF metadata, including page count, without rendering
from pdf2image.pdf2image import pdfinfo_from_path

# A text file smaller than this likely means extraction failed for that page
MIN_TEXT_CHARS = 20


class ValidationError(Exception):
    # Raised when a lecture's extracted content fails integrity checks
    pass


def validate_extraction(pdf_file: str, pages_dir: str, text_cache_dir: str) -> None:
    # Count the pages the source PDF actually has
    info = pdfinfo_from_path(pdf_file)
    pdf_pages = info["Pages"]

    # Count what each stage produced
    image_count = len(list(Path(pages_dir).glob("*.png")))
    text_files = sorted(Path(text_cache_dir).glob("*.txt"))
    text_count = len(text_files)

    print(f"  Validation: {pdf_pages} PDF pages, {image_count} images, {text_count} text files")

    # Check 1 — all three counts must agree
    if not (pdf_pages == image_count == text_count):
        raise ValidationError(
            f"Count mismatch: PDF has {pdf_pages} pages, "
            f"but found {image_count} images and {text_count} text files"
        )

    # Check 2 — no extracted page should be suspiciously empty
    empty_pages = []
    for text_file in text_files:
        if len(text_file.read_text().strip()) < MIN_TEXT_CHARS:
            empty_pages.append(text_file.name)

    if empty_pages:
        raise ValidationError(
            f"{len(empty_pages)} page(s) extracted almost no text: {empty_pages[:5]}"
        )

    print("  Validation passed")