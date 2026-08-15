from steps.validate_content import ValidationError

# pipeline — core pipeline logic shared between single and batch processing
from pipeline import run_pipeline
# Path — for handling file and directory paths
from pathlib import Path
# os — for listing files in a directory
import os

# Ask for course name
course = input("Which course is this for? (e.g. CPSC310) ")

# Ask if processing multiple files
multiple = input("Are you processing multiple PDFs? (y/n) ").strip().lower()

if multiple == "y":
    # Batch mode — process all PDFs in a folder
    folder = os.path.expanduser(input("Path to folder containing PDFs: ").strip())
    pdfs = sorted([f for f in os.listdir(folder) if f.endswith(".pdf")])
    
    if not pdfs:
        print("No PDF files found in that folder.")
    else:
        print(f"\nFound {len(pdfs)} PDFs: {pdfs}")
        failed = []
        for pdf in pdfs:
            pdf_path = os.path.join(folder, pdf)
            print(f"\n{'='*50}")
            print(f"Processing: {pdf}")
            print(f"{'='*50}")
            try:
                run_pipeline(pdf_path, course)
            except ValidationError as e:
                print(f"\n  SKIPPED {pdf}: {e}")
                failed.append(pdf)

        # Report anything that failed so it does not go unnoticed
        if failed:
            print(f"\n{'='*50}")
            print(f"{len(failed)} lecture(s) failed validation:")
            for pdf in failed:
                print(f"  - {pdf}")
        else:
            print("\nAll lectures processed and validated successfully.")
else:
    # Single mode
    pdf_file = os.path.expanduser(input("PDF filename (must be in the project root): ").strip())
    try:
        run_pipeline(pdf_file, course)
    except ValidationError as e:
        print(f"\nValidation failed: {e}")