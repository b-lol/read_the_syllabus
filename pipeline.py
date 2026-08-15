# Import each step of the pipeline
from steps.pdf_to_images import pdf_to_images
from steps.images_to_text import images_to_text
from steps.structure_content import structure_content
from steps.annotate import annotate
from steps.render import render
from steps.validate_content import validate_extraction
# Path — for handling file and directory paths
from pathlib import Path
# time — for tracking how long each step takes
import time
# datetime — for recording when the pipeline was run
from datetime import datetime

def run_pipeline(pdf_file: str, course: str) -> str:
    # Extract lecture name from PDF filename
    lecture = Path(pdf_file).stem.lower().replace(" ", "_").replace("-", "_")
    print(f"\nLecture name: {lecture}")

    # Build the base output directory for this specific lecture
    base_dir = f"output/{course}/{lecture}"

    # Track timing for each step
    timings = {}
    total_start = time.time()

    # Step 1 — render each PDF page as an image
    print("\nStep 1: PDF → images")
    start = time.time()
    image_paths = pdf_to_images(pdf_file, output_dir=f"{base_dir}/pages")
    timings["Step 1 (PDF → images)"] = time.time() - start

    # Step 2 — extract text from each image using the vision model
    print("\nStep 2: images → text")
    start = time.time()
    texts = images_to_text(image_paths, cache_dir=f"{base_dir}/text_cache")
    timings["Step 2 (images → text)"] = time.time() - start
    # Validate extraction integrity before spending API credits on Steps 3-5
    validate_extraction(pdf_file, f"{base_dir}/pages", f"{base_dir}/text_cache")

    # Step 3 — send text to Claude to remove noise and restructure into logical topics
    print("\nStep 3: structuring content")
    start = time.time()
    sections = structure_content(texts, cache_dir=f"{base_dir}/structured")
    timings["Step 3 (structure)"] = time.time() - start

    # Step 4 — annotate each section with expanded concepts and filled in gaps
    print("\nStep 4: annotating")
    start = time.time()
    annotated = annotate(sections, cache_dir=f"{base_dir}/annotated")
    timings["Step 4 (annotate)"] = time.time() - start

    # Step 5 — render everything into a single markdown file
    print("\nStep 5: rendering markdown")
    start = time.time()
    output_path = render(annotated, output_path=f"{base_dir}/{lecture}.md", title=f"{course} - {lecture}")
    timings["Step 5 (render)"] = time.time() - start

    total_time = time.time() - total_start

    # Build the log content
    log_lines = [
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"PDF: {pdf_file}",
        f"Course: {course}",
        f"Lecture: {lecture}",
        ""
    ]
    for step, duration in timings.items():
        log_lines.append(f"{step}: {duration:.2f}s")
    log_lines.append(f"Total: {total_time:.2f}s")

    log_content = "\n".join(log_lines)

    # Print to terminal
    print("\n--- Pipeline Summary ---")
    print(log_content)

    # Save to log file
    log_path = f"{base_dir}/pipeline_log.txt"
    with open(log_path, "w") as f:
        f.write(log_content)

    print(f"\nLog saved to {log_path}")
    print(f"Done! Notes saved to {output_path}")
    
    return output_path