# audio_to_text — transcribes a lecture recording with faster-whisper
from steps.audio_to_text import audio_to_text
# structure_transcript — cleans and organizes a raw transcript
from steps.structure_transcript import structure_transcript
# annotate and render — shared with the slides pipeline, unchanged
from steps.annotate import annotate
from steps.render import render
from pathlib import Path
import time
from datetime import datetime
# build_course_names — correctly spelled names from the course slides
from steps.slide_terms import build_course_names, slides_to_text

# verify — checks annotations against the source and corrects errors
from steps.verify import verify


def run_audio_pipeline(audio_file: str, course: str, initial_prompt: str = None, slides_file: str = None) -> str:
    # Derive the lecture name from the audio filename
    lecture = Path(audio_file).stem.lower().replace(" ", "_").replace("-", "_")
    print(f"\nLecture name: {lecture}")

    base_dir = f"output/{course}/{lecture}"

    timings = {}
    total_start = time.time()

    # Step 1 — transcribe audio to timestamped text segments
    print("\nStep 1: audio → transcript")
    start = time.time()
    segments = audio_to_text(audio_file, cache_dir=f"{base_dir}/transcript",
                             initial_prompt=initial_prompt)
    timings["Step 1 (transcribe)"] = time.time() - start

    # Step 2 — clean and organize the transcript into topics
    print("\nStep 2: structuring transcript")
    start = time.time()

    # Guard: chunks built in one mode must not be reused in the other
    mode = "slides" if slides_file else "audio"
    structured_dir = Path(f"{base_dir}/structured")
    mode_file = structured_dir / "mode.txt"
    if structured_dir.exists() and any(structured_dir.glob("chunk_*.txt")):
        built = mode_file.read_text() if mode_file.exists() else "audio"
        if built != mode:
            raise RuntimeError(
                f"{structured_dir} was built in '{built}' mode. Delete the structured, "
                f"annotated, and verified folders in {base_dir} to rebuild in '{mode}' mode."
            )

    # This lecture's slides are the skeleton. Names come from every PDF in the same folder.
    name_list = None
    slide_text = None
    if slides_file:
        slide_text = slides_to_text(slides_file, work_dir=f"{base_dir}/slides")
        name_list = build_course_names(str(Path(slides_file).parent), course)

    sections, summaries = structure_transcript(
        segments, cache_dir=f"{base_dir}/structured",
        name_list=name_list,
    )
    mode_file.write_text(mode)

    timings["Step 2 (structure)"] = time.time() - start

    # Step 3 — annotate, using the same prompt as the slides pipeline
    print("\nStep 3: annotating")
    start = time.time()
    annotated = annotate(sections, cache_dir=f"{base_dir}/annotated", summaries=summaries)
    timings["Step 3 (annotate)"] = time.time() - start

    # Step 4 — check the annotations against the source and correct errors
    print("\nStep 4: verifying")
    start = time.time()
    verified = verify(sections, annotated, cache_dir=f"{base_dir}/verified")
    timings["Step 4 (verify)"] = time.time() - start

    # Step 5 — render to a single markdown file
    print("\nStep 5: rendering markdown")
    start = time.time()
    output_path = render(verified, output_path=f"{base_dir}/{lecture}.md",
                         title=f"{course} - {lecture}")
    timings["Step 5 (render)"] = time.time() - start

    total_time = time.time() - total_start

    log_lines = [
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Audio: {audio_file}",
        f"Course: {course}",
        f"Lecture: {lecture}",
        f"Segments: {len(segments)}",
        ""
    ]
    for step, duration in timings.items():
        log_lines.append(f"{step}: {duration:.2f}s")
    log_lines.append(f"Total: {total_time:.2f}s")

    log_content = "\n".join(log_lines)
    print("\n--- Pipeline Summary ---")
    print(log_content)

    Path(f"{base_dir}/pipeline_log.txt").write_text(log_content)

    print(f"\nDone! Notes saved to {output_path}")
    return output_path
