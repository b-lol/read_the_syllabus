
# anthropic — the official Python client for the Claude API
import anthropic
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL
# subprocess — runs external commands, used here to call pdftotext
import subprocess
# Path — for checking that the file exists
from pathlib import Path

# Below this many characters, treat the PDF as having no text layer
MIN_TEXT_LAYER_CHARS = 500

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

NAMES_PROMPT = """Below is the text of a set of lecture slides.

List every proper noun on the slides that a speech recogniser could misspell: names of people (researchers, authors, case-study subjects), and names of studies, tests, scales, institutions, and places.

Rules:
- Copy each name exactly as it is spelled on the slides, with the first name where the slides give one
- Only include names that appear on the slides
- Leave out technical terms and common English words
- Output one name per line and nothing else"""

def slides_to_text(pdf_path: str, work_dir: str) -> str:
    # Stop early on a wrong path, so it is not mistaken for a PDF with no text layer
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"Slides PDF not found: {pdf_path}")    
    
    # First choice: read the text stored inside the PDF. Exact spelling, instant.
    result = subprocess.run(
        ["pdftotext", pdf_path, "-"],
        capture_output=True,
        text=True
    )
    text = result.stdout.strip()

    if len(text) >= MIN_TEXT_LAYER_CHARS:
        print(f"Slides: text layer found ({len(text)} characters)")
        return text

    

    # Fallback: the PDF is images, so read it with the vision model
    print("Slides: no text layer, using the vision model")

    # Imported here, not at the top, so the vision model only loads if needed
    from steps.pdf_to_images import pdf_to_images
    from steps.images_to_text import images_to_text

    image_paths = pdf_to_images(pdf_path, output_dir=f"{work_dir}/pages")
    texts = images_to_text(image_paths, cache_dir=f"{work_dir}/text_cache")
    return "\f".join(texts)

def extract_names(slide_text: str, cache_path: str) -> list:
    # Reuse the saved names if these slides were already processed
    if Path(cache_path).exists():
        return Path(cache_path).read_text().splitlines()

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1500,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": f"{NAMES_PROMPT}\n\nSlides:\n\n{slide_text}"
            }
        ]
    )
    names = response.content[0].text.strip()

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cache_path).write_text(names)
    return names.splitlines()


def build_course_names(slides_folder: str, course: str) -> str:
    # One cached name file per slide PDF, merged into one list for the course
    names_dir = f"output/{course}/names"
    all_names = set()

    for pdf in sorted(Path(slides_folder).glob("*.pdf")):
        cache_path = f"{names_dir}/{pdf.stem}.txt"

        # Only read the PDF if its names are not cached yet
        if Path(cache_path).exists():
            names = extract_names("", cache_path)
        else:
            print(f"Extracting names from {pdf.name}")
            text = slides_to_text(str(pdf), work_dir=f"{names_dir}/{pdf.stem}_work")
            names = extract_names(text, cache_path)

        all_names.update(n.strip() for n in names if n.strip())

    print(f"Course name list: {len(all_names)} names")
    return ", ".join(sorted(all_names))

def split_slides(slide_text: str) -> list:
    # pdftotext puts a form feed character between pages, so each page is one slide
    return [s.strip() for s in slide_text.split("\f") if s.strip()]