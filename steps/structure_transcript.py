# anthropic — the official Python client for the Claude API
import anthropic
# Path — for handling file and directory paths
from pathlib import Path
# Import our config values
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

from utils import chunk_by_segments

# re — regular expressions, used to read slide numbers out of Claude's reply
import re
from steps.slide_terms import split_slides


client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

TRANSCRIPT_PROMPT = """You are processing a raw transcript of a university lecture into organized study notes.

Transcripts are messy in ways slides are not. Please:

1. Remove course logistics, personal asides, land acknowledgements, and anything unrelated to the subject matter
2. Collapse repetition. Lecturers often restate the same point several times, so keep the clearest formulation and drop the rest
3. Drop abandoned sentences, false starts, and filler
4. PRESERVE emphasis cues. Where the lecturer flags something as important, commonly misunderstood, or likely to appear on an exam, keep that signal explicitly and mark it clearly
5. Group the content into logical topics and give each a clear heading, since the transcript has none
6. Keep all substantive content intact. Do not summarize away detail

Keep timestamps where they mark the start of a new topic, so the notes can be traced back to the recording."""

# Marker that separates the notes from the section summary in Claude's reply
SUMMARY_MARKER = "===SUMMARY==="

CONTEXT_RULES = """You will also be given a summary of the earlier sections of this lecture.

- Use it to recognise when this section continues a study, example, or definition that started earlier, and connect the two
- Do not repeat material the summary shows was already covered
- If this section ends partway through a study or argument, say so in one line. Do not guess the rest

After the notes, write a line containing only ===SUMMARY=== and then summarise THIS section in under 120 words: topics covered, terms defined and how they were defined, and anything left unfinished at the end."""

NAME_RULES = """Names that appear on the course slides, spelled correctly:

{names}

If a name in the transcript is a misspelling of a name on this list, write it with the list's spelling. Only do this when the context makes clear it is the same person, study, or place. Do not add names from the list that the lecturer did not say."""

SLIDE_RULES = """Below are the slides the lecturer covers in this section of the lecture. Use them as the skeleton of the notes.

- Use each slide's title as a heading, in slide order
- Under each heading, merge the slide content and what the lecturer said into one set of notes. Where the lecturer repeats the slide, write the point once
- Where the slide and the lecturer differ on a number, a name, or a spelling, use the slide's version
- If the lecturer says something that belongs to no slide, put it under the heading "Not on slides", at the point where it was said
- If the summary shows the previous section stopped partway through a slide, continue under that same heading

SLIDES FOR THIS SECTION:

{slides}"""

RANGE_PROMPT = """Below are the pages of a lecture slide handout, each starting with a marker like <<PAGE 7>>, followed by one section of the lecture transcript.

Reply with the first and last PAGE the lecturer talks about in this section.

- Use only the numbers in the <<PAGE n>> markers. The slide text contains its own printed slide numbers. Ignore those
- The lecturer goes through the pages in order. This section starts at PAGE {start} or later
- Count only pages the lecturer discusses in this section
- Reply in exactly this form and nothing else:
FIRST: PAGE <number>
LAST: PAGE <number>"""

def find_slide_range(chunk: str, slides: list, start: int) -> tuple:
    numbered = "\n\n".join(f"<<PAGE {n + 1}>>\n{s}" for n, s in enumerate(slides))

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=50,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": (
                    f"{RANGE_PROMPT.format(start=start)}\n\n"
                    f"SLIDES:\n\n{numbered}\n\nTRANSCRIPT SECTION:\n\n{chunk}"
                )
            }
        ]
    )

    # Pull the two numbers out of the reply
    numbers = re.findall(r"PAGE\s*(\d+)", response.content[0].text)
    if len(numbers) < 2:
        # Could not read a range, so use the next ten slides and say so
        print("  WARNING: slide range not readable, using the next 10 slides")
        first, last = start, start + 9
    else:
        first, last = int(numbers[0]), int(numbers[1])

    # Keep the range inside the deck, with first no later than last
    first = max(1, min(first, len(slides)))
    last = max(first, min(last, len(slides)))
    return first, last

def structure_transcript(segments: list, cache_dir: str, name_list: str = None, slide_text: str = None) -> tuple:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    structured_sections = []
    # One short summary per chunk, passed forward to later chunks
    summaries = []
    chunks = chunk_by_segments(segments)

    # Optional block of correctly spelled names from the course slides
    names_block = ""
    if name_list:
        names_block = "\n\n" + NAME_RULES.format(names=name_list)

    # The deck as a numbered list, and a record of which slides have been covered
    slides = split_slides(slide_text) if slide_text else []
    covered = set()
    next_start = 1

    for i, chunk in enumerate(chunks):
        cache_path = f"{cache_dir}/chunk_{i+1}.txt"
        summary_path = f"{cache_dir}/chunk_{i+1}_summary.txt"
        range_path = f"{cache_dir}/chunk_{i+1}_slides.txt"

        # Both files must exist, since later chunks need the summary
        if Path(cache_path).exists() and Path(summary_path).exists():
            print(f"Loading structured chunk from cache: {cache_path}")
            structured_sections.append(Path(cache_path).read_text())
            summaries.append(Path(summary_path).read_text())

            # Restore which slides this chunk covered, so a resumed run continues correctly
            if slides and Path(range_path).exists():
                first, last = (int(n) for n in Path(range_path).read_text().split())
                covered.update(range(first, last + 1))
                next_start = last
            continue

        # Everything covered so far, in order
        if summaries:
            running_summary = "\n\n".join(summaries)
        else:
            running_summary = "This is the first section of the lecture."

        print(f"Structuring transcript chunk {i+1} of {len(chunks)}...")

        # Find the slides this chunk covers, and send only those
        slides_block = ""
        if slides:
            first, last = find_slide_range(chunk, slides, next_start)
            print(f"  slides {first} to {last}")
            selected = "\n\n".join(
                f"[Slide {n}]\n{slides[n - 1]}" for n in range(first, last + 1)
            )
            slides_block = "\n\n" + SLIDE_RULES.format(slides=selected)
            covered.update(range(first, last + 1))
            # The next chunk may still be on the last slide of this one
            next_start = last
            Path(range_path).write_text(f"{first} {last}")

        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=8192,
            temperature=0.2,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"{TRANSCRIPT_PROMPT}\n\n{CONTEXT_RULES}{names_block}{slides_block}\n\n"
                        f"Summary of earlier sections:\n\n{running_summary}\n\n"
                        f"Here is the transcript section:\n\n{chunk}"
                    )
                }
            ]
        )

        output = response.content[0].text

        # Split the reply into the notes and the section summary
        if SUMMARY_MARKER in output:
            structured_text, summary = output.split(SUMMARY_MARKER, 1)
        else:
            structured_text, summary = output, ""

        structured_text = structured_text.strip()
        summary = summary.strip()

        # After the last chunk, add the slides that were never discussed, copied as they are
        if slides and i == len(chunks) - 1:
            missed = [n for n in range(1, len(slides) + 1) if n not in covered]
            if missed:
                structured_text += "\n\n## Slides not discussed in the recording\n\n" + "\n\n".join(
                    f"**Slide {n}**\n\n{slides[n - 1]}" for n in missed
                )

        Path(cache_path).write_text(structured_text)
        Path(summary_path).write_text(summary)

        structured_sections.append(structured_text)
        summaries.append(summary)

    return structured_sections, summaries