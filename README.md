# read-the-syllabus

An AI pipeline that turns university lecture PDFs into annotated, searchable study notes — and a retrieval-based chatbot that answers questions grounded only in those notes.

Built because lecture slides assume knowledge they never state, skip the reasoning between bullet points, and are almost impossible to search across a whole term.

---

## What it does

Point it at a folder of lecture PDFs. It produces, per lecture:

- A markdown study guide where concepts are expanded inline, unstated prerequisites are filled in, likely confusion points are flagged, and related topics are cross-referenced
- Entries in a per-course vector index, queryable through a chatbot that cites which lecture each part of its answer came from and says plainly when something is not covered

Processed one full 12-lecture software engineering course (~1,200 slides) end to end.

---

## Architecture

```
PDF
 |-> Step 1  pdf_to_images        poppler renders each page to PNG
     |-> Step 2  images_to_text   Qwen2.5-VL (local, RTX 5090) extracts text
         |-> validate_extraction  integrity check, fails fast before any API spend
             |-> Step 3  structure_content  Claude removes noise, groups into topics
                 |-> Step 4  annotate       Claude expands concepts, fills gaps
                     |-> Step 5  render     assembles a single markdown file
                         |-> build_index    heading-aware chunking, embeddings, ChromaDB
                             |-> chat       threshold retrieval, grounded answer
```

Every stage caches to disk, so reruns are idempotent and resume from wherever they stopped.

**Stack:** Python, PyTorch, HuggingFace Transformers, Qwen2.5-VL, Claude API, sentence-transformers, ChromaDB, pdf2image/poppler

---

## Design decisions

### Local vision model instead of OCR

Tesseract handles clean prose well but degrades badly on lecture slides — multi-column layouts, code blocks, mixed diagram-and-text pages. A vision-language model reads layout semantically, so a code example stays a code example. Running it locally on a 5090 also means extraction is free per page, which matters at ~100 pages per lecture.

Loaded in float16 rather than float32: negligible precision loss at inference, roughly half the VRAM, and faster throughput.

### Two Claude passes rather than one

Structuring and annotation are separate steps because they want different things. Structuring is subtractive — remove administrative slides, jokes, and course logistics, then group what remains into coherent topics. Annotation is additive — expand, define, connect. Combining them into one prompt produced worse results at both.

Noise filtering is semantic rather than mechanical, because a "decorative" cartoon sometimes carries a real example and a keyword filter cannot tell the difference.

### Heading-based chunking for retrieval

Fixed-size chunks straddle topic boundaries and produce embeddings that represent two half-ideas, matching neither well. Splitting on markdown headings means each chunk is one coherent topic, so its vector actually means something.

Sections longer than the cap are split, and continuation pieces inherit their parent heading — both as metadata and prepended to the embedded text. Before this fix, split pieces embedded as anonymous fragments and failed to surface for queries about their own topic.

### Threshold retrieval, calibrated from measurement

Fixed top-k always returns five chunks, including when nothing relevant exists, which pads the model's context with noise and invites answers that drift from the source.

Similarity scores are not comparable across models or corpora, so the threshold was set from observed distances rather than chosen up front:

| Observed distance | Meaning |
|---|---|
| ~0.75 | strong direct hit |
| 0.83 to 0.92 | relevant supporting context |
| 1.1 to 1.2 | term genuinely absent from notes |
| 1.5+ | query matches nothing at all |

A cutoff of 1.0 sits in the gap. Queries returning nothing skip the API call entirely.

### Batching was implemented, measured, and reverted

Sending four pages per vision-model call should mean 4x fewer calls. In practice the measured wall-clock difference was inconclusive, and the comparison was contaminated by partially warm caches, so the speedup was never actually demonstrated.

Reviewing the implementation later surfaced a correctness problem: splitting one combined response back into per-page text relies on the model emitting exactly the expected number of separators. A miscount silently misaligns pages against filenames rather than raising an error.

An unproven optimization that trades away a correctness guarantee is a bad trade. Reverted to single-page extraction, which is correct by construction.

### Validation exists because of a real failure

An earlier version wrote Step 1 and Step 2 output to a shared `temp/` directory before the lecture name was known. Running multiple lectures concurrently meant one run's `page_1.png` overwrote another's mid-flight.

The result was not a crash. Nine of twelve lectures produced polished, confident, well-formatted notes containing the wrong lecture's content. Nothing in the pipeline complained, because every stage did its job correctly on the input it was handed.

It surfaced only because the chatbot — instructed to answer from retrieved notes or say it could not — reported that design patterns were absent from the design patterns lecture.

Two structural changes followed. Each lecture now writes to its own isolated directory, so the race is impossible. And `validate_extraction` asserts that PDF page count, rendered image count, and extracted text file count all agree, and that no page extracted suspiciously little text. Mismatches raise before Step 3, so a corrupted lecture cannot consume API credit. In batch mode the failure is per-lecture: that lecture is skipped, the rest continue, and failures appear in a summary rather than scrolling past.

The general lesson: this pipeline's failure mode is confident wrongness, not crashes. Cheap deterministic invariants catch that better than anything semantic.

---

## Setup

Requires Python 3.12+, poppler, an Anthropic API key, and a CUDA GPU with roughly 18GB free VRAM for the 7B vision model.

```bash
sudo apt install poppler-utils python-is-python3

git clone <repo-url>
cd read-the-syllabus

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=your_key_here
```

Add the export to `~/.bashrc` to persist it across sessions.

Lecture PDFs are not included — supply your own.

## Usage

Process lectures:

```bash
python main.py
```

Prompts for the course name, then whether you are processing a folder of PDFs or a single file.

Build the searchable index for a course:

```bash
python index_course.py
```

Ask questions:

```bash
python chat.py
```

Output lands in `output/{course}/{lecture}/`, with the study guide as a markdown file alongside the intermediate caches and a timing log.

---

## Known limitations

- Diagrams and figures are not preserved. The vision model extracts their text but the images themselves do not reach the final notes, so heavily visual slides lose information.
- Annotation dominates runtime, roughly 6 to 10 minutes per lecture, because Claude calls are sequential. Parallelising them is the obvious next optimization.
- Prompts are tuned for lecture slides. Other material shapes, such as clinical vignettes or case law, would need different structuring and chunking strategies.
- Requires a local GPU, which makes it impractical to share as-is.

## Possible next steps

- Flashcard generation in Mochi-compatible markdown
- Figure detection, description, and selective preservation
- Parallel annotation calls
- Local web interface, removing the terminal and GPU requirements for other users
