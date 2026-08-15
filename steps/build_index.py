# chromadb — local vector database for storing and searching embeddings
import chromadb
# SentenceTransformer — loads an embedding model that converts text into vectors
from sentence_transformers import SentenceTransformer
# Path — for handling file and directory paths
from pathlib import Path
# re — regular expressions, used here to split markdown on headings
import re

# Embedding model. Small, fast, and strong on semantic similarity.
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Load the embedding model once at module level
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Guardrails for chunk size, measured in characters
MIN_CHUNK_CHARS = 200
MAX_CHUNK_CHARS = 1000


def split_on_headings(markdown_text: str) -> list:
    # Split the document wherever a line begins with one or more # characters
    parts = re.split(r"\n(?=#{1,6}\s)", markdown_text)
    return [p.strip() for p in parts if p.strip()]

def enforce_chunk_sizes(chunks: list) -> list:
    # Merge chunks that are too small, split chunks that are too large.
    # Split pieces inherit their parent heading so they stay topically anchored.
    result = []
    buffer = ""

    for chunk in chunks:
        # Oversized chunk: flush the buffer, then break the chunk into pieces
        if len(chunk) > MAX_CHUNK_CHARS:
            if buffer:
                result.append(buffer)
                buffer = ""

            heading = extract_heading(chunk)
            pieces = [chunk[i:i + MAX_CHUNK_CHARS]
                      for i in range(0, len(chunk), MAX_CHUNK_CHARS)]

            for n, piece in enumerate(pieces):
                # First piece already starts with the heading; later ones need it added
                if n == 0:
                    result.append(piece)
                else:
                    label = f"{heading} (continued {n + 1}/{len(pieces)})"
                    result.append(f"# {label}\n{piece}")
            continue

        # Undersized chunk: hold it in the buffer to merge with the next one
        if len(buffer) + len(chunk) < MIN_CHUNK_CHARS:
            buffer = f"{buffer}\n\n{chunk}".strip()
            continue

        if buffer:
            result.append(f"{buffer}\n\n{chunk}".strip())
            buffer = ""
        else:
            result.append(chunk)

    if buffer:
        result.append(buffer)

    return result


def extract_heading(chunk: str) -> str:
    # Pull the first heading line out of a chunk, for use as metadata
    first_line = chunk.split("\n")[0].strip()
    if first_line.startswith("#"):
        return first_line.lstrip("#").strip()
    return "untitled_section"


def build_index(course: str, db_dir: str = "output/vector_db") -> None:
    # Find every rendered lecture markdown file for this course
    course_dir = Path(f"output/{course}")
    md_files = sorted(course_dir.glob("*/*.md"))

    if not md_files:
        print(f"No markdown files found under {course_dir}")
        return

    print(f"Found {len(md_files)} lecture files for {course}")

    # Connect to the database. This creates the directory if it does not exist.
    client = chromadb.PersistentClient(path=db_dir)

    # Start the collection fresh so reruns do not create duplicate entries
    if course in [c.name for c in client.list_collections()]:
        client.delete_collection(course)
    collection = client.create_collection(course)

    all_texts = []
    all_metadatas = []
    all_ids = []

    for md_file in md_files:
        lecture_name = md_file.stem
        markdown_text = md_file.read_text()

        # Split into topic chunks, then enforce sensible sizes
        chunks = split_on_headings(markdown_text)
        chunks = enforce_chunk_sizes(chunks)

        print(f"  {lecture_name}: {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            # Prepend lecture and heading so the embedding carries topical context
            heading = extract_heading(chunk)
            all_texts.append(f"[{lecture_name} — {heading}]\n{chunk}")
            all_metadatas.append({
                "lecture": lecture_name,
                "heading": extract_heading(chunk),
                "course": course
            })
            all_ids.append(f"{lecture_name}_chunk_{i}")

    # Convert every chunk into an embedding vector
    print(f"\nEmbedding {len(all_texts)} chunks...")
    embeddings = embedder.encode(all_texts, show_progress_bar=True).tolist()

    # Store text, vectors, and metadata together in the collection
    collection.add(
        documents=all_texts,
        embeddings=embeddings,
        metadatas=all_metadatas,
        ids=all_ids
    )

    print(f"\nIndex built: {len(all_texts)} chunks stored in collection '{course}'")
    print(f"Database saved to {db_dir}")