def chunk_pages(pages: list, chunk_size: int) -> list:
    # Split a list into smaller groups of chunk_size
    return [pages[i:i + chunk_size] for i in range(0, len(pages), chunk_size)]

def chunk_by_words(segments: list, words_per_chunk: int = 2000, overlap_words: int = 200) -> list:
    # Join segments into one text, then split on word count with overlap.
    # Overlap keeps concepts that straddle a boundary intact in both chunks.
    text = "\n".join(segments)
    words = text.split()

    chunks = []
    start = 0
    step = words_per_chunk - overlap_words

    while start < len(words):
        chunk_words = words[start:start + words_per_chunk]
        chunks.append(" ".join(chunk_words))
        # Stop once this chunk reached the end, rather than emitting a tiny tail
        if start + words_per_chunk >= len(words):
            break
        start += step

    return chunks

def chunk_by_segments(segments: list, words_per_chunk: int = 2000) -> list:
    # Group whole segments into chunks of about words_per_chunk words.
    # A chunk only ends between segments, and no text is repeated.
    chunks = []
    current = []
    count = 0

    for segment in segments:
        current.append(segment)
        count += len(segment.split())

        # Once the chunk is big enough, close it and start a new one
        if count >= words_per_chunk:
            chunks.append("\n".join(current))
            current = []
            count = 0

    # Whatever is left over becomes the final chunk
    if current:
        chunks.append("\n".join(current))

    return chunks