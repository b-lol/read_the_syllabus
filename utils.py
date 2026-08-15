def chunk_pages(pages: list, chunk_size: int) -> list:
    # Split a list into smaller groups of chunk_size
    return [pages[i:i + chunk_size] for i in range(0, len(pages), chunk_size)]