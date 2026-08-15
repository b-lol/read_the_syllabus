# Path — for handling file and directory paths
from pathlib import Path
# datetime — for recording when the notes were generated
from datetime import datetime

def render(annotated_sections: list, output_path: str = "output/notes.md", title: str = "Lecture Notes") -> str:
    # Create output directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Build the header
    date_processed = datetime.now().strftime("%Y-%m-%d")
    num_chunks = len(annotated_sections)
    
    # Build table of contents
    toc_lines = []
    for i in range(num_chunks):
        toc_lines.append(f"- [Chunk {i+1}](#chunk-{i+1})")
    toc = "\n".join(toc_lines)
    
    # Assemble the full markdown document
    header = f"""# {title}

**Date Processed:** {date_processed}  
**Number of Sections:** {num_chunks}

---

## Table of Contents

{toc}

---

"""
    
    # Join all annotated sections with clear separators
    body_parts = []
    for i, section in enumerate(annotated_sections):
        body_parts.append(f"## Chunk {i+1}\n\n{section}")
    
    body = "\n\n---\n\n".join(body_parts)
    
    # Write the full document to disk
    full_document = header + body
    with open(output_path, "w") as f:
        f.write(full_document)
    
    print(f"Notes saved to {output_path}")
    return output_path