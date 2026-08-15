# anthropic — the official Python client for the Claude API
import anthropic
# Path — for handling file and directory paths
from pathlib import Path
# Import our config values
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, CHUNK_SIZE

from utils import chunk_pages


# Initialize the Claude client
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def structure_content(extracted_texts: list, cache_dir: str = "output/structured") -> list:
    # Create cache directory if it doesn't exist
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    
    structured_sections = []
    chunks = chunk_pages(extracted_texts, CHUNK_SIZE)
    
    for i, chunk in enumerate(chunks):
        cache_path = f"{cache_dir}/chunk_{i+1}.txt"
        
        # Load from cache if already processed
        if Path(cache_path).exists():
            print(f"Loading structured chunk from cache: {cache_path}")
            with open(cache_path, "r") as f:
                structured_sections.append(f.read())
            continue
        
        # Join the pages in this chunk into one block of text
        chunk_text = "\n\n--- PAGE BREAK ---\n\n".join(chunk)
        
        # Send to Claude for structuring
        print(f"Structuring chunk {i+1} of {len(chunks)}...")
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": f"""You are helping a university student study lecture content.

Given the following raw extracted lecture text, please:
1. Remove any noise: admin content, office hours, course policies, jokes, comic strips
2. Group the content into logical topics that flow naturally into each other
3. Keep all technical content intact
4. Separate each topic with a clear heading

Here is the raw text:

{chunk_text}"""
                }
            ]
        )
        
        structured_text = response.content[0].text
        
        # Save to cache
        with open(cache_path, "w") as f:
            f.write(structured_text)
        
        structured_sections.append(structured_text)
    
    return structured_sections