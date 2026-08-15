# anthropic — the official Python client for the Claude API
import anthropic
# Path — for handling file and directory paths
from pathlib import Path
# Import our config values
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

# Initialize the Claude client
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# The annotation prompt we designed
ANNOTATION_PROMPT = """You are a study assistant helping an undergraduate Computer Science student with ADHD understand lecture content deeply.

You will be given a structured chunk of lecture notes. For each paragraph:

1. Expand concepts inline — don't just restate, actually explain what's happening and why
2. Fill in assumed knowledge — if the notes assume you already know something, define it clearly before moving on
3. Define new vocabulary — when a new term appears, give a clean one-sentence definition
4. Highlight likely confusion points — if something is commonly misunderstood, flag it explicitly
5. Ensure logical flow — each idea should naturally lead to the next, no jarring jumps
6. Handle glossed-over subtleties — if something is oversimplified, explain the nuance. BUT if the nuance would derail understanding of the current lesson, say: "The full details here are beyond this lesson — for now just remember [association]."
7. Connect to previous concepts — if a new concept is similar to or easily confused with something covered earlier, explicitly compare them: what's the same, what's different, and when you'd use one vs the other.

Keep the original structure and headings intact. Add your annotations clearly distinguished from the original content."""

def annotate(structured_sections: list, cache_dir: str = "output/annotated") -> list:
    # Create cache directory if it doesn't exist
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    
    annotated_sections = []
    
    for i, section in enumerate(structured_sections):
        cache_path = f"{cache_dir}/chunk_{i+1}.txt"
        
        # Load from cache if already annotated
        if Path(cache_path).exists():
            print(f"Loading annotated chunk from cache: {cache_path}")
            with open(cache_path, "r") as f:
                annotated_sections.append(f.read())
            continue
        
        print(f"Annotating chunk {i+1} of {len(structured_sections)}...")
        
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=8192,
            messages=[
                {
                    "role": "user",
                    "content": f"{ANNOTATION_PROMPT}\n\nHere are the lecture notes:\n\n{section}"
                }
            ]
        )
        
        annotated_text = response.content[0].text
        
        # Save to cache
        with open(cache_path, "w") as f:
            f.write(annotated_text)
        
        annotated_sections.append(annotated_text)
    
    return annotated_sections