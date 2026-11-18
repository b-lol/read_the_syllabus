# anthropic — the official Python client for the Claude API
import anthropic
# Path — for handling file and directory paths
from pathlib import Path
# Import our config values
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

# Initialize the Claude client
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# The annotation prompt we designed
ANNOTATION_PROMPT = """You are a study assistant helping an undergraduate student with ADHD understand lecture content deeply.

You will be given a structured chunk of lecture notes. For each paragraph:

1. Expand concepts inline — don't just restate, actually explain what's happening and why
2. Fill in assumed knowledge — if the notes assume you already know something, define it clearly before moving on
3. Define new vocabulary — when a new term appears, give a clean one-sentence definition
4. Highlight likely confusion points — if something is commonly misunderstood, flag it explicitly
5. Ensure logical flow — each idea should naturally lead to the next, no jarring jumps
6. Handle glossed-over subtleties — if something is oversimplified, explain the nuance. BUT if the nuance would derail understanding of the current lesson, say: "The full details here are beyond this lesson — for now just remember [association]."
7. Connect to previous concepts — if a new concept is similar to or easily confused with something covered earlier, explicitly compare them: what's the same, what's different, and when you'd use one vs the other.

GROUNDING RULES. These override rules 1 to 7 when they conflict.

A. The lecture notes below are the only source. Anything you supply from your own knowledge must start with the label [added].
B. If a study, example, or argument is incomplete in the notes, write "Transcript incomplete here" and stop. Never infer a result, number, or conclusion that the notes do not state.
C. Keep the lecturer's level of certainty. If the notes hedge ("some evidence", "tends to", "modestly"), your explanation must hedge the same way.
D. Do not state who ran a study, where, or when, unless the notes say so.
E. For any claim about direction (which group is higher, which way an effect goes), restate the exact wording from the notes before explaining it.
F. Do not predict what other lectures or later sections cover, and do not address the reader with requests or instructions.
G. If a summary of earlier sections is provided, keep your definitions and claims consistent with it, and do not re-explain material it shows was already covered.

Keep the original structure and headings intact. Add your annotations clearly distinguished from the original content."""

def annotate(structured_sections: list, cache_dir: str = "output/annotated", summaries: list = None) -> list:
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
        # Summaries of the sections before this one, if the caller supplied them
        context = ""
        if summaries and i > 0:
            earlier = "\n\n".join(summaries[:i])
            context = (
                "\n\nSummary of earlier sections of this lecture. "
                "Use it for consistency only. Do not annotate it:\n\n"
                f"{earlier}"
            ) 
        # Tell Claude whether more of the lecture follows this section
        if i < len(structured_sections) - 1:
            position = (
                "\n\nThis is not the final section of the lecture. "
                "Only if these notes explicitly say that a study, example, or "
                "definition is cut off at the end, write "
                "\"Continues in the next section\" directly after that item. "
                "Do not write \"Transcript incomplete here\" for it. "
                "If nothing is cut off, do not mention the next section at all."
            )
        else:
            position = "\n\nThis is the final section of the lecture."

        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=8192,
            temperature=0.2,
            messages=[
                {
                    "role": "user",
                    "content": f"{ANNOTATION_PROMPT}{context}{position}\n\nHere are the lecture notes:\n\n{section}"
                }
            ]
            
        )
        
        annotated_text = response.content[0].text
        
        # Save to cache
        with open(cache_path, "w") as f:
            f.write(annotated_text)
        
        annotated_sections.append(annotated_text)
    
    return annotated_sections