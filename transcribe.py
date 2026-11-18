# audio_to_text — transcribes a recording with faster-whisper, locally
from steps.audio_to_text import audio_to_text
import os

# Strip surrounding quotes so drag-and-drop paths work
audio = os.path.expanduser(input("Path to audio file: ").strip().strip("'\""))
label = input("Label for this recording (e.g. work_meetings): ").strip()

# Optional hint to improve names, acronyms, and internal terms
use_prompt = input("Give Whisper a vocabulary hint? (y/n) ").strip().lower()
initial_prompt = None
if use_prompt == "y":
    initial_prompt = input("Hint: ").strip()

lines = audio_to_text(audio, cache_dir=f"output/transcripts/{label}",
                      initial_prompt=initial_prompt)

print(f"\n{len(lines)} segments. First 10:\n")
for line in lines[:10]:
    print(line)