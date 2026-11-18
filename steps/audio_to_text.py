# WhisperModel — faster-whisper's transcription model class
from faster_whisper import WhisperModel
# Path — for handling file and directory paths
from pathlib import Path

# large-v3 is the most accurate Whisper model available
MODEL_NAME = "large-v3"

# Load the model once at module level so it is not reloaded per file.
# float16 halves VRAM use with negligible accuracy loss at inference.
model = WhisperModel(MODEL_NAME, device="cuda", compute_type="float16")


def audio_to_text(audio_path: str, cache_dir: str, initial_prompt: str = None, hotwords: str = None) -> list:
    # Create cache directory if it does not exist
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    cache_path = f"{cache_dir}/transcript.txt"

    # If we already transcribed this audio, load from disk instead
    if Path(cache_path).exists():
        print(f"Loading transcript from cache: {cache_path}")
        return Path(cache_path).read_text().split("\n\n")

    print(f"Transcribing {audio_path} — this takes several minutes")

    # segments is a generator, so transcription happens lazily as we iterate
    segments, info = model.transcribe(
        audio_path,
        initial_prompt=initial_prompt,
        # Skip silent stretches, which speeds things up and avoids hallucination
        vad_filter=True
    )

    print(f"Detected language: {info.language} (duration {info.duration:.0f}s)")

    # Collect segments, tagging each with its start time
    lines = []
    for segment in segments:
        minutes = int(segment.start // 60)
        seconds = int(segment.start % 60)
        lines.append(f"[{minutes:02d}:{seconds:02d}] {segment.text.strip()}")
        # Print periodically so you can see it is alive
        if len(lines) % 50 == 0:
            print(f"  {len(lines)} segments transcribed...")

    print(f"Done: {len(lines)} segments")

    # Save to cache as one blank-line-separated block per segment
    transcript = "\n\n".join(lines)
    Path(cache_path).write_text(transcript)

    return lines