# os — for paths, folder listings, and environment variables
import os


def ask_path(prompt: str) -> str:
    # Strip quotes left by drag and drop, and expand ~ to the home folder
    return os.path.expanduser(input(prompt).strip().strip("'\""))


def audio_env_ready() -> bool:
    # Whisper needs the CUDA libraries on LD_LIBRARY_PATH before it starts
    if "nvidia/cublas" in os.environ.get("LD_LIBRARY_PATH", ""):
        return True

    print("\nWhisper cannot start: LD_LIBRARY_PATH is not set in this terminal.")
    print("From the project folder, run this and then start again:\n")
    print("export LD_LIBRARY_PATH=$PWD/venv/lib/python3.12/site-packages/nvidia/cublas/lib:"
          "$PWD/venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH")
    return False


def run_slides(course: str) -> None:
    # Imported here so the vision model only loads when slides are chosen
    from pipeline import run_pipeline
    from steps.validate_content import ValidationError

    path = ask_path("Path to a PDF, or to a folder of PDFs: ")

    # A folder means every PDF inside it. A file means just that one.
    if os.path.isdir(path):
        pdfs = sorted(
            os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".pdf")
        )
    else:
        pdfs = [path]

    if not pdfs:
        print("No PDF files found there.")
        return

    failed = []
    for pdf in pdfs:
        print(f"\n{'=' * 50}\nProcessing: {pdf}\n{'=' * 50}")
        try:
            run_pipeline(pdf, course)
        except ValidationError as e:
            print(f"\n  SKIPPED {pdf}: {e}")
            failed.append(pdf)

    # Report failures at the end so they are not lost in the scroll
    if failed:
        print(f"\n{len(failed)} file(s) failed validation:")
        for pdf in failed:
            print(f"  - {pdf}")


def run_audio(course: str, with_slides: bool) -> None:
    if not audio_env_ready():
        return

    # Imported here so Whisper only loads when audio is chosen
    from audio_pipeline import run_audio_pipeline

    audio = ask_path("Path to the audio file: ")

    slides_file = None
    if with_slides:
        slides_file = ask_path("Path to this lecture's slides (PDF): ")

    run_audio_pipeline(audio, course, slides_file=slides_file)


course = input("Which course is this for? (e.g. PSYC305) ").strip()

print("\nWhat are you processing?")
print("  1. Slides only")
print("  2. Audio only")
print("  3. Audio, using the course slides to correct names")
choice = input("Enter 1, 2, or 3: ").strip()

if choice == "1":
    run_slides(course)
elif choice == "2":
    run_audio(course, with_slides=False)
elif choice == "3":
    run_audio(course, with_slides=True)
else:
    print("Not a valid choice.")
