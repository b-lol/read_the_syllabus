# anthropic — the official Python client for the Claude API
import anthropic
# json — reads the structured list of problems that Claude returns
import json
# Path — for handling file and directory paths
from pathlib import Path
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

VERIFY_PROMPT = """You are checking study notes for errors. You will be given SOURCE notes from a lecture and an ANNOTATED version that adds explanations.

Find every place where the ANNOTATED text has one of these problems:

1. DIRECTION: a claim about which group is higher or lower, or which way an effect goes, that contradicts the SOURCE
2. UNLABELLED: a factual claim that is not in the SOURCE and is not marked [added]
3. HEDGE: the SOURCE is tentative and the ANNOTATED text states the same point as certain

4. UNSUPPORTED: a claim that looks wrong or contradicts itself, where the SOURCE does not settle which version is right

Rules:
- "wrong" must be copied character for character from the ANNOTATED text, and be one sentence or less
- "fixed" is the replacement for that exact text. For UNLABELLED, "fixed" is the same text with [added] in front of it
- "source" is the quote from the SOURCE that supports the fix. For UNLABELLED, write "not in source"
- Do not report style or wording, and do not report anything already marked [added]
- If there are no problems, return []

- Only write a "fixed" that the "source" quote directly states. Do not correct anything from your own knowledge
- For UNSUPPORTED, set "fixed" to an empty string and use "source" to say briefly what looks wrong

- For SOURCE, quote the line that states or defines the correct version, not only the line the annotation is commenting on

Return the problems in exactly this format and no other text. Start each problem with a line containing only @@@ and put each field on a single line:

@@@
TYPE: DIRECTION
WRONG: the exact text from the ANNOTATED version
FIXED: the replacement text
SOURCE: the supporting quote

If there are no problems, return only the word NONE"""


def parse_problems(reply: str):
    reply = reply.strip()

    # The checker ran and found nothing
    if reply.upper().startswith("NONE"):
        return []

    # No separator at all means the reply is not in the expected format
    if "@@@" not in reply:
        return None

    problems = []
    for block in reply.split("@@@"):
        fields = {}
        for line in block.strip().splitlines():
            for key in ("TYPE", "WRONG", "FIXED", "SOURCE"):
                if line.startswith(f"{key}:"):
                    fields[key.lower()] = line[len(key) + 1:].strip()

        # Keep the block only if it has the fields we need
        if "type" in fields and "wrong" in fields:
            problems.append(fields)

    # Separators were present but nothing usable was found: treat as a failed check
    return problems if problems else None

def verify(structured_sections: list, annotated_sections: list, cache_dir: str) -> list:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    verified_sections = []

    for i, (source, annotated) in enumerate(zip(structured_sections, annotated_sections)):
        cache_path = f"{cache_dir}/chunk_{i+1}.txt"
        log_path = f"{cache_dir}/chunk_{i+1}_log.txt"

        if Path(cache_path).exists():
            print(f"Loading verified chunk from cache: {cache_path}")
            verified_sections.append(Path(cache_path).read_text())
            continue

        print(f"Verifying chunk {i+1} of {len(annotated_sections)}...")
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": f"{VERIFY_PROMPT}\n\nSOURCE:\n\n{source}\n\nANNOTATED:\n\n{annotated}"
                }
            ]
        )
        reply = response.content[0].text
        problems = parse_problems(reply)

        text = annotated
        flags = []      # problems that could not be fixed in place
        log = []        # a record of every change, saved next to the chunk
        corrected = 0

        # The check itself failed, so say so in the notes
        if problems is None:
            # Save the unreadable reply so the cause can be found
            Path(f"{cache_dir}/chunk_{i+1}_raw.txt").write_text(
                f"stop_reason: {response.stop_reason}\n\n{reply}"
            )
            flags.append("Verification could not be completed for this section.")
            log.append("CHECK FAILED: the checker's reply could not be read.")
            problems = []

        for p in problems:
            if not isinstance(p, dict):
                continue
            kind = p.get("type", "UNKNOWN")
            wrong = p.get("wrong", "")
            fixed = p.get("fixed", "")
            src = p.get("source", "")

            # Replace only when the wrong text is found exactly once
            if wrong and fixed and text.count(wrong) == 1:
                marker = "" if kind == "UNLABELLED" else " [corrected]"
                text = text.replace(wrong, fixed + marker)
                corrected += 1
                log.append(f"CORRECTED ({kind})\n  was:    {wrong}\n  now:    {fixed}\n  source: {src}")
            else:
                flags.append(f'{kind}: "{wrong}" | Source: "{src}"')
                log.append(f"FLAGGED ({kind})\n  text:   {wrong}\n  wanted: {fixed}\n  source: {src}")
                
        # Anything that could not be fixed in place is listed at the end of the chunk
        if flags:
            text += "\n\n---\n\n⚠️ **Verification flags**\n\n" + "\n".join(f"- {f}" for f in flags)

        Path(cache_path).write_text(text)
        Path(log_path).write_text("\n\n".join(log) if log else "No problems found.")
        print(f"  {corrected} corrected, {len(flags)} flagged")

        verified_sections.append(text)

    return verified_sections
    