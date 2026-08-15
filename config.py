import os

# Anthropic API key for Claude
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Model to use for structuring and annotation
CLAUDE_MODEL = "claude-sonnet-4-6"

# Number of pages to send to Claude in one chunk
CHUNK_SIZE = 5
