# chromadb — local vector database holding our embedded lecture chunks
import chromadb
# SentenceTransformer — the same embedding model used to build the index
from sentence_transformers import SentenceTransformer
# anthropic — the official Python client for the Claude API
import anthropic
# Import our config values
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

# Must match the model used in build_index.py, or vectors will not be comparable
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# How many chunks to retrieve per question
TOP_K = 5

# Maximum distance for a chunk to be considered relevant.
# Calibrated from observed scores: strong hits ~0.75, weak matches ~0.9,
# genuine misses 1.1+
MAX_DISTANCE = 1.0

embedder = SentenceTransformer(EMBED_MODEL_NAME)
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

ANSWER_PROMPT = """You are a study assistant helping an undergraduate Computer Science student with ADHD.

Answer the question using ONLY the lecture excerpts provided below. Follow these rules:

1. If the excerpts fully answer the question, answer it directly and clearly
2. If the excerpts only partially cover it, answer what you can and state plainly what is missing
3. If the excerpts do not cover it at all, say so rather than answering from general knowledge
4. Define any new term you introduce
5. Cite which lecture each part of your answer came from
6. Keep the explanation logically ordered, and do not skip over assumed knowledge"""


def retrieve(course: str, question: str, db_dir: str = "output/vector_db") -> list:
    # Connect to the existing database and open this course's collection
    db = chromadb.PersistentClient(path=db_dir)
    collection = db.get_collection(course)

    # Embed the question using the same model that embedded the chunks
    query_embedding = embedder.encode([question]).tolist()

    # Find the TOP_K nearest chunks
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K
    )

    # Repackage the parallel lists Chroma returns into one list of dicts
    hits = []
    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        hits.append({
            "text": doc,
            "lecture": meta["lecture"],
            "heading": meta["heading"],
            # Chroma returns squared L2 distance; lower is closer
            "distance": distance
        })

    # Keep only chunks close enough to be genuinely relevant
    return [h for h in hits if h["distance"] <= MAX_DISTANCE]


def answer(course: str, question: str) -> str:
    hits = retrieve(course, question)


    if not hits:
        print("\n--- No chunks passed the relevance threshold ---")
        return ("Nothing in your notes for this course is close enough to the "
                "question to answer from. It may not be covered, or try "
                "rephrasing with terms your lectures would use.")

    # Show what was retrieved and how well it matched
    print("\n--- Retrieved chunks ---")
    for hit in hits:
        print(f"  [{hit['distance']:.3f}] {hit['lecture']} → {hit['heading']}")

    # Build the context block sent to Claude
    context_parts = []
    for hit in hits:
        context_parts.append(
            f"[Source: {hit['lecture']} — {hit['heading']}]\n{hit['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        temperature=0.2,
        messages=[
            {
                "role": "user",
                "content": f"{ANSWER_PROMPT}\n\nLecture excerpts:\n\n{context}\n\nQuestion: {question}"
            }
        ]
    )

    return response.content[0].text


if __name__ == "__main__":
    course = input("Which course? (e.g. CPSC310) ").strip()
    print("\nAsk questions about your lectures. Type 'quit' to exit.\n")

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        print(answer(course, question))