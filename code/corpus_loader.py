"""
Corpus Loader — Reads and chunks all markdown support documents from data/.
Tags each chunk with metadata for filtered retrieval.
"""

import re
from pathlib import Path
from typing import List, Dict, Any

from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def _estimate_tokens(text: str) -> int:
    """Rough token count estimation (~4 chars per token)."""
    return len(text) // 4


def _split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks by sentences.
    Each chunk targets ~chunk_size tokens with ~overlap token overlap.
    """
    sentences = re.split(r'(?<=[.!?\n])\s+', text)
    chunks = []
    current_chunk = []
    current_size = 0

    for sentence in sentences:
        sentence_tokens = _estimate_tokens(sentence)

        if current_size + sentence_tokens > chunk_size and current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(chunk_text)

            # Keep overlap
            overlap_chunk = []
            overlap_size = 0
            for s in reversed(current_chunk):
                s_tokens = _estimate_tokens(s)
                if overlap_size + s_tokens > overlap:
                    break
                overlap_chunk.insert(0, s)
                overlap_size += s_tokens

            current_chunk = overlap_chunk
            current_size = overlap_size

        current_chunk.append(sentence)
        current_size += sentence_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks if chunks else [text]


def _extract_title(content: str, filepath: Path) -> str:
    """Extract title from markdown content or derive from filename."""
    # Try to find a markdown title
    match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if match:
        return match.group(1).strip()

    # Try frontmatter title
    match = re.search(r'^title:\s*["\']?(.+?)["\']?\s*$', content, re.MULTILINE)
    if match:
        return match.group(1).strip()

    # Fallback to filename
    name = filepath.stem
    # Remove leading numbers and dashes
    name = re.sub(r'^\d+[-_]', '', name)
    return name.replace('-', ' ').replace('_', ' ').title()


def _detect_company(filepath: Path) -> str:
    """Detect company from file path relative to DATA_DIR."""
    try:
        relative = filepath.relative_to(DATA_DIR)
        # The first part of the relative path is the company folder
        first_part = relative.parts[0].lower() if relative.parts else ""
        if first_part == "hackerrank":
            return "HackerRank"
        elif first_part == "claude":
            return "Claude"
        elif first_part == "visa":
            return "Visa"
    except ValueError:
        pass
    return "Unknown"


def _detect_category(filepath: Path, company: str) -> str:
    """Detect product category from file path structure."""
    try:
        relative = filepath.relative_to(DATA_DIR)
        parts = relative.parts
        # parts[0] is the company folder, parts[1] would be the category
        if len(parts) >= 2 and not parts[1].endswith(".md"):
            return parts[1].replace('-', '_').replace(' ', '_').lower()
    except ValueError:
        pass
    return "general"


def load_corpus() -> List[Dict[str, Any]]:
    """
    Load all markdown files from the data directory.

    Returns a list of chunk dictionaries with keys:
    - id: unique chunk identifier
    - text: chunk content
    - metadata: dict with company, category, title, source_file
    """
    chunks = []
    chunk_id = 0

    # Walk through all markdown files in data/
    for md_file in sorted(DATA_DIR.rglob("*.md")):
        try:
            content = md_file.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"  [WARN] Could not read {md_file}: {e}")
            continue

        if not content.strip():
            continue

        company = _detect_company(md_file)
        category = _detect_category(md_file, company)
        title = _extract_title(content, md_file)
        relative_path = str(md_file.relative_to(DATA_DIR))

        # Split into chunks
        text_chunks = _split_into_chunks(content)

        for i, chunk_text in enumerate(text_chunks):
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "text": chunk_text,
                "metadata": {
                    "company": company,
                    "category": category,
                    "title": title,
                    "source_file": relative_path,
                    "chunk_index": i,
                },
            })
            chunk_id += 1

    print(f"  Loaded {chunk_id} chunks from {len(list(DATA_DIR.rglob('*.md')))} files")
    return chunks


if __name__ == "__main__":
    # Quick test
    corpus = load_corpus()
    print(f"\nTotal chunks: {len(corpus)}")
    for company in ["HackerRank", "Claude", "Visa"]:
        count = sum(1 for c in corpus if c["metadata"]["company"] == company)
        print(f"  {company}: {count} chunks")

    if corpus:
        print(f"\nSample chunk:")
        sample = corpus[0]
        print(f"  ID: {sample['id']}")
        print(f"  Company: {sample['metadata']['company']}")
        print(f"  Category: {sample['metadata']['category']}")
        print(f"  Title: {sample['metadata']['title']}")
        print(f"  Text (first 200 chars): {sample['text'][:200]}...")
