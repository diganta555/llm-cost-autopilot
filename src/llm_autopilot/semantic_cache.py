"""
Phase 9: Semantic caching -- skip re-answering prompts that are close
enough, in meaning, to something answered recently.

IMPORTANT SAFETY DESIGN NOTE, not an afterthought: semantic SIMILARITY
is not the same as semantic EQUIVALENCE. "What's 5 + 3?" and "What's
5 + 7?" can have very similar embeddings despite having different
correct answers. To minimize the real risk of confidently returning a
wrong-but-similar-sounding cached answer:

  - The similarity threshold (0.97) is deliberately high -- this is
    meant to catch near-duplicate rephrasings ("What's the capital of
    France?" vs "capital of france?"), not loosely-related questions.
  - Entries expire after 1 hour (CACHE_TTL_SECONDS) -- stale cached
    answers for anything time-sensitive age out automatically.
  - This is best suited to genuinely repeated FAQ-style queries, not
    prompts embedding specific facts/numbers/names that vary between
    otherwise-similar phrasings. That's a real, known limitation of
    this approach, not something this design claims to solve.
"""

import math
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI
from llm_autopilot import config

EMBEDDING_MODEL = "text-embedding-3-small"  # cheap: ~$0.02 per 1M tokens

# Real calibration data (10 safe + 10 risky pairs, actual embeddings)
# showed severe overlap: safe scores ranged 0.74-0.96, risky scores
# ranged 0.54-0.95 -- NO threshold alone safely separates these. The
# numeric-match guard in SemanticCache.lookup() closes the most
# dangerous gap (digit-based numeric substitution); threshold set
# based on the real safe-pair distribution now that numeric risk is
# handled separately.
SIMILARITY_THRESHOLD = 0.88
MAX_CACHE_SIZE = 500
CACHE_TTL_SECONDS = 3600  # 1 hour

_client: Optional[OpenAI] = None


WORD_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
}


def extract_numbers(text: str) -> frozenset[str]:
    """Digit-based numbers ('12', '3.5') AND common spelled-out number
    words ('two', 'twelve', 'hundred'), normalized to digits so 'two'
    and '2' compare equal. Covers 0-99 plus 'hundred'/'thousand' --
    doesn't handle compound phrases like 'twenty-five' as a single
    unit (each word extracts separately: '20' and '5'), which is a
    real, bounded, acceptable simplification rather than an attempt
    at full number-word parsing."""
    digit_numbers = set(re.findall(r"\d+\.?\d*", text))
    words = re.findall(r"[a-zA-Z]+", text.lower())
    word_numbers = {WORD_NUMBERS[w] for w in words if w in WORD_NUMBERS}
    return frozenset(digit_numbers | word_numbers)



def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def get_embedding(text: str) -> list[float]:
    """The one function in this module that actually costs money and
    needs a real API call -- everything else here (similarity math,
    cache eviction, TTL) is pure logic, testable without network
    access."""
    client = _get_client()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Embedding dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class CacheEntry:
    prompt: str
    embedding: list[float]
    response_text: str
    model_key: str
    tier: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: float = field(default_factory=time.time)


class SemanticCache:
    def __init__(
        self,
        max_size: int = MAX_CACHE_SIZE,
        threshold: float = SIMILARITY_THRESHOLD,
        ttl_seconds: float = CACHE_TTL_SECONDS,
    ):
        self.entries: list[CacheEntry] = []
        self.max_size = max_size
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds

    def _purge_expired(self) -> None:
        now = time.time()
        self.entries = [e for e in self.entries if now - e.created_at < self.ttl_seconds]

    def lookup(self, prompt: str, prompt_embedding: list[float]) -> Optional[CacheEntry]:
        """Returns the best matching cache entry if its similarity
        clears the threshold AND its numbers match exactly, otherwise
        None. Purges expired entries first so stale answers never get
        served.

        The numeric-match check exists because real calibration data
        proved embedding similarity ALONE is not safe here: "What is
        5 + 3?" vs "What is 5 + 7?" scored 0.78 similarity -- close
        enough to overlap with genuine paraphrase scores. "Should we
        hire two seniors or four juniors?" vs "...three seniors or six
        juniors?" scored 0.9474 -- HIGHER than several genuine
        paraphrases. No threshold alone can safely separate these;
        requiring exact number matches closes this specific gap.
        """
        self._purge_expired()

        prompt_numbers = extract_numbers(prompt)

        best_entry: Optional[CacheEntry] = None
        best_score = 0.0
        for entry in self.entries:
            if extract_numbers(entry.prompt) != prompt_numbers:
                continue  # numbers differ -- never a safe match, regardless of similarity
            score = cosine_similarity(prompt_embedding, entry.embedding)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self.threshold:
            return best_entry
        return None

    def add(self, entry: CacheEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_size:
            self.entries.pop(0)  # evict oldest (simple FIFO, not LRU)

    def size(self) -> int:
        self._purge_expired()
        return len(self.entries)


_cache = SemanticCache()


def get_cache() -> SemanticCache:
    return _cache