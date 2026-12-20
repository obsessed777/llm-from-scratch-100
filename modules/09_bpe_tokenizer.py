"""09_bpe_tokenizer.py — Minimal Byte-Pair Encoding (BPE) Tokenizer from scratch.

Used in GPT-2/4, Llama 3, Qwen, and DeepSeek.
Why: operates on raw UTF-8 bytes (IDs 0..255), so it handles English, Russian,
code, and emojis with ZERO <unk> tokens, while compressing frequent substrings
into single token IDs.
"""

from __future__ import annotations

from collections import Counter


def _count_pairs(ids: list[int]) -> Counter[tuple[int, int]]:
    return Counter(zip(ids, ids[1:]))


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (byte alphabet)")
        ids = list(text.encode("utf-8"))
        self.merges.clear()
        self.vocab = {i: bytes([i]) for i in range(256)}

        for new_id in range(256, vocab_size):
            counts = _count_pairs(ids)
            if not counts:
                break
            best_pair, best_freq = counts.most_common(1)[0]
            if best_freq < 2:
                break
            ids = _merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = _count_pairs(ids)
            # Pick the pair with the earliest learned merge priority
            best_pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = _merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


if __name__ == "__main__":
    corpus = (
        "Transformer attention is all you need. Attention scales with KV-cache. "
        "Локальные LLM работают на GPU с квантизацией и KV-кэшем! "
    ) * 5
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=300)

    sample = "Attention + локальные LLM на GPU!"
    raw_bytes = len(sample.encode("utf-8"))
    encoded = tok.encode(sample)
    decoded = tok.decode(encoded)
    print(f"Vocab size: {len(tok.vocab)} | Raw bytes: {raw_bytes} -> BPE tokens: {len(encoded)} ({raw_bytes / len(encoded):.2f}x compression)")
    print(f"Round-trip exact match: {decoded == sample}")
    assert decoded == sample
