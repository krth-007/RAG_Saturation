from __future__ import annotations

import re
from typing import Sequence

from ..data.schema import Document
from ..utils import tokenize


class ExtractiveGenerator:
    """Dependency-light answerer for development and reproducibility."""

    def generate(self, question: str, documents: Sequence[Document]) -> str:
        q_tokens = set(tokenize(question))
        candidates = []
        for doc in documents:
            for sentence in doc.sentences:
                s_tokens = set(tokenize(sentence))
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                candidates.append((overlap, sentence))
        if not candidates:
            return ""
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]


class FlanT5Generator:
    def __init__(self, model_name: str = "google/flan-t5-small", max_input_tokens: int = 512, max_new_tokens: int = 64):
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
        except ImportError as exc:
            raise RuntimeError("Install requirements_optional.txt to use Flan-T5 generation.") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, documents: Sequence[Document]) -> str:
        context_parts = []
        for doc in documents:
            context_parts.append(f"[{doc.title}] {doc.text}")
        context = "\n".join(context_parts)
        prompt = f"Answer the question using only the context.\nQuestion: {question}\nContext:\n{context}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens)
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def build_generator(config) -> object:
    backend = config.get("llm", "backend", default="extractive")
    if backend == "flan_t5":
        try:
            return FlanT5Generator(
                model_name=config.get("llm", "model_name", default="google/flan-t5-small"),
                max_input_tokens=int(config.get("llm", "max_input_tokens", default=512)),
                max_new_tokens=int(config.get("llm", "max_new_tokens", default=64)),
            )
        except Exception as exc:
            raise RuntimeError(f"Flan-T5 backend was requested but could not be loaded: {exc}") from exc
    return ExtractiveGenerator()
