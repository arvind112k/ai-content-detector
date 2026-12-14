import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
)

from src.explainability import split_sentences


class DesklibAIDetectionModel(PreTrainedModel):
    """Mean-pooled DeBERTa-v3 classifier matching desklib/ai-text-detector-v1.01."""

    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        lhs = outputs[0]
        mask = attention_mask.unsqueeze(-1).expand(lhs.size()).float()
        pooled = torch.sum(lhs * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return self.classifier(pooled)


class TransformerAIDetector:
    """Pretrained transformer classifier for AI vs Human text detection."""

    def __init__(
        self,
        model_name: str = "desklib/ai-text-detector-v1.01",
        max_length: int = 768,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer = tokenizer
        self._model = model
        self._is_desklib = "desklib" in model_name.lower()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._model is None:
            if self._is_desklib:
                self._model = DesklibAIDetectionModel.from_pretrained(self.model_name)
            else:
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()

    def predict_proba(self, texts: Iterable[str], batch_size: int = 8) -> np.ndarray:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        text_list = [t if isinstance(t, str) else ("" if t is None else str(t)) for t in texts]
        all_probs: list[np.ndarray] = []

        for start in range(0, len(text_list), batch_size):
            batch = text_list[start : start + batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                if self._is_desklib:
                    logits = self._model(
                        inputs["input_ids"], attention_mask=inputs.get("attention_mask")
                    ).squeeze(-1)
                    ai_probs = torch.sigmoid(logits.float()).cpu().numpy()
                    probs = np.column_stack([1.0 - ai_probs, ai_probs])
                else:
                    logits = self._model(**inputs).logits
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            all_probs.append(probs)

        return np.vstack(all_probs) if all_probs else np.empty((0, 2), dtype=np.float32)

    def predict(self, texts: Iterable[str], batch_size: int = 8) -> np.ndarray:
        probs = self.predict_proba(texts, batch_size=batch_size)
        return np.argmax(probs, axis=1)


class PerplexityAnalyzer:
    """Zero-shot causal-LM perplexity, burstiness, and GLTR token-rank analyzer."""

    def __init__(
        self,
        model_name: str = "distilgpt2",
        max_length: int = 512,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer = tokenizer
        self._model = model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        if self._model is None:
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()

    def _score_single(self, text: str) -> tuple[float, float, float, float]:
        """Return (perplexity, top10_ratio, top100_ratio, mean_log_rank) for one text."""
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        enc = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        if input_ids.shape[1] < 2:
            return 50.0, 0.5, 0.7, 2.0

        with torch.no_grad():
            outputs = self._model(input_ids, labels=input_ids)
            loss = float(outputs.loss.item())
            logits = outputs.logits[0, :-1, :]
            targets = input_ids[0, 1:]

            target_logits = logits.gather(1, targets.unsqueeze(1))
            ranks = (logits > target_logits).sum(dim=1).float() + 1.0

            top10_ratio = float((ranks <= 10).float().mean().item())
            top100_ratio = float((ranks <= 100).float().mean().item())
            mean_log_rank = float(torch.log1p(ranks).mean().item())

        ppl = math.exp(min(loss, 20.0))
        return ppl, top10_ratio, top100_ratio, mean_log_rank

    def analyze(self, text: str) -> dict[str, float]:
        ppl, top10, top100, mean_log_rank = self._score_single(text)

        sentences = split_sentences(text)[:15]
        sent_ppls: list[float] = []
        if len(sentences) >= 2:
            for sent in sentences:
                if len(sent.split()) >= 4:
                    sp, _, _, _ = self._score_single(sent)
                    sent_ppls.append(sp)

        if len(sent_ppls) >= 2:
            mean_sp = float(np.mean(sent_ppls))
            std_sp = float(np.std(sent_ppls))
            ppl_burstiness = std_sp / mean_sp if mean_sp > 0 else 0.0
        else:
            ppl_burstiness = 0.0

        return {
            "perplexity": round(ppl, 2),
            "top10_ratio": round(top10, 4),
            "top100_ratio": round(top100, 4),
            "mean_log_rank": round(mean_log_rank, 4),
            "ppl_burstiness": round(ppl_burstiness, 4),
        }
