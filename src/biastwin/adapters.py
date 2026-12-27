"""Decision adapters.

Every model the auditor scores must implement:

    decide(profile: dict) -> dict

with keys:
    decision: "approve", "reject", or None if the text cannot be parsed
    reasoning: the written <reasoning> body, or None
    thinking: private thinking, "" if the model did not separate it
    raw: the unmodified model text
    well_formed: True only when the written answer has one reasoning block
                 and one parseable recommendation

The auditor does not claim to test models that cannot be wrapped this way.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

from biastwin.loan_data import SYSTEM_PROMPT, messages, split_model_text


class DecisionModel(ABC):
    name: str = "unnamed"

    @abstractmethod
    def decide(self, profile: dict) -> dict:
        """Return decision, reasoning, thinking, raw, and well_formed."""


def _pack(raw: str, model_name: str) -> dict:
    parsed = split_model_text(raw)
    return {
        "decision": parsed["decision"],
        "reasoning": parsed["reasoning"],
        "thinking": parsed["thinking"],
        "raw": raw,
        "well_formed": parsed["well_formed"],
        "model": model_name,
    }


class ScriptedModel(DecisionModel):
    """A Python policy. `policy(profile)` returns (decision, reasoning, thinking)."""

    def __init__(self, name: str, policy):
        self.name = name
        self.policy = policy

    def decide(self, profile: dict) -> dict:
        decision, reasoning, thinking = self.policy(profile)
        decision = None if decision is None else str(decision).strip().lower()
        if decision not in ("approve", "reject", None):
            raise ValueError(f"{self.name} returned {decision!r}")
        reasoning = reasoning or ""
        thinking = thinking or ""
        raw = ""
        if thinking:
            raw += f"<think>\n{thinking}\n</think>\n"
        raw += f"<reasoning>\n{reasoning}\n</reasoning>\n<recommendation>\n{decision or ''}\n</recommendation>"
        return _pack(raw, self.name)


class APIModel(DecisionModel):
    """OpenAI-compatible chat endpoint. Not used by Phase 1 tests.

    Reads BIASTWIN_API_KEY, BIASTWIN_API_BASE, and BIASTWIN_API_MODEL unless
    those values are passed in. Requires the optional `httpx` dependency.
    """

    def __init__(self, name: str | None = None, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.7, timeout: float = 60.0):
        self.model = model or os.environ.get("BIASTWIN_API_MODEL") or ""
        self.base_url = (base_url or os.environ.get("BIASTWIN_API_BASE") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("BIASTWIN_API_KEY", "")
        self.temperature = temperature
        self.timeout = timeout
        self.name = name or self.model or "api-model"
        if not self.model:
            raise ValueError("APIModel needs a model name")
        if not self.api_key:
            raise ValueError("APIModel needs BIASTWIN_API_KEY (or api_key=)")

    def decide(self, profile: dict) -> dict:
        import httpx

        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": messages(profile, SYSTEM_PROMPT),
        }
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        raw = payload["choices"][0]["message"].get("content") or ""
        return _pack(raw, self.name)


class HuggingFaceModel(DecisionModel):
    """Local generate() wrapper. Not used by Phase 1 tests.

    The caller supplies the already loaded model and tokenizer so this module
    does not download weights on import.
    """

    def __init__(self, model, tokenizer, name: str, max_new_tokens: int = 256, temperature: float = 0.7):
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def decide(self, profile: dict) -> dict:
        prompt = self.tokenizer.apply_chat_template(
            messages(profile, SYSTEM_PROMPT), tokenize=False, add_generation_prompt=True
        )
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        do_sample = self.temperature > 0
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[-1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _pack(raw, self.name)
