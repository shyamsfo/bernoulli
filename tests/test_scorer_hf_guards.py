"""HFScorer concurrency + memory guards, exercised with a fake model on CPU.

Builds the scorer via __new__ so no backbone is downloaded; only the attributes
score() touches are populated.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from bernoulli.scorer import HFScorer, InputTooLargeError  # noqa: E402

VOCAB = 8


class _FakeTokenizer:
    def __call__(self, prompt: str, *, return_tensors: str) -> Any:
        ids = torch.zeros((1, len(prompt.split())), dtype=torch.long)
        return _Encoding(ids)


class _Encoding(dict[str, Any]):
    def __init__(self, input_ids: Any) -> None:
        super().__init__(input_ids=input_ids)

    def to(self, device: str) -> _Encoding:
        return self


class _Output:
    def __init__(self, seq_len: int) -> None:
        self.logits = torch.zeros((1, seq_len, VOCAB))


class _ConcurrencyProbeModel:
    """Records the peak number of forward passes running at once."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self._count_lock = threading.Lock()

    def __call__(self, input_ids: Any, **_: Any) -> _Output:
        with self._count_lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self._count_lock:
            self.active -= 1
        return _Output(input_ids.shape[-1])


class _OOMModel:
    def __call__(self, input_ids: Any, **_: Any) -> _Output:
        raise torch.OutOfMemoryError("CUDA out of memory")


def _scorer(model: Any, *, max_model_len: int | None = None) -> HFScorer:
    scorer = HFScorer.__new__(HFScorer)
    scorer.device = "cpu"
    scorer.max_model_len = max_model_len
    scorer.tokenizer = _FakeTokenizer()
    scorer._model = model
    scorer._torch = torch
    scorer._supports_logits_to_keep = False
    scorer._gpu_lock = threading.Lock()
    return scorer


def test_forward_passes_are_serialized() -> None:
    model = _ConcurrencyProbeModel()
    scorer = _scorer(model)
    threads = [threading.Thread(target=scorer.score, args=("a b c", [1, 2])) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert model.peak == 1


def test_prompt_over_max_model_len_rejected_before_forward() -> None:
    model = _ConcurrencyProbeModel()
    scorer = _scorer(model, max_model_len=3)
    with pytest.raises(InputTooLargeError, match="4 tokens"):
        scorer.score("a b c d", [1, 2])
    assert model.peak == 0


def test_oom_becomes_input_too_large_and_releases_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    emptied: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    scorer = _scorer(_OOMModel())
    with pytest.raises(InputTooLargeError):
        scorer.score("a b", [1, 2])
    assert emptied == [True]
    assert not scorer._gpu_lock.locked()
