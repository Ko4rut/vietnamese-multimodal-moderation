"""Run the LLM over the selection in batches, with atomic checkpoints and strict resume.

``torch`` and ``transformers`` are imported only inside ``TransformersBackend.load``. Tests use
``FakeBackend``, which wraps a plain Python function (prompt -> answer string).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Protocol

from . import artifacts
from .config import NewsLawReviewConfig
from .prompt import PROMPT_VERSION, LabelGuide, build_prompt, result_row
from .selection import Selection

GPU_HELP = ("Chưa bật GPU. Vào menu Runtime → Change runtime type → chọn T4 GPU → Save, "
            "rồi chạy lại từ đầu (Runtime → Run all).")


class ResumeRefused(RuntimeError):
    """The saved results belong to a different configuration; start a new run instead."""


class Backend(Protocol):
    def load(self) -> dict[str, str]:
        """Load the model; return ``{"model_name", "model_revision"}`` (revision as resolved)."""

    def generate(self, prompts: list[str]) -> list[str]:
        """One answer string per prompt."""


class FakeBackend:
    """Test backend: ``fn`` maps a prompt to an answer string."""

    def __init__(self, fn: Callable[[str], str], *, revision: str = "fake-rev") -> None:
        self.fn, self.revision = fn, revision

    def load(self) -> dict[str, str]:
        return {"model_name": "fake", "model_revision": self.revision}

    def generate(self, prompts: list[str]) -> list[str]:
        return [self.fn(prompt) for prompt in prompts]


def require_gpu() -> None:
    """Raise a clear Vietnamese error if a CUDA GPU is not available (imports torch lazily)."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            'Thiếu thư viện chạy model. Cài bằng: python -m pip install -e ".[survey,local-llm]"'
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(GPU_HELP)


class TransformersBackend:
    """Qwen (or another chat model) in 4-bit nf4, greedy decoding. Same loading recipe as
    ``scripts/15_label_news_v3_local.py`` (that script is left untouched on purpose)."""

    def __init__(self, model_name: str, model_revision: str, max_new_tokens: int) -> None:
        self.model_name, self.model_revision = model_name, model_revision
        self.max_new_tokens = max_new_tokens
        self._torch: Any = None
        self._model: Any = None
        self._tokenizer: Any = None

    def load(self) -> dict[str, str]:
        require_gpu()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, revision=self.model_revision, trust_remote_code=False)
        if not tokenizer.chat_template:
            raise RuntimeError(f"Tokenizer của model không có chat template: {self.model_name}")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, revision=self.model_revision, quantization_config=quantization,
            torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
            trust_remote_code=False)
        model.eval()
        self._torch, self._model, self._tokenizer = torch, model, tokenizer
        resolved = str(getattr(model.config, "_commit_hash", None) or self.model_revision)
        return {"model_name": self.model_name, "model_revision": resolved}

    def generate(self, prompts: list[str]) -> list[str]:
        torch, model, tokenizer = self._torch, self._model, self._tokenizer
        rendered = []
        for prompt in prompts:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            if not isinstance(text, str):
                raise TypeError("Chat template phải trả về chuỗi")
            rendered.append(text)
        encoded = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
        encoded = encoded.to(model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=self.max_new_tokens, do_sample=False, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        width = encoded["input_ids"].shape[1]
        return tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)


def make_backend(cfg: NewsLawReviewConfig,
                 fake_fn: Callable[[str], str] | None = None) -> Backend:
    if cfg.llm_backend == "fake":
        if fake_fn is None:
            raise ValueError('LLM_BACKEND="fake" cần một hàm giả (chỉ dùng cho test)')
        return FakeBackend(fake_fn)
    return TransformersBackend(cfg.model_name, cfg.model_revision, cfg.max_new_tokens)


def run_fingerprint(cfg: NewsLawReviewConfig, guide: LabelGuide, selection: Selection) -> str:
    """Hash of everything that decides what the model is asked and how it answers.

    Batch size and checkpoint frequency are left out: they do not change the question.
    """
    blob = json.dumps({
        "backend": cfg.llm_backend, "model_name": cfg.model_name,
        "model_revision": cfg.model_revision, "label_guide_sha256": guide.sha256,
        "prompt_version": PROMPT_VERSION, "max_input_chars": cfg.max_input_chars,
        "max_new_tokens": cfg.max_new_tokens, "selection_digest": selection.digest(),
    }, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def load_results(path: str | Path, fingerprint: str,
                 valid_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Read saved results; refuse when they belong to another configuration."""
    results: dict[str, dict[str, Any]] = {}
    for row in artifacts.read_jsonl(path):
        record_id = row.get("id")
        if not isinstance(record_id, str) or record_id in results:
            raise ResumeRefused(f"{Path(path).name}: id thiếu hoặc lặp ({record_id!r}).")
        if row.get("fingerprint") != fingerprint:
            raise ResumeRefused(
                "Kết quả LLM đã lưu thuộc cấu hình khác (model, revision, label_guide, "
                "MAX_INPUT_CHARS, MAX_NEW_TOKENS hoặc bộ bài khác). Không resume: hãy dùng run "
                "mới (đổi OUTPUT_ROOT_OVERRIDE hoặc xóa thư mục run dở dang).")
        if record_id not in valid_ids:
            raise ResumeRefused(f"{Path(path).name}: id ngoài bộ bài hiện tại: {record_id}")
        if row.get("status") not in ("candidate", "parse_error"):
            raise ResumeRefused(f"{Path(path).name}: status lạ ở id {record_id}")
        results[record_id] = row
    return results


def _save(path: Path, selection: Selection, results: dict[str, dict[str, Any]]) -> None:
    artifacts.atomic_write_jsonl(
        path, (results[a.id] for a in selection.items if a.id in results))


def run_llm(selection: Selection, backend: Backend, cfg: NewsLawReviewConfig, guide: LabelGuide,
            results_path: str | Path, *, log: Callable[[str], None] = print,
            clock: Callable[[], float] = time.perf_counter) -> tuple[dict[str, dict], dict]:
    """Run (or resume) the model on every article; return ``(results by id, stats)``.

    Resume: articles already ``candidate`` are skipped, ``parse_error`` ones are asked again.
    Results are saved atomically every ``checkpoint_every`` batches, on the last batch, and
    before an exception propagates. Article text is never printed.
    """
    path = Path(results_path)
    fingerprint = run_fingerprint(cfg, guide, selection)
    valid_ids = {a.id for a in selection.items}
    results = load_results(path, fingerprint, valid_ids) if path.exists() else {}
    done_before = sum(r["status"] == "candidate" for r in results.values())
    pending = [a for a in selection.items if results.get(a.id, {}).get("status") != "candidate"]
    stats: dict[str, Any] = {
        "total": len(selection.items), "already_done": done_before, "asked_now": len(pending),
        "seconds": 0.0, "seconds_per_article": None, "fingerprint": fingerprint,
        "batch_size": cfg.batch_size,
    }
    if not pending:
        log(f"Tất cả {len(selection.items)} bài đã có kết quả: không cần gọi model.")
        models = {(r.get("model_name"), r.get("model_revision")) for r in results.values()}
        stats["model"] = (
            dict(zip(("model_name", "model_revision"), next(iter(models)))) if models else {})
        return results, stats

    if done_before:
        log(f"Resume: bỏ qua {done_before} bài đã xong, hỏi lại {len(pending)} bài "
            f"(gồm {sum(r['status'] == 'parse_error' for r in results.values())} bài lỗi parse).")
    info = backend.load()
    stats["model"] = info
    for row in results.values():
        if row["status"] == "candidate" and row.get("model_revision") != info["model_revision"]:
            raise ResumeRefused(
                f"Revision model đã đổi ({row.get('model_revision')} → {info['model_revision']}) "
                "so với lần chạy trước. Không trộn hai bản model: dùng run mới.")
    total_batches = (len(pending) + cfg.batch_size - 1) // cfg.batch_size
    started = clock()
    for batch_no, start in enumerate(range(0, len(pending), cfg.batch_size), 1):
        batch = pending[start:start + cfg.batch_size]
        prompts = [build_prompt(guide, a.input_text, cfg.max_input_chars)[0] for a in batch]
        try:
            responses = backend.generate(prompts)
            if len(responses) != len(batch):
                raise RuntimeError(
                    f"Backend trả {len(responses)} câu cho {len(batch)} prompt")
        except Exception:
            _save(path, selection, results)  # keep what is done, then let the error show
            raise
        for article, response in zip(batch, responses):
            row = result_row(article.id, response, input_truncated=article.input_truncated)
            row.update(fingerprint=fingerprint, model_name=info["model_name"],
                       model_revision=info["model_revision"])
            results[article.id] = row
        if batch_no % cfg.checkpoint_every == 0 or batch_no == total_batches:
            _save(path, selection, results)
        elapsed = clock() - started
        done_now = min(start + len(batch), len(pending))
        errors = sum(r["status"] == "parse_error" for r in results.values())
        log(f"Lô {batch_no}/{total_batches} | xong {done_now}/{len(pending)} bài | "
            f"{elapsed:.0f} giây ({elapsed / done_now:.1f} giây/bài) | lỗi parse: {errors}")
    stats["seconds"] = round(clock() - started, 1)
    stats["seconds_per_article"] = round(stats["seconds"] / len(pending), 2)
    return results, stats
