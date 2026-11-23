"""Synthetic inputs for the News/Law review tests: fake lake, fake EDA output, fake LLM.

Everything is generated text (see ``bronze_news_fakes``); nothing here is real article text.
Standard library only, so the core tests run in CI without pandas.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import bronze_news_fakes as fakes

from vietnamese_topic_classification.analysis.news_law_review.prompt import extract_article

TARGET_CLUSTER, CONTROL_CLUSTERS = 6, (3, 9)
CLUSTER_OF_TOPIC = {"politics": 3, "accident": 6, "sports": 9, "economy": 0}
TARGET_SIZE = 90  # the "accident" News articles of the fake lake
LAW_WORDS = set(fakes.TOPICS["law"])
SENSITIVE_WORDS = set(fakes.TOPICS["accident"])
# Politics and sports stand in for the two "clearly News" control clusters (elections, diplomacy).
NEWS_WORDS = set(fakes.TOPICS["politics"]) | set(fakes.TOPICS["sports"])


def write_eda_run(root: Path, bronze_sha256: str, rows: list[dict], *, seed: int = 3,
                  run_name: str | None = None, complete: bool = True,
                  drop_columns: tuple[str, ...] = ()) -> Path:
    """A fake ``bronze_news_eda/<run_id>`` folder with ``cluster_assignments.csv``."""
    name = run_name or f"bronze_news_{bronze_sha256[:8]}_seed42_0a1b2c3d"
    directory = root / name
    directory.mkdir(parents=True)
    rng = random.Random(seed)
    records = []
    skip = {"news-dup-a", "news-dup-b", "news-dup-c", "news-empty", "news-null", "news-url"}
    for row in rows:
        record_id = row["id"]
        if row["domain"] != "News" or record_id in skip:
            continue
        topic = record_id.split("-")[1]
        cluster = CLUSTER_OF_TOPIC[topic]
        index = int(record_id.rsplit("-", 1)[1])
        records.append({
            "id": record_id, "cluster_kmeans": cluster, "cluster_spectral": 0 if index % 4 else 1,
            "tsne_x": 0.1, "tsne_y": 0.2, "pca_x": 0.3, "pca_y": 0.4,
            "distance_to_centroid": round(rng.random(), 4)})
    records.append({"id": "news-url", "cluster_kmeans": 0, "cluster_spectral": 0, "tsne_x": 0,
                    "tsne_y": 0, "pca_x": 0, "pca_y": 0, "distance_to_centroid": 0.5})
    columns = [c for c in records[0] if c not in drop_columns]
    with (directory / "cluster_assignments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (directory / "eda_summary.json").write_text(
        json.dumps({"primary_config": "kmeans_k10"}), encoding="utf-8")
    if complete:
        (directory / "_COMPLETE.json").write_text(json.dumps({"run_id": name}), encoding="utf-8")
    return directory


def make_inputs(tmp_path: Path) -> dict:
    """Fake lake + fake EDA run. ``info['rows']`` are the Bronze rows."""
    lake = tmp_path / "lake"
    info = fakes.write_lake(lake)
    eda = write_eda_run(tmp_path / "eda_out", info["sha256"], info["rows"])
    return {"lake": lake, "eda_dir": eda, "rows": info["rows"], "sha256": info["sha256"],
            "info": info}


class FakeLLM:
    """A deterministic stand-in for the model: reads only the article part of the prompt.

    Law words -> Law_and_Government, accident words -> Sensitive_Subjects, politics words -> News,
    otherwise Khac. Confidence comes from a hash of the article. ``garbage`` (substrings of
    articles) makes the answer unparseable; ``fail_on_call`` raises on that call number.
    """

    def __init__(self, *, garbage: tuple[str, ...] = (), fail_on_call: int | None = None,
                 chatter: bool = True) -> None:
        self.garbage, self.fail_on_call, self.chatter = garbage, fail_on_call, chatter
        self.articles: list[str] = []  # every article text it was asked about
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("fake GPU out of memory")
        article = extract_article(prompt)
        self.articles.append(article)
        if any(g in article for g in self.garbage):
            return "tôi không chắc chắn"
        words = [w.strip(".").lower() for w in article.split()]
        scores = {
            "Law_and_Government": sum(w in LAW_WORDS for w in words),
            "Sensitive_Subjects": sum(w in SENSITIVE_WORDS for w in words),
            "News": sum(w in NEWS_WORDS for w in words),
        }
        label, best = max(scores.items(), key=lambda kv: kv[1])
        if best == 0:
            label = "Khac"
        digest = int(hashlib.sha1(article.encode("utf-8")).hexdigest()[:4], 16)
        payload = {"label": label, "confidence": ("thap", "trung_binh", "cao")[digest % 3],
                   "is_junk": digest % 25 == 0, "reason": f"Bài nói nhiều về {label}."}
        text = json.dumps(payload, ensure_ascii=False)
        return f"Kết quả:\n{text}\nHết." if self.chatter else text
