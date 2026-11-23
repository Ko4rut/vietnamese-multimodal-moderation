"""Offline unit tests for the News/Law LLM review package (no GPU, torch, network or real text)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import replace

import news_law_review_fakes as nf
import pytest

from vietnamese_topic_classification.analysis.news_law_review import (
    artifacts,
    decide,
    evaluate,
    inputs,
    part_b,
    prompt,
    review_sheet,
    runner,
    selection,
)
from vietnamese_topic_classification.analysis.news_law_review.config import (
    LAW,
    LLM_LABELS,
    NEWS,
    SENSITIVE,
    NewsLawReviewConfig,
)

SHA = "a" * 64
GUIDE_SHA = "b" * 64


def make_cfg(**overrides) -> NewsLawReviewConfig:
    base = dict(expected_target_size=nf.TARGET_SIZE, llm_backend="fake", batch_size=7,
                checkpoint_every=2)
    base.update(overrides)
    return NewsLawReviewConfig(**base)


@pytest.fixture()
def world(tmp_path):
    """Fake lake + EDA run, loaded and selected (default config)."""
    data = nf.make_inputs(tmp_path)
    cfg = make_cfg()
    pool = inputs.load_bronze_pool(data["lake"], cfg, log=lambda _: None)
    eda = inputs.load_eda_assignments(data["eda_dir"], cfg, bronze_sha256=pool.sha256,
                                      bronze_news_ids=set(pool.news_texts))
    sel = selection.build_selection(cfg, pool, eda)
    return {"cfg": cfg, "pool": pool, "eda": eda, "selection": sel, "data": data,
            "guide": prompt.load_label_guide(), "tmp": tmp_path}


# ------------------------------------------------------------------ config


def test_run_id_and_hash_follow_the_spec() -> None:
    cfg = make_cfg()
    run_id = cfg.run_id(SHA, GUIDE_SHA)
    assert run_id.startswith("news_law_review_aaaaaaaa_seed42_")
    assert len(run_id.rsplit("_", 1)[1]) == 8
    # model, label guide, Bronze, seed and the selection settings change the id ...
    assert make_cfg(model_name="other/model").run_id(SHA, GUIDE_SHA) != run_id
    assert cfg.run_id(SHA, "c" * 64) != run_id
    assert cfg.run_id("d" * 64, GUIDE_SHA) != run_id
    assert make_cfg(seed=1).run_id(SHA, GUIDE_SHA) != run_id
    assert make_cfg(target_cluster=5).run_id(SHA, GUIDE_SHA) != run_id
    # ... speed knobs, the gates and the reviewer do not (Part B may run in a new session)
    same = make_cfg(batch_size=1, checkpoint_every=9, reviewer_name="An", gate_control_min=0.9,
                    gate_review_min_correct=18)
    assert same.run_id(SHA, GUIDE_SHA) == run_id
    with pytest.raises(ValueError):
        cfg.run_id("xyz", GUIDE_SHA)


def test_from_mapping_reads_notebook_globals_and_validates() -> None:
    cfg = NewsLawReviewConfig.from_mapping({
        "SEED": 7, "CONTROL_NEWS_CLUSTERS": [3, 9], "LLM_BACKEND": "fake", "UNRELATED": 1})
    assert cfg.seed == 7 and cfg.control_news_clusters == (3, 9)
    for bad in ({"llm_backend": "gpt"}, {"min_confidence_to_change": "rat_cao"},
                {"gate_control_min": 0}, {"gate_review_min_correct": 99},
                {"control_news_clusters": (6,)}, {"seed": -1}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            make_cfg(**bad)


def test_importing_the_package_never_loads_torch() -> None:
    code = ("import sys, vietnamese_topic_classification.analysis.news_law_review.runner as r, "
            "vietnamese_topic_classification.analysis.news_law_review.part_b;"
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


# ------------------------------------------------------------------ label guide and prompt


def test_label_guide_has_labels_examples_and_boundary_cases() -> None:
    guide = prompt.load_label_guide()
    assert set(guide.data["labels"]) == set(LLM_LABELS)
    for label in (LAW, SENSITIVE, NEWS):
        assert len(guide.data["examples"][label]) >= 2
    boundaries = {e["boundary"] for items in guide.data["examples"].values() for e in items
                  if e.get("boundary")}
    assert set(guide.data["required_boundary_cases"]) <= boundaries
    assert len(guide.sha256) == 64


def test_label_guide_rejects_missing_boundary_example(tmp_path) -> None:
    import yaml

    data = yaml.safe_load(prompt.DEFAULT_GUIDE_PATH.read_text(encoding="utf-8"))
    data["required_boundary_cases"].append("khong_co_vi_du")
    path = tmp_path / "guide.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(prompt.LabelGuideError, match="khong_co_vi_du"):
        prompt.load_label_guide(path)


def test_prompt_is_neutral_complete_and_pure() -> None:
    guide = prompt.load_label_guide()
    text_a, text_b = "Quốc hội thảo luận. " * 5, "Xe tải va chạm.   Hiện trường\n\nrộng."
    prompt_a, _ = prompt.build_prompt(guide, text_a, 1500)
    prompt_b, _ = prompt.build_prompt(guide, text_b, 1500)
    for label in LLM_LABELS:
        assert label in prompt_a
    lowered = prompt_a.lower()
    for forbidden in ("cụm", "cluster", "expected", "kmeans", "bị nghi", "nhãn gốc", "domain"):
        assert forbidden not in lowered, forbidden
    assert "Bài này thuộc nhãn nào?" in prompt_a
    # pure function of (guide, text): two prompts differ only by the article text
    body_a, _ = prompt.prepare_input(text_a, 1500)
    body_b, _ = prompt.prepare_input(text_b, 1500)
    assert prompt_a.replace(body_a, "@") == prompt_b.replace(body_b, "@")
    assert prompt.extract_article(prompt_b) == body_b == "Xe tải va chạm. Hiện trường rộng."


def test_prompt_truncates_to_max_input_chars_and_flags_it() -> None:
    guide = prompt.load_label_guide()
    long_text = "chữ " * 400
    text, truncated = prompt.prepare_input(long_text, 100)
    assert truncated and len(text) <= 100
    built, flag = prompt.build_prompt(guide, long_text, 100)
    assert flag is True and prompt.extract_article(built) == text
    short, flag = prompt.build_prompt(guide, "ngắn", 100)
    assert flag is False and prompt.extract_article(short) == "ngắn"
    exact, flag = prompt.prepare_input("x" * 100, 100)
    assert (len(exact), flag) == (100, False)
    nfd = "Tiếng Việt"
    assert prompt.normalize_input(nfd) == prompt.normalize_input("Tiếng Việt")


GOOD = '{"label": "Law_and_Government", "confidence": "cao", "is_junk": false, "reason": "Xét xử."}'


def test_parse_valid_json_and_json_with_extra_text() -> None:
    parsed = prompt.parse_response(GOOD)
    assert parsed == {"label": LAW, "confidence": "cao", "is_junk": False, "reason": "Xét xử."}
    wrapped = f"Dưới đây là kết quả:\n```json\n{GOOD}\n```\nHy vọng hữu ích. {{ngoặc}}"
    assert prompt.parse_response(wrapped)["label"] == LAW
    long_reason = GOOD.replace("Xét xử.", "a" * 500)
    assert len(prompt.parse_response(long_reason)["reason"]) == prompt.MAX_REASON_CHARS


@pytest.mark.parametrize("response", [
    '{"label": "Sports", "confidence": "cao", "is_junk": false, "reason": "x"}',      # unknown label
    '{"label": "News", "confidence": "rat_cao", "is_junk": false, "reason": "x"}',    # unknown conf
    '{"label": "News", "confidence": 0.9, "is_junk": false, "reason": "x"}',          # numeric conf
    '{"label": "News", "confidence": "cao", "is_junk": "no", "reason": "x"}',         # junk not bool
    '{"label": "News", "confidence": "cao", "is_junk": false}',                       # no reason
    '{"label": "News", "confidence": "cao", "is_junk": false, "reason": "  "}',       # blank reason
    "Tôi nghĩ đây là bài về luật.",                                                   # no JSON
    '{"label": "News", "confidence": "cao"',                                          # broken JSON
    '["News"]', "",
])
def test_parse_errors_never_guess_a_label(response) -> None:
    with pytest.raises(prompt.ParseError):
        prompt.parse_response(response)
    row = prompt.result_row("x1", response, input_truncated=True)
    assert row["status"] == "parse_error" and "label" not in row and row["error"]
    assert row["input_truncated"] is True


def test_result_row_for_a_good_answer() -> None:
    row = prompt.result_row("x1", GOOD, input_truncated=False)
    assert row["status"] == "candidate" and row["label"] == LAW and "error" not in row
    assert prompt.result_row("x2", None, input_truncated=False)["status"] == "parse_error"


# ------------------------------------------------------------------ inputs and selection


def test_bronze_pool_reads_news_and_law_only(world) -> None:
    pool = world["pool"]
    assert pool.sha256 == world["data"]["sha256"]
    assert pool.label_counts["News"] == len(
        [r for r in world["data"]["rows"] if r["domain"] == "News"])
    assert "Health" in pool.label_counts and len(pool.law_texts) == 60
    assert "news-empty" not in pool.news_texts  # empty text is not usable
    assert "news-politics-1" in pool.duplicate_ids  # the fake lake repeats this id


def test_selection_is_target_cluster_with_core_and_edge(world) -> None:
    sel, eda = world["selection"], world["eda"]
    target = sel.by_set(selection.TARGET)
    assert {a.id for a in target} == {r.id for r in eda.rows if r.cluster == nf.TARGET_CLUSTER}
    assert len(target) == nf.TARGET_SIZE
    rows = [r for r in eda.rows if r.cluster == nf.TARGET_CLUSTER]
    labels, info = selection.label_core_edge(rows)
    ordered = sorted(r.distance for r in rows)
    median = (ordered[44] + ordered[45]) / 2
    assert info["median_distance"] == pytest.approx(median)
    assert info["majority_spectral_cluster"] == 0
    for r in rows:
        should_be_core = r.distance <= median and r.spectral == 0
        assert labels[r.id] == (selection.CORE if should_be_core else selection.EDGE)
    # an article close to the centre but in a minority Spectral cluster is still "edge"
    assert any(r.distance <= median and r.spectral != 0 for r in rows)
    assert sel.info["target_core"] + sel.info["target_edge"] == nf.TARGET_SIZE
    assert sel.info["target_core"] == sum(v == selection.CORE for v in labels.values())


def test_control_sets_size_labels_and_no_overlap(world) -> None:
    sel, cfg = world["selection"], world["cfg"]
    law = sel.by_set(selection.CONTROL_LAW)
    news = sel.by_set(selection.CONTROL_NEWS)
    assert len(law) == 30 and len(news) == 30
    assert {a.expected_label for a in law} == {LAW}
    assert {a.expected_label for a in news} == {NEWS}
    assert all(a.id.startswith("Law_and_Government-") for a in law)
    assert {a.cluster for a in news} == set(cfg.control_news_clusters)
    assert [sum(a.cluster == c for a in news) for c in cfg.control_news_clusters] == [15, 15]
    ids = [a.id for a in sel.items]
    assert len(ids) == len(set(ids)) == 90 + 60
    assert "news-politics-1" not in ids  # ambiguous id is never used as a control
    # core articles are preferred: every control article is core when enough core exist
    assert all(a.core_or_edge == selection.CORE for a in news)
    assert all(a.expected_label == "" for a in sel.by_set(selection.TARGET))
    assert len({a.set for a in sel.items[:12]}) > 1  # shuffled, not grouped by set


def test_selection_is_deterministic_per_seed(world) -> None:
    cfg, pool, eda = world["cfg"], world["pool"], world["eda"]
    again = selection.build_selection(make_cfg(), pool, eda)
    assert [a.id for a in again.items] == [a.id for a in world["selection"].items]
    assert again.digest() == world["selection"].digest()
    other = selection.build_selection(make_cfg(seed=1), pool, eda)
    assert [a.id for a in other.items] != [a.id for a in world["selection"].items]
    assert {a.id for a in other.by_set(selection.TARGET)} == {
        a.id for a in world["selection"].by_set(selection.TARGET)}
    assert cfg.seed == 42


def test_selection_round_trips_through_the_internal_csv(world, tmp_path) -> None:
    path = selection.write_selection(tmp_path / artifacts.SELECTION, world["selection"])
    assert path.name.endswith("INTERNAL.csv")
    back = selection.read_selection(path)
    assert back == world["selection"].items


def test_too_few_candidates_is_an_error(world) -> None:
    with pytest.raises(inputs.InputError, match="cần"):
        selection.build_selection(make_cfg(control_per_label=100), world["pool"], world["eda"])


def test_input_checks_fail_with_clear_messages(tmp_path) -> None:
    data = nf.make_inputs(tmp_path)
    cfg = make_cfg()
    pool = inputs.load_bronze_pool(data["lake"], cfg, log=lambda _: None)
    ids = set(pool.news_texts)

    def load(directory, **kw):
        return inputs.load_eda_assignments(
            directory, kw.pop("cfg", cfg), bronze_sha256=kw.pop("sha", pool.sha256),
            bronze_news_ids=kw.pop("ids", ids))

    assert load(data["eda_dir"]).run_name.startswith("bronze_news_")
    with pytest.raises(inputs.InputError, match="Không thấy thư mục"):
        load(tmp_path / "missing")
    with pytest.raises(inputs.InputError, match="sha8"):
        load(data["eda_dir"], sha="f" * 64)
    with pytest.raises(inputs.InputError, match="CLUSTER_COLUMN"):
        load(data["eda_dir"], cfg=make_cfg(cluster_column="cluster_birch"))
    with pytest.raises(inputs.InputError, match="không có trong Bronze"):
        load(data["eda_dir"], ids=ids - {"news-accident-3"})
    with pytest.raises(inputs.InputError, match="kỳ vọng 344"):
        load(data["eda_dir"], cfg=make_cfg(expected_target_size=344))
    assert load(data["eda_dir"], cfg=make_cfg(expected_target_size=None))

    no_complete = nf.write_eda_run(tmp_path / "e2", pool.sha256, data["rows"], complete=False)
    with pytest.raises(inputs.InputError, match="_COMPLETE.json"):
        load(no_complete)
    no_column = nf.write_eda_run(tmp_path / "e3", pool.sha256, data["rows"],
                                 drop_columns=("cluster_spectral",))
    with pytest.raises(inputs.InputError, match="cluster_spectral"):
        load(no_column)
    no_distance = nf.write_eda_run(tmp_path / "e4", pool.sha256, data["rows"],
                                   drop_columns=("distance_to_centroid",))
    with pytest.raises(inputs.InputError, match="distance_to_centroid"):
        load(no_distance)
    bad_name = nf.write_eda_run(tmp_path / "e5", pool.sha256, data["rows"], run_name="my_run")
    with pytest.raises(inputs.InputError, match="Tên thư mục EDA"):
        load(bad_name)
    other_bronze = tmp_path / "e6"
    wrong = nf.write_eda_run(other_bronze, "0" * 64, data["rows"])
    with pytest.raises(inputs.InputError, match="sha8=00000000"):
        load(wrong)


def test_malformed_assignment_values_name_the_row(tmp_path) -> None:
    data = nf.make_inputs(tmp_path)
    cfg = make_cfg()
    path = data["eda_dir"] / "cluster_assignments.csv"
    text = path.read_text(encoding="utf-8").splitlines()
    parts = text[3].split(",")
    parts[1] = "abc"
    text[3] = ",".join(parts)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    with pytest.raises(inputs.InputError, match="dòng 4"):
        inputs.load_eda_assignments(data["eda_dir"], cfg, bronze_sha256=data["sha256"])


def test_eda_warning_when_primary_config_is_not_the_cluster_algorithm(tmp_path) -> None:
    data = nf.make_inputs(tmp_path)
    (data["eda_dir"] / "eda_summary.json").write_text(
        json.dumps({"primary_config": "gmm_k8"}), encoding="utf-8")
    eda = inputs.load_eda_assignments(data["eda_dir"], make_cfg(), bronze_sha256=data["sha256"])
    assert eda.warnings and "gmm_k8" in eda.warnings[0]


# ------------------------------------------------------------------ runner


def run(world, llm, path, **cfg_overrides):
    cfg = replace(world["cfg"], **cfg_overrides)
    backend = runner.FakeBackend(llm)
    return runner.run_llm(world["selection"], backend, cfg, world["guide"], path,
                          log=lambda _: None)


def test_runner_writes_checkpoint_and_all_results(world, tmp_path) -> None:
    path = tmp_path / artifacts.LLM_RESULTS
    llm = nf.FakeLLM()
    results, stats = run(world, llm, path)
    assert len(results) == 150 == stats["asked_now"] and llm.calls == 150
    assert not list(tmp_path.glob("*.tmp"))
    saved = artifacts.read_jsonl(path)
    assert [r["id"] for r in saved] == [a.id for a in world["selection"].items]
    assert all(r["status"] == "candidate" and r["model_revision"] == "fake-rev" for r in saved)
    assert stats["seconds_per_article"] is not None


def test_runner_checkpoints_before_a_crash_and_resumes(world, tmp_path) -> None:
    path = tmp_path / artifacts.LLM_RESULTS
    crashing = nf.FakeLLM(fail_on_call=40)  # batch size 7 -> the 6th batch fails
    with pytest.raises(RuntimeError, match="out of memory"):
        run(world, crashing, path)
    partial = artifacts.read_jsonl(path)
    assert 0 < len(partial) < 150
    saved_texts = {a.input_text for a in world["selection"].items
                   if a.id in {r["id"] for r in partial}}
    resumed = nf.FakeLLM()
    results, stats = run(world, resumed, path)
    assert len(results) == 150 and stats["already_done"] == len(partial)
    assert resumed.calls == 150 - len(partial)
    assert not saved_texts & set(resumed.articles)  # saved articles are not asked again
    again = nf.FakeLLM()
    _, stats = run(world, again, path)
    assert again.calls == 0 and stats["asked_now"] == 0


def test_resume_asks_parse_errors_again(world, tmp_path) -> None:
    path = tmp_path / artifacts.LLM_RESULTS
    target_text = world["selection"].by_set(selection.TARGET)[0].input_text
    results, _ = run(world, nf.FakeLLM(garbage=(target_text,)), path)
    errors = [i for i, r in results.items() if r["status"] == "parse_error"]
    assert len(errors) == 1
    fixed = nf.FakeLLM()
    results, stats = run(world, fixed, path)
    assert fixed.calls == 1 and stats["asked_now"] == 1
    assert all(r["status"] == "candidate" for r in results.values())


@pytest.mark.parametrize("change", [
    {"model_name": "another/model"}, {"max_input_chars": 1000}, {"max_new_tokens": 99},
    {"model_revision": "abc"},
])
def test_resume_is_refused_when_the_configuration_changed(world, tmp_path, change) -> None:
    path = tmp_path / artifacts.LLM_RESULTS
    run(world, nf.FakeLLM(), path)
    with pytest.raises(runner.ResumeRefused, match="run mới"):
        run(world, nf.FakeLLM(), path, **change)


def test_resume_is_refused_for_another_label_guide_or_selection(world, tmp_path) -> None:
    path = tmp_path / artifacts.LLM_RESULTS
    run(world, nf.FakeLLM(), path)
    other_guide = replace(world["guide"], sha256="9" * 64)
    with pytest.raises(runner.ResumeRefused):
        runner.run_llm(world["selection"], runner.FakeBackend(nf.FakeLLM()), world["cfg"],
                       other_guide, path, log=lambda _: None)
    other = selection.build_selection(make_cfg(seed=1), world["pool"], world["eda"])
    with pytest.raises(runner.ResumeRefused):
        runner.run_llm(other, runner.FakeBackend(nf.FakeLLM()), world["cfg"], world["guide"],
                       path, log=lambda _: None)


def test_resume_is_refused_when_the_resolved_model_revision_moved(world, tmp_path) -> None:
    path = tmp_path / artifacts.LLM_RESULTS
    run(world, nf.FakeLLM(garbage=(world["selection"].items[0].input_text,)), path)
    moved = runner.FakeBackend(nf.FakeLLM(), revision="new-commit")
    with pytest.raises(runner.ResumeRefused, match="Revision"):
        runner.run_llm(world["selection"], moved, world["cfg"], world["guide"], path,
                       log=lambda _: None)


def test_runner_progress_log_has_no_article_text(world, tmp_path) -> None:
    lines: list[str] = []
    runner.run_llm(world["selection"], runner.FakeBackend(nf.FakeLLM()), world["cfg"],
                   world["guide"], tmp_path / "r.jsonl", log=lines.append)
    joined = "\n".join(lines)
    assert "giây/bài" in joined
    assert not any(a.input_text[:30] in joined for a in world["selection"].items)


def test_make_backend_and_missing_dependencies(monkeypatch) -> None:
    assert isinstance(runner.make_backend(make_cfg(), nf.FakeLLM()), runner.FakeBackend)
    with pytest.raises(ValueError):
        runner.make_backend(make_cfg())
    real = runner.make_backend(NewsLawReviewConfig())
    assert isinstance(real, runner.TransformersBackend)
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    with pytest.raises(RuntimeError, match="local-llm"):
        real.load()


# ------------------------------------------------------------------ gate 1


def fake_results(articles, answers: dict[str, str | None]) -> dict:
    """Results where each article answers ``answers[id]`` (None -> parse_error)."""
    out = {}
    for a in articles:
        label = answers.get(a.id, a.expected_label or NEWS)
        if label is None:
            out[a.id] = {"id": a.id, "status": "parse_error", "error": "x"}
        else:
            out[a.id] = {"id": a.id, "status": "candidate", "label": label,
                         "confidence": "cao", "is_junk": False, "reason": "r"}
    return out


def test_gate_one_rates_and_boundary(world) -> None:
    items, cfg = world["selection"].items, world["cfg"]
    law = [a.id for a in items if a.set == selection.CONTROL_LAW]
    news = [a.id for a in items if a.set == selection.CONTROL_NEWS]
    perfect = evaluate.evaluate_controls(items, fake_results(items, {}), cfg)
    assert perfect["passed"] and perfect["control_law"]["rate"] == 1.0

    # exactly 80% of both sets (24/30) passes the 0.80 gate
    answers = {i: "News" for i in law[:6]} | {i: "Law_and_Government" for i in news[:6]}
    boundary = evaluate.evaluate_controls(items, fake_results(items, answers), cfg)
    assert boundary["control_law"]["correct"] == 24 and boundary["control_news"]["correct"] == 24
    assert boundary["passed"]
    # one more mistake in either set fails it
    answers[law[6]] = "Khac"
    one_down = evaluate.evaluate_controls(items, fake_results(items, answers), cfg)
    assert one_down["control_law"]["correct"] == 23 and not one_down["passed"]
    assert "KHÔNG ĐẠT" in evaluate.gate_control_message(one_down)
    assert "KHÔNG được dùng" in evaluate.gate_control_message(one_down)
    assert "ĐẠT" in evaluate.gate_control_message(perfect)


def test_gate_one_counts_parse_errors_as_wrong_and_builds_the_confusion(world) -> None:
    items, cfg = world["selection"].items, world["cfg"]
    law = [a.id for a in items if a.set == selection.CONTROL_LAW]
    answers = {i: None for i in law[:7]} | {i: "Sensitive_Subjects" for i in law[7:9]}
    gate = evaluate.evaluate_controls(items, fake_results(items, answers), cfg)
    assert gate["control_law"]["correct"] == 21 and gate["control_law"]["parse_errors"] == 7
    assert not gate["passed"]
    row = gate["confusion"]["control_law:Law_and_Government"]
    assert row["parse_error"] == 7 and row["Sensitive_Subjects"] == 2 and row[LAW] == 21
    assert sum(row.values()) == 30
    assert gate["confusion"]["control_news:News"]["News"] == 30
    # a missing result is wrong too
    partial = fake_results(items, {})
    del partial[law[0]]
    assert evaluate.evaluate_controls(items, partial, cfg)["control_law"]["correct"] == 29


def test_rate_passes_has_no_float_surprises() -> None:
    assert evaluate.rate_passes(24, 30, 0.8) and not evaluate.rate_passes(23, 30, 0.8)
    assert evaluate.rate_passes(8, 10, 0.8) and not evaluate.rate_passes(0, 0, 0.8)
    assert evaluate.rate_passes(7, 10, 0.7)


def test_suggested_change_needs_label_and_confidence() -> None:
    def candidate(label, confidence):
        return {"status": "candidate", "label": label, "confidence": confidence}

    assert evaluate.is_suggested_change(candidate(LAW, "cao"), "trung_binh")
    assert evaluate.is_suggested_change(candidate(SENSITIVE, "trung_binh"), "trung_binh")
    assert not evaluate.is_suggested_change(candidate(LAW, "thap"), "trung_binh")
    assert evaluate.is_suggested_change(candidate(LAW, "thap"), "thap")
    assert not evaluate.is_suggested_change(candidate(LAW, "trung_binh"), "cao")
    for label in (NEWS, "Khac", "Khong_chac"):
        assert not evaluate.is_suggested_change(candidate(label, "cao"), "thap")
    assert not evaluate.is_suggested_change({"status": "parse_error"}, "thap")
    assert not evaluate.is_suggested_change(None, "thap")


def target_world(world, mix: dict[str, tuple[str, str]] | None = None):
    """Results for the target articles from a repeating pattern of (label, confidence)."""
    pattern = [(LAW, "cao"), (SENSITIVE, "trung_binh"), (NEWS, "cao"), (LAW, "thap"),
               ("Khong_chac", "cao")]
    items = world["selection"].items
    results = fake_results(items, {})
    for number, article in enumerate(world["selection"].by_set(selection.TARGET)):
        label, confidence = pattern[number % len(pattern)]
        results[article.id].update(label=label, confidence=confidence, is_junk=number % 11 == 0)
    return results


def test_target_summary_counts_by_label_confidence_edge_and_junk(world) -> None:
    results = target_world(world)
    results[world["selection"].by_set(selection.TARGET)[4].id] = {
        "id": "x", "status": "parse_error", "error": "e"}
    targets = evaluate.classify_targets(world["selection"].items, results, world["cfg"])
    assert len(targets) == nf.TARGET_SIZE and all("text" not in t for t in targets)
    summary = evaluate.summarize_targets(targets, world["cfg"])
    assert summary["n"] == 90 and summary["core"] + summary["edge"] == 90
    assert sum(summary["by_label"].values()) == 90 and summary["by_label"]["parse_error"] == 1
    assert summary["parse_errors"] == 1
    assert summary["suggested_change"] == sum(t["suggested_change"] for t in targets)
    assert summary["suggested_change"] + summary["keep_news"] == 90
    assert sum(summary["suggested_change_by_label"].values()) == summary["suggested_change"]
    assert sum(sum(v.values()) for v in summary["label_by_core_edge"].values()) == 90
    assert summary["junk"] == sum(t["is_junk"] for t in targets) > 0
    low = evaluate.summarize_targets(
        evaluate.classify_targets(world["selection"].items, results,
                                  replace(world["cfg"], min_confidence_to_change="thap")),
        replace(world["cfg"], min_confidence_to_change="thap"))
    assert low["suggested_change"] > summary["suggested_change"]


# ------------------------------------------------------------------ review sheet


def make_targets(world, results=None):
    results = results or target_world(world)
    return evaluate.classify_targets(world["selection"].items, results, world["cfg"])


def test_review_sheet_groups_sizes_and_columns(world, tmp_path) -> None:
    targets = make_targets(world)
    rows = review_sheet.select_review_rows(targets, world["selection"].items, world["cfg"])
    assert len(rows) == 30
    assert sum(r["group"] == "de_xuat_doi" for r in rows) == 20
    assert sum(r["group"] == "giu_news" for r in rows) == 10
    by_id = {t["id"]: t for t in targets}
    assert all(by_id[r["id"]]["suggested_change"] == (r["group"] == "de_xuat_doi") for r in rows)
    assert [r["review_no"] for r in rows] == list(range(1, 31))
    assert {r["human_verdict"] for r in rows} == {""}
    assert all(len(r["excerpt"]) <= world["cfg"].excerpt_chars for r in rows)
    assert len({r["id"] for r in rows}) == 30
    again = review_sheet.select_review_rows(targets, world["selection"].items, world["cfg"])
    assert again == rows  # same seed, same sample and order
    path = review_sheet.write_review_sheet(tmp_path / artifacts.REVIEW_SHEET, rows)
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # utf-8-sig, so Sheets/Excel show Vietnamese correctly
    with path.open(encoding="utf-8-sig", newline="") as handle:
        assert next(csv.reader(handle)) == list(review_sheet.COLUMNS)
    assert review_sheet.read_exported_sheet(path)[0]["id"] == rows[0]["id"]


def test_review_sheet_takes_all_when_there_are_fewer_than_requested(world) -> None:
    results = fake_results(world["selection"].items, {})
    for number, article in enumerate(world["selection"].by_set(selection.TARGET)):
        results[article.id].update(label=LAW if number < 5 else NEWS)
    targets = make_targets(world, results)
    rows = review_sheet.select_review_rows(targets, world["selection"].items, world["cfg"])
    assert sum(r["group"] == "de_xuat_doi" for r in rows) == 5
    assert sum(r["group"] == "giu_news" for r in rows) == 10
    nothing = fake_results(world["selection"].items, {})
    for article in world["selection"].by_set(selection.TARGET):
        nothing[article.id]["label"] = NEWS
    rows = review_sheet.select_review_rows(make_targets(world, nothing),
                                           world["selection"].items, world["cfg"])
    assert sum(r["group"] == "de_xuat_doi" for r in rows) == 0 and len(rows) == 10


def test_formula_like_cells_are_neutralised(world) -> None:
    targets = make_targets(world)
    items = [replace(a, input_text="=HYPERLINK(1) " + a.input_text) for a in
             world["selection"].items]
    rows = review_sheet.select_review_rows(targets, items, world["cfg"])
    assert all(not r["excerpt"].startswith("=") for r in rows)


def write_filled(tmp_path, rows, mutate=None, name="filled.csv", encoding="utf-8-sig"):
    filled = [dict(r) for r in rows]
    for row in filled:
        row["human_verdict"] = "dung"
    if mutate:
        mutate(filled)
    path = tmp_path / name
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_sheet.COLUMNS))
        writer.writeheader()
        writer.writerows(filled)
    return path


@pytest.fixture()
def sheet(world):
    targets = make_targets(world)
    rows = review_sheet.select_review_rows(targets, world["selection"].items, world["cfg"])
    return {"targets": targets, "rows": rows}


def test_filled_sheet_is_read_back(sheet, tmp_path) -> None:
    def mutate(rows):
        rows[1].update(human_verdict=" SAI ", human_label="News", note="tin chính trị")
        rows[2]["human_verdict"] = "Dung"

    path = write_filled(tmp_path, sheet["rows"], mutate)
    rows = review_sheet.read_filled_sheet(path, sheet["rows"])
    assert len(rows) == 30 and rows[1]["verdict"] == "sai" and rows[1]["human_label"] == "News"
    assert rows[1]["note"] == "tin chính trị" and rows[0]["verdict"] == "dung"
    plain = write_filled(tmp_path, sheet["rows"], name="plain.csv", encoding="utf-8")
    assert len(review_sheet.read_filled_sheet(plain, sheet["rows"])) == 30  # Sheets: no BOM
    trailing = tmp_path / "trailing.csv"
    trailing.write_text(path.read_text(encoding="utf-8-sig") + ",,,,,,,,,,\n\n",
                        encoding="utf-8-sig")
    assert len(review_sheet.read_filled_sheet(trailing, sheet["rows"])) == 30


def test_filled_sheet_errors_name_the_exact_rows(sheet, tmp_path) -> None:
    rows = sheet["rows"]

    def mutate(filled):
        filled[0]["human_verdict"] = ""                                   # row 2
        filled[1]["human_verdict"] = "ok"                                 # row 3
        filled[2].update(human_verdict="sai", human_label="Law")          # row 4
        filled[3].update(human_verdict="sai", human_label="")             # row 5
        filled[4].update(human_verdict="dung", human_label="News")        # row 6
        filled[5]["group"] = "giu_news" if rows[5]["group"] == "de_xuat_doi" else "de_xuat_doi"
        filled[6]["id"] = "khong-co-id"                                   # row 8
        del filled[7]                                                     # a missing row
        filled.append(dict(filled[8]))                                    # a duplicate id

    path = write_filled(tmp_path, rows, mutate)
    with pytest.raises(review_sheet.ReviewSheetError) as error:
        review_sheet.read_filled_sheet(path, rows)
    message = str(error.value)
    assert "dòng 2 (" in message and "chưa điền" in message
    assert "dòng 3 (" in message and "đang là: ok" in message
    assert "dòng 4 (" in message and "human_label phải là một trong" in message
    assert "dòng 5 (" in message and "để trống" in message
    assert "dòng 6 (" in message and "để trống human_label" in message
    assert "dòng 7 (" in message and "đừng sửa cột này" in message
    assert "dòng 8 (" in message and "không có trong bảng đã xuất" in message
    assert "thiếu 2 dòng" in message and "id lặp" in message
    assert "dòng 9 " not in message and "dòng 10 " not in message  # untouched rows stay quiet


def test_filled_sheet_missing_columns_or_all_rows_wrong(sheet, tmp_path) -> None:
    path = tmp_path / "no_header.csv"
    path.write_text("id,human_verdict\nx,dung\n", encoding="utf-8")
    with pytest.raises(review_sheet.ReviewSheetError, match="thiếu cột"):
        review_sheet.read_filled_sheet(path, sheet["rows"])
    empty = write_filled(tmp_path, sheet["rows"], lambda rows: rows.clear(), name="empty.csv")
    with pytest.raises(review_sheet.ReviewSheetError, match="thiếu 30 dòng"):
        review_sheet.read_filled_sheet(empty, sheet["rows"])


# ------------------------------------------------------------------ gate 2 and decisions


def sheet_rows(rows, **by_group):
    """Validated-style rows: ``dung_changed`` correct rows in de_xuat_doi, the rest wrong."""
    changed = [r for r in rows if r["group"] == "de_xuat_doi"]
    kept = [r for r in rows if r["group"] == "giu_news"]
    out = []
    for number, row in enumerate(changed):
        right = number < by_group["dung_changed"]
        out.append({"id": row["id"], "group": row["group"], "row": number + 2,
                    "verdict": "dung" if right else "sai",
                    "human_label": "" if right else by_group.get("wrong_label", "News"),
                    "note": "" if right else "ghi chú"})
    for number, row in enumerate(kept):
        wrong = number < by_group.get("kept_wrong", 0)
        out.append({"id": row["id"], "group": row["group"], "row": 100 + number,
                    "verdict": "sai" if wrong else "dung",
                    "human_label": by_group.get("missed_label", LAW) if wrong else "", "note": ""})
    return out


def test_gate_two_17_of_20_passes_and_16_fails(sheet, world) -> None:
    cfg = world["cfg"]
    ok = decide.evaluate_review(sheet_rows(sheet["rows"], dung_changed=17), cfg)
    assert ok["passed"] and ok["changed_correct"] == 17 and ok["required_correct"] == 17
    assert not ok["scaled"]
    bad = decide.evaluate_review(sheet_rows(sheet["rows"], dung_changed=16), cfg)
    assert not bad["passed"] and bad["changed_wrong"] == 4
    top = decide.evaluate_review(sheet_rows(sheet["rows"], dung_changed=20), cfg)
    assert top["passed"]


def test_gate_two_scales_when_fewer_rows_were_exported() -> None:
    cfg = make_cfg()
    assert decide.required_correct(cfg, 20) == 17
    assert decide.required_correct(cfg, 10) == 9      # ceil(17 * 10 / 20)
    assert decide.required_correct(cfg, 5) == 5       # ceil(4.25)
    assert decide.required_correct(cfg, 1) == 1
    assert decide.required_correct(cfg, 0) is None
    rows = [{"id": str(i), "group": "de_xuat_doi", "verdict": "dung" if i < 9 else "sai",
             "human_label": "", "note": ""} for i in range(10)]
    result = decide.evaluate_review(rows, cfg)
    assert result["scaled"] and result["required_correct"] == 9 and result["passed"]
    none = decide.evaluate_review([], cfg)
    assert none["passed"] is False  # nothing to review: the gate cannot pass


def test_missed_kept_articles_are_only_reported(sheet, world) -> None:
    rows = sheet_rows(sheet["rows"], dung_changed=17, kept_wrong=4, missed_label=LAW)
    gate = decide.evaluate_review(rows, world["cfg"])
    assert gate["passed"] and gate["kept_missed"] == 4
    assert gate["kept_missed_by_human_label"] == {LAW: 4}


def decide_with(world, sheet, *, reviewer="Người Duyệt", gate1=True, **rows_kw):
    cfg = replace(world["cfg"], reviewer_name=reviewer)
    results = target_world(world)
    if not gate1:
        for article in world["selection"].by_set(selection.CONTROL_LAW)[:10]:
            results[article.id].update(label="Khac")
    gate_control = evaluate.evaluate_controls(world["selection"].items, results, cfg)
    rows = sheet_rows(sheet["rows"], **rows_kw)
    gate_review = decide.evaluate_review(rows, cfg)
    targets = evaluate.classify_targets(world["selection"].items, results, cfg)
    return decide.decide(cfg, gate_control=gate_control, gate_review=gate_review,
                         targets=targets, sheet_rows=rows, review_run_id="run-1"), targets, rows


def test_decisions_are_written_only_when_both_gates_and_reviewer_are_present(world, sheet) -> None:
    ok, targets, _ = decide_with(world, sheet, dung_changed=18)
    assert ok.status == decide.READY and ok.decisions
    failed_2, _, _ = decide_with(world, sheet, dung_changed=16)
    assert failed_2.status == decide.GATE_FAILED and not failed_2.decisions
    assert failed_2.failed == ["cổng 2 (kiểm tra tay)"]
    failed_1, _, _ = decide_with(world, sheet, dung_changed=20, gate1=False)
    assert failed_1.status == decide.GATE_FAILED and "cổng 1 (bộ đối chứng)" in failed_1.failed
    no_name, _, _ = decide_with(world, sheet, dung_changed=20, reviewer="   ")
    assert no_name.status == decide.REVIEWER_MISSING and not no_name.decisions


def test_decision_rows_follow_the_silver_v3_contract(world, sheet, tmp_path) -> None:
    result, targets, rows = decide_with(world, sheet, dung_changed=18, wrong_label=SENSITIVE)
    changed = {t["id"] for t in targets if t["suggested_change"]}
    by_id = {d["id"]: d for d in result.decisions}
    sheet_by_id = {r["id"]: r for r in rows}
    wrong_ids = {i for i, r in sheet_by_id.items() if r["verdict"] == "sai"
                 and r["group"] == "de_xuat_doi"}
    assert len(wrong_ids) == 2
    # unsampled suggested rows follow the LLM; sampled "sai" rows follow the human
    for record_id in changed - set(sheet_by_id):
        assert by_id[record_id]["decided_by"] == "llm_batch"
    for record_id in wrong_ids:
        assert by_id[record_id]["label"] == SENSITIVE
        assert by_id[record_id]["decided_by"] == "human"
    for decision in result.decisions:
        assert decision["label"] in (LAW, SENSITIVE)
        assert decision["approved"] is True and decision["needs_review"] is False
        assert decision["reviewer"] == "Người Duyệt" and len(decision["reason"]) <= 500
        assert decision["source_domain"] == "News" and decision["review_run_id"] == "run-1"
        assert set(decision) == set(decide.DECISION_FIELDS)
    llm_rows = [d for d in result.decisions if d["decided_by"] == "llm_batch"]
    assert llm_rows and all("duyệt theo lô, cổng 1 và cổng 2 đạt" in d["reason"] for d in llm_rows)
    # every kept article has a reason and decisions + kept == all targets
    assert len(result.decisions) + len(result.kept) == nf.TARGET_SIZE
    assert {k["reason_code"] for k in result.kept} <= {
        "llm_de_xuat_news", "llm_khong_chac", "do_tin_cay_thap", "llm_de_xuat_khac", "loi_parse",
        "nguoi_duyet_giu_news", "nguoi_duyet_khac"}

    # the real Silver V3 loader accepts every line (same checks, run on the actual code)
    from vietnamese_topic_classification.config import get_v3_domain_labels
    from vietnamese_topic_classification.data.silver.v3.pipeline import SilverV3Pipeline

    path = artifacts.atomic_write_jsonl(tmp_path / artifacts.DECISIONS, result.decisions)
    pipeline = object.__new__(SilverV3Pipeline)
    pipeline.decisions_file = path
    loaded, _ = pipeline._load_decisions()
    assert set(loaded) == {d["id"] for d in result.decisions}
    assert all(v["label"] in (LAW, SENSITIVE) and v["reviewer"] == "Người Duyệt"
               for v in loaded.values())
    decide.validate_decision_rows(result.decisions, get_v3_domain_labels())


def test_human_label_wins_and_news_or_khac_are_not_exported(world, sheet) -> None:
    result, targets, rows = decide_with(world, sheet, dung_changed=18, wrong_label="News")
    wrong = [r["id"] for r in rows if r["verdict"] == "sai"]
    assert wrong and not {d["id"] for d in result.decisions} & set(wrong)
    kept = {k["id"]: k for k in result.kept}
    assert all(kept[i]["reason_code"] == "nguoi_duyet_giu_news" for i in wrong)
    khac, _, _ = decide_with(world, sheet, dung_changed=18, wrong_label="Khac")
    assert {k["reason_code"] for k in khac.kept if k["id"] in wrong} == {"nguoi_duyet_khac"}
    flipped, targets, rows = decide_with(world, sheet, dung_changed=18, wrong_label=SENSITIVE)
    by_id = {d["id"]: d for d in flipped.decisions}
    llm_label = {t["id"]: t["llm_label"] for t in targets}
    for record_id in (r["id"] for r in rows if r["verdict"] == "sai"
                      and r["group"] == "de_xuat_doi"):
        assert by_id[record_id]["label"] == SENSITIVE
        assert by_id[record_id]["llm_label"] == llm_label[record_id]  # kept for the audit trail
        assert "ghi chú" in by_id[record_id]["reason"]


def test_missed_article_relabelled_by_a_human_is_added_to_the_decisions(world, sheet) -> None:
    result, targets, rows = decide_with(world, sheet, dung_changed=19, kept_wrong=3,
                                        missed_label=LAW)
    missed = [r["id"] for r in rows if r["group"] == "giu_news" and r["verdict"] == "sai"]
    by_id = {d["id"]: d for d in result.decisions}
    assert len(missed) == 3 and all(by_id[i]["decided_by"] == "human" for i in missed)
    assert all(by_id[i]["label"] == LAW for i in missed)
    assert result.counts["human_added_from_kept_group"] == 3


def test_decision_validation_rejects_what_silver_v3_rejects() -> None:
    from vietnamese_topic_classification.config import get_v3_domain_labels

    good = {"id": "a", "label": LAW, "approved": True, "needs_review": False,
            "reviewer": "An", "reason": "r"}
    decide.validate_decision_rows([good], get_v3_domain_labels())
    for change in ({"label": "News"}, {"label": "Khac"}, {"approved": False},
                   {"needs_review": True}, {"reviewer": " "}, {"reason": ""}, {"id": ""}):
        with pytest.raises(ValueError):
            decide.validate_decision_rows([{**good, **change}], get_v3_domain_labels())
    with pytest.raises(ValueError, match="Duplicate"):
        decide.validate_decision_rows([good, good], get_v3_domain_labels())


def test_junk_rows_carry_ids_and_labels_only(world) -> None:
    targets = make_targets(world)
    junk = decide.junk_rows(targets)
    assert junk and set(junk[0]) == {"id", "llm_label"}
    assert len(junk) == sum(t["is_junk"] for t in targets)


# ------------------------------------------------------------------ artifacts and Part B helpers


def test_atomic_writers_leave_no_temp_files(tmp_path) -> None:
    artifacts.atomic_write_json(tmp_path / "a.json", {"k": "v"})
    artifacts.atomic_write_csv(tmp_path / "b.csv", ("x",), [{"x": 1}])
    artifacts.atomic_write_jsonl(tmp_path / "c.jsonl", [{"a": 1}])
    assert not list(tmp_path.glob("*.tmp"))
    assert artifacts.read_jsonl(tmp_path / "c.jsonl") == [{"a": 1}]
    (tmp_path / "bad.jsonl").write_text("{}\nnot json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dòng 2"):
        artifacts.read_jsonl(tmp_path / "bad.jsonl")


def test_internal_file_names_are_marked() -> None:
    for name in (artifacts.LLM_RESULTS, artifacts.REVIEW_SHEET, artifacts.DECISIONS,
                 artifacts.KEPT_NEWS, artifacts.SELECTION):
        assert "_INTERNAL" in name
    for name in (artifacts.SUMMARY_A, artifacts.REPORT_A, artifacts.SUMMARY_B,
                 artifacts.REPORT_B, artifacts.JUNK):
        assert "_INTERNAL" not in name


def test_find_run_dir(tmp_path) -> None:
    base = tmp_path / artifacts.OUTPUT_SUBDIR
    with pytest.raises(part_b.RunNotFound, match="Không thấy run nào"):
        part_b.find_run_dir(tmp_path)
    first = base / "run_one"
    first.mkdir(parents=True)
    artifacts.mark_complete(first, artifacts.PART_A_MARKER, "run_one")
    assert part_b.find_run_dir(tmp_path) == first
    second = base / "run_two"
    second.mkdir()
    artifacts.mark_complete(second, artifacts.PART_A_MARKER, "run_two")
    with pytest.raises(part_b.RunNotFound, match="RUN_ID"):
        part_b.find_run_dir(tmp_path)
    assert part_b.find_run_dir(tmp_path, "run_two") == second
    artifacts.mark_complete(first, artifacts.COMPLETE_MARKER, "run_one")
    assert part_b.find_run_dir(tmp_path) == second  # finished runs are not offered again
    with pytest.raises(part_b.RunNotFound):
        part_b.find_run_dir(tmp_path, "nope")
    artifacts.mark_complete(second, artifacts.COMPLETE_MARKER, "run_two")
    with pytest.raises(part_b.RunNotFound, match="đặt RUN_ID"):
        part_b.find_run_dir(tmp_path)  # two finished runs and nothing open: ask for RUN_ID
    only = tmp_path / "solo"
    (only / artifacts.OUTPUT_SUBDIR / "run_x").mkdir(parents=True)
    artifacts.mark_complete(only / artifacts.OUTPUT_SUBDIR / "run_x", artifacts.PART_A_MARKER, "x")
    artifacts.mark_complete(only / artifacts.OUTPUT_SUBDIR / "run_x", artifacts.COMPLETE_MARKER, "x")
    assert part_b.find_run_dir(only).name == "run_x"  # lets a re-run say "already complete"


# ------------------------------------------------------------------ reports, TextGuard and Part B


def make_part_a(world, tmp_path, *, llm=None, results=None):
    """Write a finished Part A folder the way the notebook does; return (dir, run_id, state)."""
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from vietnamese_topic_classification.analysis.news_law_review import report

    cfg, sel, guide = world["cfg"], world["selection"], world["guide"]
    run_id = cfg.run_id(world["pool"].sha256, guide.sha256)
    directory = artifacts.run_dir(tmp_path / "out", run_id)
    directory.mkdir(parents=True)
    selection.write_selection(directory / artifacts.SELECTION, sel)
    path = directory / artifacts.LLM_RESULTS
    if results is None:
        results, stats = runner.run_llm(sel, runner.FakeBackend(llm or nf.FakeLLM()), cfg, guide,
                                        path, log=lambda _: None)
    else:
        fingerprint = runner.run_fingerprint(cfg, guide, sel)
        for row in results.values():
            row.update(fingerprint=fingerprint, model_name="fake", model_revision="fake-rev")
        artifacts.atomic_write_jsonl(path, [results[a.id] for a in sel.items])
        stats = {"fingerprint": fingerprint, "seconds": 1.0, "seconds_per_article": 0.01,
                 "batch_size": cfg.batch_size}
    gate = evaluate.evaluate_controls(sel.items, results, cfg)
    targets = evaluate.classify_targets(sel.items, results, cfg)
    summary_t = evaluate.summarize_targets(targets, cfg)
    rows = review_sheet.select_review_rows(targets, sel.items, cfg)
    summary = report.build_summary_a(
        run_id=run_id, cfg=cfg, inputs=inputs.public_inputs_summary(world["pool"], world["eda"]),
        guide=guide, model={"model_name": "fake", "model_revision": "fake-rev"},
        selection_info=sel.info, run_stats=stats, gate_control=gate, targets_summary=summary_t,
        review_counts={"changed_exported": sum(r["group"] == "de_xuat_doi" for r in rows),
                       "kept_exported": sum(r["group"] == "giu_news" for r in rows)})
    report_md = report.render_report_a(summary)
    report.write_part_a(directory, run_id, summary=summary, report_md=report_md,
                        review_rows=rows, figure=report.plot_label_by_core_edge(summary_t),
                        guard=report.make_guard(sel.items))
    return directory, run_id, {"rows": rows, "summary": summary, "report": report_md,
                               "gate": gate}


def test_part_a_files_are_guarded_and_never_overwritten(world, tmp_path) -> None:
    directory, run_id, made = make_part_a(world, tmp_path)
    from vietnamese_topic_classification.analysis.news_law_review import report

    for name in (artifacts.SUMMARY_A, artifacts.REPORT_A, artifacts.REVIEW_SHEET,
                 artifacts.PART_A_MARKER, artifacts.SELECTION, artifacts.LLM_RESULTS,
                 "figures/proposed_label_core_edge.png"):
        assert (directory / name).is_file(), name
    assert not artifacts.is_complete(directory)
    assert not list(directory.rglob("*.tmp"))
    probes = [a.input_text[:40] for a in world["selection"].items]
    for name in (artifacts.SUMMARY_A, artifacts.REPORT_A):
        content = (directory / name).read_text(encoding="utf-8")
        assert not any(p in content for p in probes), name
    assert json.loads((directory / artifacts.SUMMARY_A).read_text(encoding="utf-8"))["part"] == "A"
    assert "Cổng 1 ĐẠT" in made["report"] and "reviewer_name" not in made["summary"]["config"]
    with pytest.raises(FileExistsError):
        report.write_part_a(directory, run_id, summary=made["summary"], report_md=made["report"],
                            review_rows=made["rows"],
                            figure=report.plot_label_by_core_edge(made["summary"]["targets"]),
                            guard=report.make_guard(world["selection"].items))


def test_text_guard_blocks_article_text_in_summaries_and_reports(world, tmp_path) -> None:
    pytest.importorskip("pandas")
    from vietnamese_topic_classification.analysis.news_law_review import report

    guard = report.make_guard(world["selection"].items)
    leaked = world["selection"].items[0].input_text[:80]
    with pytest.raises(ValueError, match="văn bản bài"):
        guard.check({"note": leaked}, "summary")
    with pytest.raises(ValueError):
        guard.check([f"- {leaked}"[2:]], "report")
    directory, _, made = make_part_a(world, tmp_path)
    summary = dict(made["summary"], note=leaked)
    with pytest.raises(ValueError, match="văn bản bài"):
        report.write_part_a(directory.parent / "other", "x", summary=summary,
                            report_md="ok", review_rows=made["rows"],
                            figure=report.plot_label_by_core_edge(made["summary"]["targets"]),
                            guard=guard)


def fill_sheet(directory, *, wrong=0, kept_wrong=0, wrong_label="News", mutate=None):
    """Fill the exported sheet the way a reviewer would; returns the path."""
    rows = review_sheet.read_exported_sheet(directory / artifacts.REVIEW_SHEET)
    changed_seen = kept_seen = 0
    for row in rows:
        row["human_verdict"] = "dung"
        if row["group"] == "de_xuat_doi":
            if changed_seen < wrong:
                row.update(human_verdict="sai", human_label=wrong_label, note="đã đọc")
            changed_seen += 1
        else:
            if kept_seen < kept_wrong:
                row.update(human_verdict="sai", human_label="Law_and_Government")
            kept_seen += 1
    if mutate:
        mutate(rows)
    path = directory / artifacts.REVIEW_SHEET_FILLED
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_sheet.COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def b_cfg(world, **overrides):
    return replace(world["cfg"], reviewer_name="Người Duyệt", **overrides)


def test_part_b_waits_softly_when_the_sheet_is_missing(world, tmp_path) -> None:
    directory, *_ = make_part_a(world, tmp_path)
    lines: list[str] = []
    outcome = part_b.run_part_b(b_cfg(world), directory, log=lines.append)
    assert outcome["status"] == part_b.WAITING
    assert any("review_sheet_filled.csv" in line and "Google Sheets" in line for line in lines)
    assert not artifacts.is_complete(directory)
    assert not (directory / artifacts.SUMMARY_B).exists()


def test_part_b_writes_decisions_when_everything_passes(world, tmp_path) -> None:
    directory, run_id, made = make_part_a(world, tmp_path)
    fill_sheet(directory, wrong=2, kept_wrong=1)
    lines: list[str] = []
    outcome = part_b.run_part_b(b_cfg(world), directory, log=lines.append)
    assert outcome["status"] == decide.READY
    for name in (artifacts.DECISIONS, artifacts.KEPT_NEWS, artifacts.JUNK, artifacts.SUMMARY_B,
                 artifacts.REPORT_B, artifacts.COMPLETE_MARKER):
        assert (directory / name).is_file(), name
    decisions = artifacts.read_jsonl(directory / artifacts.DECISIONS)
    assert decisions and {d["review_run_id"] for d in decisions} == {run_id}
    assert {d["reviewer"] for d in decisions} == {"Người Duyệt"}
    summary = json.loads((directory / artifacts.SUMMARY_B).read_text(encoding="utf-8"))
    assert summary["status"] == "ready" and summary["gates"]["review"]["kept_missed"] == 1
    assert summary["decisions"]["decisions"] == len(decisions)
    report_text = (directory / artifacts.REPORT_B).read_text(encoding="utf-8")
    assert "Cả hai cổng ĐẠT" in report_text and "giữ nhãn News" in report_text
    junk = (directory / artifacts.JUNK).read_text(encoding="utf-8").splitlines()
    assert junk[0] == "id,llm_label" and len(junk) > 1
    probes = [a.input_text[:40] for a in world["selection"].items]
    for name in (artifacts.SUMMARY_B, artifacts.REPORT_B, artifacts.JUNK):
        content = (directory / name).read_text(encoding="utf-8")
        assert not any(p in content for p in probes), name
    # a finished run is never overwritten
    before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    again = part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)
    assert again["status"] == part_b.ALREADY_COMPLETE
    assert {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()} == before


def test_part_b_gate_two_failure_writes_only_the_report(world, tmp_path) -> None:
    directory, *_ = make_part_a(world, tmp_path)
    fill_sheet(directory, wrong=4)  # 16/20 correct
    outcome = part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)
    assert outcome["status"] == decide.GATE_FAILED
    assert not (directory / artifacts.DECISIONS).exists()
    assert not (directory / artifacts.KEPT_NEWS).exists()
    assert (directory / artifacts.SUMMARY_B).is_file() and artifacts.is_complete(directory)
    text = (directory / artifacts.REPORT_B).read_text(encoding="utf-8")
    assert "KHÔNG xuất file quyết định" in text and "cổng 2" in text
    complete = json.loads((directory / artifacts.COMPLETE_MARKER).read_text(encoding="utf-8"))
    assert complete["outcome"] == "gate_failed"


def test_part_b_reviewer_name_missing_writes_nothing(world, tmp_path) -> None:
    directory, *_ = make_part_a(world, tmp_path)
    fill_sheet(directory)
    lines: list[str] = []
    outcome = part_b.run_part_b(replace(world["cfg"], reviewer_name=""), directory,
                                log=lines.append)
    assert outcome["status"] == decide.REVIEWER_MISSING
    assert any("REVIEWER_NAME" in line for line in lines)
    assert not (directory / artifacts.DECISIONS).exists()
    assert not (directory / artifacts.SUMMARY_B).exists() and not artifacts.is_complete(directory)
    # fix the name and run again: now it goes through
    assert part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)["status"] == "ready"


def test_part_b_gate_one_failure_needs_no_sheet(world, tmp_path) -> None:
    results = fake_results(world["selection"].items, {})
    for article in world["selection"].by_set(selection.CONTROL_LAW)[:10]:
        results[article.id]["label"] = "Khac"
    for article in world["selection"].by_set(selection.TARGET):
        results[article.id]["label"] = LAW
    directory, *_ = make_part_a(world, tmp_path, results=results)
    outcome = part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)
    assert outcome["status"] == decide.GATE_FAILED
    assert not (directory / artifacts.DECISIONS).exists()
    assert "cổng 1" in (directory / artifacts.REPORT_B).read_text(encoding="utf-8")


def test_part_b_reports_a_bad_sheet_and_stays_open(world, tmp_path) -> None:
    directory, *_ = make_part_a(world, tmp_path)

    def mutate(rows):
        rows[2]["human_verdict"] = "có"

    fill_sheet(directory, mutate=mutate)
    with pytest.raises(review_sheet.ReviewSheetError, match="dòng 4"):
        part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)
    assert not artifacts.is_complete(directory)
    fill_sheet(directory)  # corrected
    assert part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)["status"] == "ready"


def test_part_b_uses_part_a_settings_and_its_own_gates(world, tmp_path) -> None:
    directory, *_ = make_part_a(world, tmp_path)
    fill_sheet(directory, wrong=3)  # 17/20
    strict = b_cfg(world, gate_review_min_correct=18)
    outcome = part_b.run_part_b(strict, directory, log=lambda _: None)
    assert outcome["status"] == decide.GATE_FAILED
    assert outcome["summary"]["gates"]["review"]["required_correct"] == 18


def test_part_b_refuses_results_that_do_not_match_the_summary(world, tmp_path) -> None:
    directory, *_ = make_part_a(world, tmp_path)
    fill_sheet(directory)
    path = directory / artifacts.LLM_RESULTS
    rows = artifacts.read_jsonl(path)
    rows[0]["fingerprint"] = "0" * 16
    artifacts.atomic_write_jsonl(path, rows)
    with pytest.raises(ValueError, match="không khớp"):
        part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)
    rows[0]["fingerprint"] = json.loads(
        (directory / artifacts.SUMMARY_A).read_text(encoding="utf-8"))["llm_run"]["fingerprint"]
    artifacts.atomic_write_jsonl(path, rows[1:])
    with pytest.raises(ValueError, match="chưa chạy xong"):
        part_b.run_part_b(b_cfg(world), directory, log=lambda _: None)
