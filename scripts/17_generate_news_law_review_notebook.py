"""Generate the Colab notebook for the LLM News/Law review (stdlib only).

Edit the cells here, then run ``python scripts/17_generate_news_law_review_notebook.py``.
``--check`` fails when ``notebooks/v3/eda/02_news_law_review_colab.ipynb`` is out of date.
Cells tagged ``colab-only`` need Colab (git clone, pip, Drive mount); the offline test runs every
other cell against a fake Data Lake, a fake EDA run and a fake LLM backend.

Part A cells are wrapped in ``if RUN_PART_A:`` and Part B cells in ``if RUN_PART_B:`` so that Part B
can run alone (``RUN_PART_A = False``) in a CPU session that only reads the files saved on Drive.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "notebooks/v3/eda/02_news_law_review_colab.ipynb"
)

INTRO = """# LLM đọc và đề xuất nhãn cho nhóm `News` gần `Law_and_Government` (V3)

Notebook này xử lý **một nhóm** bài `News` của Bronze: cụm KMeans số 6 trong run EDA (UBND, công an, xử lý vi phạm...). Với từng bài, một LLM chạy cục bộ trên Colab **đọc và đề xuất** nên giữ `News`, hay đổi sang `Law_and_Government` hoặc `Sensitive_Subjects`.

**LLM chỉ đề xuất. Bài chỉ được đổi nhãn khi cả hai cổng đạt và có người duyệt.**

## Hai phần
| Phần | Chạy ở đâu | Làm gì |
|---|---|---|
| **A** | Colab **GPU T4** | Lấy bài, chạy LLM, chấm bộ đối chứng (cổng 1), xuất bảng để người kiểm tra |
| *Việc của người* | Google Sheets | Mở `review_sheet_INTERNAL.csv`, điền `human_verdict`, tải về `review_sheet_filled.csv` |
| **B** | Colab **CPU** (phiên khác cũng được) | Đọc bảng đã điền, cổng 2, xuất file quyết định |

Colab miễn phí hay bị ngắt, nên phần B chỉ đọc file đã lưu trên Drive. Chạy phần B ở phiên khác: đặt `RUN_PART_A = False` ở cell cấu hình.

## An toàn
- Data Lake **chỉ được đọc**. Kết quả ghi vào **My Drive của bạn**, thư mục `vmm_outputs/news_law_review/<run_id>/` (hoặc `/content` nếu không có Drive).
- Thư mục đã hoàn tất (`_COMPLETE.json`) **không bao giờ bị ghi đè**.
- Chỉ các file có hậu tố `_INTERNAL` (và `review_sheet_filled.csv`) chứa văn bản bài báo. **Chỉ dùng nội bộ, không đưa lên Git** (license dataset chưa xác minh). File zip cũng chứa chúng.
- `summary_*.json`, `report_*.md`, `junk_candidates.csv` chỉ có số liệu và id, và đã qua `TextGuard`.
- Notebook **không sửa** nhãn trong Bronze/Silver. Việc nhập file quyết định vào Silver V3 là task riêng."""

CONFIG = '''# ===== Tất cả tham số và ngưỡng nằm ở đây. Mặc định chạy được ngay (Runtime -> Run all). =====
GIT_REF = "feat/bronze-news-eda-v3"   # nhánh code để clone
SEED = 42                             # seed cho mọi bước ngẫu nhiên

RUN_PART_A = True    # True: phần A (cần GPU T4). Đặt False để chỉ chạy phần B trong phiên CPU khác
RUN_PART_B = True    # phần B tự dừng nhẹ nếu chưa có review_sheet_filled.csv

USE_DRIVE = True                  # False: không mount Drive, phải đặt DATA_LAKE_ROOT_OVERRIDE
DATA_LAKE_ROOT_OVERRIDE = None    # None: tự tìm "My Drive/vietnamese-multilabel-topic-classification"
BRONZE_MANIFEST_NAME = None       # None: tự tìm manifest Bronze 50k seed 42 và in ra bản đã chọn
OUTPUT_ROOT_OVERRIDE = None       # None: My Drive/vmm_outputs (rồi /content); không được nằm trong Data Lake
MOUNT = "/content/vtsnlp_drive"

# --- Bài cần xem: run EDA đã có (chỉ đọc)
EDA_RUN_DIR = f"{MOUNT}/MyDrive/vmm_outputs/bronze_news_eda/bronze_news_b1def804_seed42_7ffa6ac2"
CLUSTER_COLUMN = "cluster_kmeans"          # tên cột = "cluster_" + thuật toán (theo notebook EDA)
SPECTRAL_COLUMN = "cluster_spectral"       # dùng để xác định bài lõi/rìa
DISTANCE_COLUMN = "distance_to_centroid"   # cosine tới tâm cụm của cấu hình phân tích sâu (KMeans)
TARGET_CLUSTER = 6                         # nhóm UBND/công an/xử lý vi phạm
EXPECTED_TARGET_SIZE = 344                 # chỉ để kiểm tra; None = không kiểm tra
CONTROL_NEWS_CLUSTERS = (3, 9)             # nhóm News rõ ràng (bầu cử, ngoại giao) làm đối chứng
CONTROL_PER_LABEL = 30                     # số bài đối chứng cho mỗi nhãn (Law, News)

# --- Model
LLM_BACKEND = "transformers"               # "fake" chỉ dùng cho test
MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"   # lần chạy đầu dùng 7B: cổng 1 trượt sát nút (77%)
MODEL_REVISION = "main"                    # revision thật được ghi lại trong kết quả
MAX_INPUT_CHARS = 1500                     # cắt bài, giữ ký tự đầu
MAX_NEW_TOKENS = 160
BATCH_SIZE = 2                             # model 14B 4-bit chiếm ~9 GB: lô nhỏ cho T4 16 GB (chưa đo với 14B)
CHECKPOINT_EVERY = 5                       # lưu kết quả sau mỗi bấy nhiêu lô

# --- Bảng kiểm tra và hai cổng
REVIEW_CHANGED_N = 20                      # số bài "đề xuất đổi" đem kiểm tra
REVIEW_KEPT_N = 10                         # số bài "giữ News" đem kiểm tra
EXCERPT_CHARS = 800                        # độ dài đoạn trích trong bảng
MIN_CONFIDENCE_TO_CHANGE = "trung_binh"    # thap < trung_binh < cao
GATE_CONTROL_MIN = 0.80                    # cổng 1: tỉ lệ đúng tối thiểu của mỗi bộ đối chứng
GATE_REVIEW_MIN_CORRECT = 17               # cổng 2: số bài đúng tối thiểu trong REVIEW_CHANGED_N
REVIEWER_NAME = ""                         # BẮT BUỘC điền (phần B) mới được xuất file quyết định
REVIEW_SHEET_FILLED_PATH = None            # None: <thư mục run>/review_sheet_filled.csv
RUN_ID = None                              # phần B ở phiên khác: None = tự tìm run đã xong phần A

AUTO_DOWNLOAD_ZIP = True                   # tự tải zip khi xong phần B

print("Cấu hình đã nạp. Nhánh code:", GIT_REF, "| seed:", SEED,
      "| phần A:", RUN_PART_A, "| phần B:", RUN_PART_B)'''

GPU = '''import shutil
import subprocess

if RUN_PART_A and LLM_BACKEND == "transformers":
    smi = shutil.which("nvidia-smi")
    has_gpu = bool(smi) and subprocess.run([smi, "-L"], capture_output=True, text=True).returncode == 0
    if not has_gpu:
        raise RuntimeError(
            "Chưa bật GPU. Vào menu Runtime → Change runtime type → chọn T4 GPU → Save, "
            "rồi chạy lại từ đầu (Runtime → Run all). Nếu chỉ muốn chạy phần B (CPU), "
            "đặt RUN_PART_A = False ở cell cấu hình."
        )
    gpu_name = subprocess.run(
        [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu_name)
else:
    print("Lần chạy này không cần GPU (chỉ phần B, hoặc backend giả).")'''

CLONE = '''from pathlib import Path
import subprocess

REPO_URL = "https://github.com/Ko4rut/vietnamese-multimodal-moderation.git"
PROJECT_DIR = Path("/content/vmm_news_law_review_project")

if (PROJECT_DIR / ".git").is_dir():
    dirty = subprocess.run(
        ["git", "-C", str(PROJECT_DIR), "status", "--porcelain"],
        capture_output=True, text=True, check=True,
    )
    if dirty.stdout.strip():
        raise RuntimeError("Repository trên Colab có thay đổi chưa commit; hãy dùng Runtime → Disconnect and delete runtime rồi chạy lại.")
    subprocess.run(["git", "-C", str(PROJECT_DIR), "fetch", "origin", GIT_REF], check=True)
    subprocess.run(["git", "-C", str(PROJECT_DIR), "checkout", "-B", GIT_REF, "FETCH_HEAD"], check=True)
else:
    if PROJECT_DIR.exists() and any(PROJECT_DIR.iterdir()):
        raise RuntimeError(f"{PROJECT_DIR} đã tồn tại nhưng không phải Git repository.")
    result = subprocess.run(
        ["git", "clone", "--single-branch", "--branch", GIT_REF, REPO_URL, str(PROJECT_DIR)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Không clone được nhánh '{GIT_REF}'. Nếu nhánh đã được merge và xóa, đổi GIT_REF thành "
            f"\\"main\\" hoặc \\"v3_test\\" ở cell cấu hình. Chi tiết: {result.stderr.strip()}"
        )

revision = subprocess.check_output(
    ["git", "-C", str(PROJECT_DIR), "rev-parse", "--short", "HEAD"], text=True
).strip()
print(f"Repository: {GIT_REF} @ {revision}")'''

INSTALL = '''import importlib
import subprocess
import sys

# Phần A cần torch/transformers/bitsandbytes (extra local-llm); phần B chỉ cần thư viện nhẹ.
extras = "survey,local-llm" if (RUN_PART_A and LLM_BACKEND == "transformers") else "survey"
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", f".[{extras}]"],
    cwd=str(PROJECT_DIR), check=True,
)

SRC_DIR = (PROJECT_DIR / "src").resolve()
if not (SRC_DIR / "vietnamese_topic_classification" / "__init__.py").is_file():
    raise FileNotFoundError(f"Không tìm thấy Python package: {SRC_DIR}")
sys.path[:] = [p for p in sys.path if p != str(SRC_DIR)]
sys.path.insert(0, str(SRC_DIR))

# Colab giữ module cũ giữa các lần checkout: xóa cả cây package để import lại bản mới.
PACKAGE = "vietnamese_topic_classification"
for name in sorted(
    [name for name in sys.modules if name == PACKAGE or name.startswith(PACKAGE + ".")],
    key=len, reverse=True,
):
    del sys.modules[name]
importlib.invalidate_caches()

from vietnamese_topic_classification.analysis.news_law_review.config import NewsLawReviewConfig
print("Python:", sys.version.split()[0], "| cài extra:", extras)'''

DRIVE = '''MOUNTED = False   # Drive đã mount được chưa
if USE_DRIVE:
    try:
        from google.colab import drive

        drive.mount(MOUNT)   # Colab sẽ hỏi quyền: chọn đúng tài khoản có Data Lake rồi bấm Allow
        MOUNTED = True
    except Exception as exc:
        print("⚠️ Không mount được Google Drive:", f"{type(exc).__name__}: {exc}")
else:
    print("USE_DRIVE=False: không mount Drive.")'''

LAKE = '''import json
import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from vietnamese_topic_classification.analysis.bronze_news import output
from vietnamese_topic_classification.analysis.news_law_review import (
    artifacts, decide, evaluate, inputs, part_b, prompt, report, review_sheet, runner, selection,
)
from vietnamese_topic_classification.analysis.news_law_review.config import NewsLawReviewConfig
from vietnamese_topic_classification.data.colab_lake import resolve_mounted_lake

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)

cfg = NewsLawReviewConfig.from_mapping(globals())   # kiểm tra tham số + tính hash cấu hình
guide = prompt.load_label_guide(cfg.label_guide_path)  # tiêu chí nằm trong label_guide.yaml
timings = {}

print("Tham số chính (mọi ngưỡng đặt ở cell cấu hình):")
for name in ("seed", "target_cluster", "control_news_clusters", "control_per_label", "model_name",
             "model_revision", "max_input_chars", "batch_size", "min_confidence_to_change",
             "gate_control_min", "gate_review_min_correct", "review_changed_n", "review_kept_n"):
    print(f"  {name} = {getattr(cfg, name)}")
print("  label_guide sha256:", guide.sha256[:12] + "…")

# Data Lake: CHỈ ĐỌC. Phần B không cần Data Lake nên không bắt buộc tìm thấy.
try:
    DATA_LAKE_ROOT = resolve_mounted_lake(MOUNT, override=DATA_LAKE_ROOT_OVERRIDE)
    print("Data Lake (chỉ đọc):", DATA_LAKE_ROOT)
except FileNotFoundError:
    if RUN_PART_A:
        raise
    DATA_LAKE_ROOT = None
    print("Phần B không cần Data Lake: bỏ qua.")

# Kết quả KHÔNG bao giờ ghi vào Data Lake: override, rồi My Drive của bạn, rồi mới tới /content.
OUTPUT_ROOT, OUTPUT_REASON = output.choose_output_root(
    DATA_LAKE_ROOT,
    Path(MOUNT) / "MyDrive" if MOUNTED else None,
    Path("/content/vmm_outputs"),
    override=OUTPUT_ROOT_OVERRIDE,
)
print("Thư mục kết quả:", OUTPUT_ROOT / artifacts.OUTPUT_SUBDIR)
print("  lý do chọn:", OUTPUT_REASON)
if str(OUTPUT_ROOT).startswith("/content"):
    print("⚠️ /content bị xóa khi Colab ngắt kết nối: hãy tải file zip về ngay khi xong.")'''

S1 = '''t0 = time.perf_counter()
pool = inputs.load_bronze_pool(DATA_LAKE_ROOT, cfg, BRONZE_MANIFEST_NAME)   # verify checksum, chỉ đọc
eda = inputs.load_eda_assignments(
    EDA_RUN_DIR, cfg, bronze_sha256=pool.sha256, bronze_news_ids=set(pool.news_texts))
timings["load_inputs"] = round(time.perf_counter() - t0, 1)

print(f"Bronze: {pool.total_records:,} bản ghi | sha256 {pool.sha256}")
print(f"Bài '{cfg.news_label}' dùng được: {len(pool.news_texts):,} | "
      f"bài '{cfg.law_label}' dùng được: {len(pool.law_texts):,}")
print(f"Run EDA: {eda.run_name} ({len(eda.rows):,} bài có cụm)")
for warning in eda.warnings:
    print("⚠️", warning)

sel = selection.build_selection(cfg, pool, eda)
info = sel.info
print(f"\\nNhóm {cfg.cluster_column} == {cfg.target_cluster}: {info['target_size']} bài "
      f"(kỳ vọng {cfg.expected_target_size}).")
print("Định nghĩa lõi/rìa:", info["core_definition"])
print(f"  trung vị {cfg.distance_column} của nhóm: {info['median_distance']:.4f} | "
      f"cụm Spectral đa số: {info['majority_spectral_cluster']} "
      f"(số bài mỗi cụm Spectral: {info['spectral_counts']})")
print(f"  => bài lõi: {info['target_core']} | bài rìa: {info['target_edge']}")

run_id = cfg.run_id(pool.sha256, guide.sha256)
RUN_DIR = artifacts.run_dir(OUTPUT_ROOT, run_id)
PART_A_DONE = artifacts.is_part_a_complete(RUN_DIR)
print("run_id:", run_id)
if PART_A_DONE:
    print("ℹ️ Phần A của run_id này đã xong: sẽ đọc lại file đã lưu, KHÔNG gọi model, KHÔNG ghi đè.")'''

S2 = '''rows = []
for name in selection.SETS:
    group = sel.by_set(name)
    rows.append({
        "tập": name, "số bài": len(group),
        "nhãn kỳ vọng": ", ".join(sorted({a.expected_label for a in group if a.expected_label})) or "(chưa biết)",
        "cụm": ", ".join(str(c) for c in sorted({a.cluster for a in group if a.cluster is not None})) or "(toàn bộ Law)",
        "bài lõi": sum(a.core_or_edge == selection.CORE for a in group),
        "bị cắt input": sum(a.input_truncated for a in group),
    })
display(pd.DataFrame(rows))
for cluster, detail in info["control_news_clusters"].items():
    print(f"Đối chứng News, cụm {cluster}: lấy {detail['quota']}/{detail['size']} bài "
          f"(bài lõi có sẵn {detail['core_available']}, lấy {detail['core_picked']} bài lõi, "
          f"trung vị khoảng cách {detail['median_distance']:.4f})")
assert len({a.id for a in sel.items}) == len(sel.items), "id bị trùng giữa các tập"
print(f"Tổng {len(sel.items)} bài, đã trộn thứ tự theo seed {cfg.seed}. "
      f"Năm bài đầu thuộc tập: {[a.set for a in sel.items[:5]]}")

if PART_A_DONE or artifacts.is_complete(RUN_DIR):
    print("Thư mục run đã hoàn tất phần A: không ghi lại bộ bài.")
else:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    selection_path = RUN_DIR / artifacts.SELECTION
    if selection_path.exists():
        saved = selection.Selection(selection.read_selection(selection_path), {}).digest()
        if saved != sel.digest():
            raise RuntimeError("Bộ bài đã lưu khác bộ bài hiện tại (Bronze hoặc EDA đổi?). Dùng run mới.")
    else:
        selection.write_selection(selection_path, sel)   # có văn bản bài: chỉ dùng nội bộ
    if not (RUN_DIR / artifacts.RUN_CONFIG).exists():
        artifacts.atomic_write_json(RUN_DIR / artifacts.RUN_CONFIG, {
            "run_id": run_id, "git_ref": GIT_REF, "config": cfg.public_dict(),
            "label_guide_sha256": guide.sha256, "selection_digest": sel.digest(),
            "eda_run": eda.run_name, "bronze_sha256": pool.sha256})
    print("Đã lưu bộ bài (selection_INTERNAL.csv) vào:", RUN_DIR)'''

S3 = '''SAMPLE_TEXT = "Đây là một đoạn văn bản mẫu tự viết, chỉ để xem prompt trông thế nào."
sample_prompt, _ = prompt.build_prompt(guide, SAMPLE_TEXT, cfg.max_input_chars)
print(sample_prompt)
print("-" * 80)
print(f"Prompt mẫu dài {len(sample_prompt):,} ký tự. Bài thật chỉ khác ở phần văn bản giữa hai dấu "
      f"{prompt.ARTICLE_START} và {prompt.ARTICLE_END} (đã chuẩn hóa NFC, gộp khoảng trắng, "
      f"cắt {cfg.max_input_chars} ký tự đầu).")
print("Prompt không nhắc tới cụm, không nói bài bị nghi thuộc nhãn nào, không đưa nhãn gốc của bài.")'''

S4 = '''ids = {a.id for a in sel.items}
results_path = RUN_DIR / artifacts.LLM_RESULTS
if PART_A_DONE:
    print("Đọc lại kết quả LLM đã lưu (không gọi model).")
    fingerprint = runner.run_fingerprint(cfg, guide, sel)
    results = runner.load_results(results_path, fingerprint, ids)
    saved_a = json.loads((RUN_DIR / artifacts.SUMMARY_A).read_text(encoding="utf-8"))
    llm_stats = saved_a["llm_run"]
else:
    # FAKE_LLM_FN chỉ có trong test offline; trên Colab luôn là model thật.
    backend = runner.make_backend(cfg, fake_fn=globals().get("FAKE_LLM_FN"))
    t0 = time.perf_counter()
    results, llm_stats = runner.run_llm(sel, backend, cfg, guide, results_path)
    timings["llm"] = round(time.perf_counter() - t0, 1)
    if llm_stats["asked_now"]:
        print(f"Đã hỏi {llm_stats['asked_now']} bài trong {llm_stats['seconds']} giây "
              f"(~{llm_stats['seconds_per_article']} giây/bài, lô {cfg.batch_size}).")
print("Model:", llm_stats.get("model"))
errors = sum(r["status"] == "parse_error" for r in results.values())
print(f"Kết quả: {len(results)}/{len(sel.items)} bài, trong đó {errors} bài lỗi parse "
      "(bài lỗi parse sẽ được hỏi lại khi chạy lại notebook).")'''

S5 = '''gate = evaluate.evaluate_controls(sel.items, results, cfg)
GATE_CONTROL_PASSED = gate["passed"]
display(pd.DataFrame(gate["confusion"]).T.rename_axis("bộ đối chứng"))
print(f"Ngưỡng cổng 1: {cfg.gate_control_min:.0%} mỗi bộ (parse_error tính là sai).")
print(evaluate.gate_control_message(gate))
if not GATE_CONTROL_PASSED:
    print("\\n⚠️ KHÔNG được dùng kết quả của run này để đổi nhãn. Các bước dưới vẫn chạy để xuất số liệu.")'''

S6 = '''targets = evaluate.classify_targets(sel.items, results, cfg)
summary_t = evaluate.summarize_targets(targets, cfg)

table = pd.DataFrame({
    side: pd.Series(summary_t["label_by_core_edge"][side])
    for side in (selection.CORE, selection.EDGE)
}).fillna(0).astype(int)
table["tổng"] = table.sum(axis=1)
display(table.rename(columns={"core": "bài lõi", "edge": "bài rìa"}))
print("Theo độ tin cậy:", summary_t["by_confidence"])
print(f"Bài is_junk: {summary_t['junk']} | lỗi parse: {summary_t['parse_errors']} | "
      f"input bị cắt: {summary_t['truncated_inputs']}")
print(f"suggested_change (nhãn Law/Sensitive và độ tin cậy ≥ '{cfg.min_confidence_to_change}'): "
      f"{summary_t['suggested_change']} bài {summary_t['suggested_change_by_label']}, "
      f"lõi/rìa {summary_t['suggested_change_by_core_edge']}")
print(f"Giữ News: {summary_t['keep_news']} bài. "
      f"Trong số đề xuất đổi có {summary_t['suggested_change_but_junk']} bài bị đánh dấu is_junk.")
figure = report.plot_label_by_core_edge(summary_t)
display(figure)'''

S7 = '''review_rows = review_sheet.select_review_rows(targets, sel.items, cfg)
n_changed = sum(r["group"] == review_sheet.GROUP_CHANGED for r in review_rows)
n_kept = sum(r["group"] == review_sheet.GROUP_KEPT for r in review_rows)
print(f"Bảng kiểm tra: {n_changed} bài đề xuất đổi (cần {cfg.review_changed_n}) + "
      f"{n_kept} bài giữ News (cần {cfg.review_kept_n}), đã trộn thứ tự theo seed.")
if n_changed < cfg.review_changed_n:
    print(f"ℹ️ Chỉ có {n_changed} bài đề xuất đổi: cổng 2 sẽ dùng tỉ lệ tương đương "
          f"{cfg.gate_review_min_correct}/{cfg.review_changed_n}.")
display(pd.DataFrame(review_rows)[["review_no", "id", "group", "core_or_edge", "llm_label",
                                   "llm_confidence"]].head(10))'''

S_A_END = '''summary_a = report.build_summary_a(
    run_id=run_id, cfg=cfg, inputs=inputs.public_inputs_summary(pool, eda), guide=guide,
    model=llm_stats.get("model") or {}, selection_info=info, run_stats=llm_stats,
    gate_control=gate, targets_summary=summary_t,
    review_counts={"changed_exported": n_changed, "kept_exported": n_kept}, git_ref=GIT_REF)
report_a = report.render_report_a(summary_a)
display(Markdown(report_a))

if PART_A_DONE:
    print("Phần A đã xong từ trước: KHÔNG ghi đè.")
else:
    written = report.write_part_a(
        RUN_DIR, run_id, summary=summary_a, report_md=report_a, review_rows=review_rows,
        figure=figure, guard=report.make_guard(sel.items))
    print("Đã ghi", len(written), "file vào:", RUN_DIR)
    for name in written:
        print("  -", name)
print("\\nViệc cần làm tiếp:")
print("  1. Mở", RUN_DIR / artifacts.REVIEW_SHEET, "bằng Google Sheets và điền bảng (xem hướng dẫn ở trên).")
print("  2. Tải về thành review_sheet_filled.csv, đặt cạnh file trên (hoặc đặt REVIEW_SHEET_FILLED_PATH).")
print("  3. Điền REVIEWER_NAME, rồi chạy phần B (cell dưới, hoặc phiên CPU khác với RUN_PART_A = False).")
if not GATE_CONTROL_PASSED:
    print("  ⚠️ Cổng 1 KHÔNG ĐẠT: không dùng run này để đổi nhãn.")'''

S8 = '''RUN_DIR_B = part_b.find_run_dir(OUTPUT_ROOT, RUN_ID or globals().get("run_id"))
print("Run đang xử lý ở phần B:", RUN_DIR_B)
check = part_b.check_part_b(cfg, RUN_DIR_B, REVIEW_SHEET_FILLED_PATH)
if check.status is None and check.gate_review is not None:
    gate_b = check.gate_review
    display(pd.Series({
        "số bài đề xuất đổi đã kiểm tra": gate_b["changed_exported"],
        "trong đó 'dung'": gate_b["changed_correct"],
        "cần tối thiểu": gate_b["required_correct"],
        "cấu hình": gate_b["configured"],
        "cổng 2": "ĐẠT" if gate_b["passed"] else "KHÔNG ĐẠT",
        "bài giữ News bị đánh 'sai' (LLM bỏ sót)": gate_b["kept_missed"],
    }, name="giá trị").to_frame())
    if gate_b["kept_missed"]:
        print("Nhãn người đề xuất cho bài LLM bỏ sót:", gate_b["kept_missed_by_human_label"])
        print("(Chỉ báo cáo, không ảnh hưởng cổng. Bài nào người ghi Law/Sensitive sẽ có trong file quyết định.)")
elif check.status == part_b.WAITING:
    print("\\n→ Phần B dừng ở đây (không phải lỗi). Điền bảng rồi chạy lại cell này.")'''

S9 = '''if check.status == part_b.ALREADY_COMPLETE:
    zip_path = output.make_zip(RUN_DIR_B, RUN_DIR_B.parent / f"{RUN_DIR_B.name}.zip")
    print("Chỉ đóng zip lại:", zip_path)
elif check.status is not None:
    print("Chưa xuất gì ở bước này (xem hướng dẫn ở cell trước).")
else:
    outcome = part_b.finish_part_b(check)
    print("Kết quả phần B:", outcome["status"])
    if outcome["status"] in (decide.READY, decide.GATE_FAILED):
        display(Markdown(report.render_report_b(outcome["summary"])))
        for name in outcome["files"]:
            print("  -", name)
        zip_path = output.make_zip(RUN_DIR_B, RUN_DIR_B.parent / f"{RUN_DIR_B.name}.zip")
        print(f"File zip: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB). "
              "Zip có file _INTERNAL chứa văn bản bài: chỉ dùng nội bộ.")
        if AUTO_DOWNLOAD_ZIP:
            output.try_download(zip_path)
    if outcome["status"] == decide.READY:
        print("\\nĐã có file quyết định:", RUN_DIR_B / artifacts.DECISIONS)
        print("Lưu ý: kế hoạch V3 của nhóm là GIỮ nhãn News; Silver V3 chỉ chuyển bài có trong file này.")
        print("Code Silver V3 hiện tại chưa theo kế hoạch đó: việc sửa là một task riêng.")'''

SHEET_MD = """## 7. Xuất bảng cho người kiểm tra

Cell dưới chọn ngẫu nhiên (theo seed) `REVIEW_CHANGED_N` bài trong nhóm *đề xuất đổi* và `REVIEW_KEPT_N` bài trong nhóm *giữ News*, trộn thứ tự, rồi lưu `review_sheet_INTERNAL.csv` ở cuối phần A (mã hóa `utf-8-sig` để Google Sheets/Excel không lỗi font).

**Cách điền (làm sau khi phần A xong):**
1. Mở `review_sheet_INTERNAL.csv` bằng **Google Sheets** (Drive → chuột phải → Open with → Google Sheets).
2. Đọc cột `excerpt` rồi điền cột **`human_verdict`**: `dung` hoặc `sai`.
   - Nhóm `de_xuat_doi`: `dung` nghĩa là *nhãn LLM đề xuất đúng*.
   - Nhóm `giu_news`: `dung` nghĩa là *đúng là nên giữ News*; `sai` nghĩa là LLM bỏ sót.
3. Nếu `sai`, điền cột **`human_label`** là một trong `Law_and_Government`, `Sensitive_Subjects`, `News`, `Khac`. Nếu `dung` thì để trống `human_label`. Cột `note` tùy ý.
4. **Đừng** xóa dòng, sửa `id` hay `group`, hay đổi dòng tiêu đề.
5. Xong thì **File → Download → Comma-separated values (.csv)**, đặt tên **`review_sheet_filled.csv`** vào cùng thư mục run (hoặc đặt `REVIEW_SHEET_FILLED_PATH`)."""


def guarded(flag: str, source: str) -> str:
    """Wrap a cell so it runs only when ``flag`` is true (keeps a single code path)."""
    return f"if {flag}:\n" + textwrap.indent(source, "    ")


def cells() -> list[tuple[str, str, str, list[str]]]:
    md = lambda cid, text: ("markdown", cid, text, [])  # noqa: E731
    code = lambda cid, src, tags=None: ("code", cid, src, tags or [])  # noqa: E731
    part_a = lambda cid, src: ("code", cid, guarded("RUN_PART_A", src), [])  # noqa: E731
    part_b = lambda cid, src: ("code", cid, guarded("RUN_PART_B", src), [])  # noqa: E731
    return [
        md("intro", INTRO),
        md("config-md", "## 0. Cấu hình và môi trường\n\nTất cả tham số và ngưỡng nằm ở một cell. **Không cần sửa** để chạy phần A. Trước khi chạy phần B, điền `REVIEWER_NAME`."),
        code("config", CONFIG),
        md("gpu-md", "Phần A cần **GPU T4**. Cell dưới kiểm tra GPU ngay và báo lỗi rõ nếu chưa bật (Runtime → Change runtime type → T4 GPU)."),
        code("gpu", GPU),
        md("install-md", "Clone repo theo `GIT_REF`, cài thư viện (`pip install -e \".[survey,local-llm]\"` cho phần A, `.[survey]` cho phần B), rồi mount Google Drive. Colab sẽ hỏi quyền: chọn **đúng tài khoản có Data Lake**. Data Lake chỉ được đọc."),
        code("clone", CLONE, ["colab-only"]),
        code("install", INSTALL, ["colab-only"]),
        code("drive", DRIVE, ["colab-only"]),
        code("lake", LAKE),
        md("partA-md", "# Phần A (GPU T4)\n\nChỉ chạy khi `RUN_PART_A = True`. Mỗi bước in số liệu đếm lúc chạy (không gán cứng)."),
        md("section-1-md", "## 1. Lấy bài của nhóm mục tiêu\n\nĐọc Bronze qua `BronzeReader` (verify checksum, chỉ đọc), rồi đọc `cluster_assignments.csv` trong `EDA_RUN_DIR`. Dừng và báo lỗi rõ nếu: thiếu file/`_COMPLETE.json`/cột, id không có trong Bronze, số bài nhóm mục tiêu không khớp `EXPECTED_TARGET_SIZE`, hoặc `sha8` trong tên run EDA không khớp Bronze đang dùng.\n\n**Bài lõi/rìa:** một bài là **lõi** khi `distance_to_centroid` ≤ trung vị của nhóm **và** cụm Spectral của bài là cụm Spectral chiếm đa số trong nhóm. Còn lại là **rìa**."),
        part_a("section-1", S1),
        md("section-2-md", "## 2. Bộ đối chứng\n\nHai bộ bài mà ta **đã biết** nhãn đúng, trộn lẫn với nhóm mục tiêu để LLM không biết bài nào là bài nào:\n- `control_law`: `CONTROL_PER_LABEL` bài `Law_and_Government` chọn ngẫu nhiên (theo seed) trong toàn bộ Bronze.\n- `control_news`: `CONTROL_PER_LABEL` bài `News` từ các cụm `CONTROL_NEWS_CLUSTERS` (chia đều), ưu tiên bài lõi.\n\nKhông trùng id giữa các tập. Toàn bộ bài được trộn thứ tự theo seed trước khi gửi cho LLM."),
        part_a("section-2", S2),
        md("section-3-md", "## 3. Prompt\n\nPrompt dựng từ `label_guide.yaml` (tiêu chí, ranh giới, ví dụ **tự viết**). Câu hỏi **trung lập**: \"Bài này thuộc nhãn nào?\". LLM phải trả về đúng một object JSON `{label, confidence, is_junk, reason}`. Câu trả lời sai định dạng bị đánh `parse_error`, **không đoán nhãn**."),
        part_a("section-3", S3),
        md("section-4-md", "## 4. Chạy LLM\n\nModel nạp 4-bit (nf4), giải mã tham lam (`do_sample=False`). Kết quả lưu vào `llm_results_INTERNAL.jsonl` sau mỗi `CHECKPOINT_EVERY` lô (ghi file tạm rồi đổi tên). **Colab bị ngắt thì cứ chạy lại notebook:** bài đã xong được bỏ qua, bài `parse_error` được hỏi lại. Nếu cấu hình, model hoặc label guide đã đổi so với lần lưu trước, notebook **từ chối resume** và báo dùng run mới."),
        part_a("section-4", S4),
        md("section-5-md", "## 5. Cổng 1: chấm bộ đối chứng\n\nTỉ lệ bài `control_law` mà LLM trả `Law_and_Government` và tỉ lệ bài `control_news` mà LLM trả `News`; `parse_error` tính là sai. Cả hai tỉ lệ phải ≥ `GATE_CONTROL_MIN`. Nếu không đạt, **không được dùng kết quả để đổi nhãn**."),
        part_a("section-5", S5),
        md("section-6-md", "## 6. Tổng hợp nhóm mục tiêu\n\n`suggested_change` = LLM trả `Law_and_Government` hoặc `Sensitive_Subjects` **và** độ tin cậy ≥ `MIN_CONFIDENCE_TO_CHANGE`. Còn lại là \"giữ News\". Đây vẫn chỉ là **đề xuất**."),
        part_a("section-6", S6),
        md("section-7-md", SHEET_MD),
        part_a("section-7", S7),
        md("section-a-end-md", "## Kết thúc phần A\n\nGhi `summary_A.json`, `report_A.md`, `review_sheet_INTERNAL.csv`, biểu đồ và `_PART_A_COMPLETE.json` (ghi cuối cùng). Phần A đã xong thì chạy lại sẽ không ghi đè."),
        part_a("section-a-end", S_A_END),
        md("partB-md", "# Phần B (CPU)\n\nChạy sau khi người kiểm tra đã điền bảng. Có thể chạy ở **phiên Colab khác** (đặt `RUN_PART_A = False`): phần B chỉ đọc file đã lưu trên Drive, không cần Data Lake, GPU hay model. Chưa có `review_sheet_filled.csv` thì phần B in hướng dẫn rồi dừng nhẹ."),
        md("section-8-md", "## 8. Đọc bảng đã điền và cổng 2\n\nKiểm tra bảng: đúng tập id đã xuất, không thiếu dòng, `human_verdict` chỉ là `dung`/`sai`, `human_label` hợp lệ khi `sai`. Sai định dạng thì báo lỗi chỉ rõ dòng nào. Cổng 2: số bài `de_xuat_doi` được đánh `dung` ≥ `GATE_REVIEW_MIN_CORRECT` (nếu xuất ít bài hơn `REVIEW_CHANGED_N` thì dùng tỉ lệ tương đương)."),
        part_b("section-8", S8),
        md("section-9-md", "## 9. Quyết định và xuất file\n\nChỉ khi **cổng 1 đạt, cổng 2 đạt và `REVIEWER_NAME` khác rỗng** mới xuất `relabel_decisions_INTERNAL.jsonl` (mỗi dòng một bài đổi nhãn; `human_label` thắng `llm_label`; bài người sửa thành `News`/`Khac` không đưa vào). Không đạt thì chỉ xuất báo cáo nói rõ cổng nào trượt. Còn có `kept_news_INTERNAL.csv`, `junk_candidates.csv` (chỉ id + nhãn), `summary_B.json`, `report_B.md`, rồi `_COMPLETE.json` và file zip.\n\n**Kế hoạch V3 của nhóm:** giữ nhãn `News`; Silver V3 chỉ chuyển những bài có trong file quyết định, bài khác giữ nguyên. Code Silver V3 hiện còn theo kế hoạch cũ (bắt mọi bài News phải có quyết định): sửa là task riêng."),
        part_b("section-9", S9),
    ]


def build_notebook() -> dict:
    notebook_cells = []
    for kind, cell_id, source, tags in cells():
        cell = {"cell_type": kind, "id": cell_id,
                "metadata": {"tags": tags} if tags else {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        notebook_cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": {"name": "02_news_law_review_colab.ipynb", "provenance": [],
                      "gpuType": "T4"},
        },
        "cells": notebook_cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Fail if the notebook is out of sync")
    args = parser.parse_args()
    serialized = json.dumps(build_notebook(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != serialized:
            parser.error(f"Notebook is missing or out of date: {args.output}")
        print("Notebook up to date:", args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print("Generated:", args.output)


if __name__ == "__main__":
    main()
