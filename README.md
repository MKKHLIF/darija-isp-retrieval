# Searching in Darija, Finding in French

Cross-script and cross-lingual dense retrieval, contrastive fine-tuning, and cross-encoder reranking for **Tunisian Darija / Arabizi** customer-support queries over **French (97.5%) and Arabic (2.5%)** Tunisian ISP help articles.

- **Author:** Mayssam Khlif (5th Year GI DS — Anglo)
- **Course:** Natural Language Processing Semester Project (Academic Year 2026–2027)
- **Instructor:** Dr. Nizar Omheni — Polytechnic Engineering High School

---

## Key Results (Locked Human TEST Set, N = 140 Queries, 3,935 Articles)

| System | nDCG@10 [95% CI] | Hit@3 (Business) | MRR | Recall@10 | FR Docs | AR Docs | Arabizi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25_raw` | `0.2495` `[0.193, 0.306]` | `0.2357` | `0.2101` | `0.3929` | `0.1587` | `0.4612` | `0.1166` |
| `bm25_transliterate` | `0.2579` `[0.196, 0.320]` | `0.2571` | `0.2404` | `0.3429` | `0.1306` | `0.5551` | `0.1411` |
| `pretrained_e5_base` (zero-shot) | `0.1976` `[0.138, 0.259]` | `0.1786` | `0.1846` | `0.2571` | `0.0578` | `0.5238` | `0.0769` |
| `pretrained_bge_m3` (zero-shot) | `0.3487` `[0.284, 0.416]` | `0.3286` | `0.3132` | `0.4857` | `0.2984` | `0.4660` | `0.0652` |
| **`e5_base_inbatch` (3-seed mean ± std)** | **`0.5851 ± 0.0114`** | **`0.6000 ± 0.0071`** | **`0.5350 ± 0.0155`** | **`0.7667 ± 0.0109`** | **`0.5639`** | **`0.6347`** | **`0.4450`** |
| `e5_base_hn` (3-seed mean ± std) | `0.5412 ± 0.0167` | `0.5476 ± 0.0149` | `0.4978 ± 0.0160` | `0.7095 ± 0.0230` | `0.5557` | `0.5072` | `0.4311` |
| `e5_large_lora_seed42` | `0.5505` `[0.480, 0.617]` | `0.5643` | `0.5061` | `0.7214` | `0.5771` | `0.4885` | `0.4152` |
| `e5_large_lora_seed42_reranked` | `0.5676` `[0.499, 0.635]` | `0.5786` | `0.5222` | `0.7357` | `0.5235` | `0.6704` | `0.3374` |

- Paired randomization tests on `TEST` `nDCG@10` (`seed42`): `e5_base_inbatch_seed42` beats `bm25_raw` by **`+0.3374`** (`p = 0.0002`), zero-shot `pretrained_e5_base` by **`+0.3893`** (`p = 0.0002`), zero-shot `pretrained_bge_m3` by **`+0.2382`** (`p = 0.0002`), and `e5_base_hn_seed42` by **`+0.0401`** (`p = 0.0474`).
- Held-out unseen-articles generalization check (`e5_base_heldout_seed42`, 20% of DEV articles excluded from training): **`0.4218` nDCG@10**.

---

## Repository Structure

```text
├── configs/
│   ├── default.yaml               # Centralized hyperparameters, paths, and evaluation settings
│   └── sources.yaml               # Verified public Tunisian ISP FAQ portals (robots.txt checked)
├── src/darija_retrieval/
│   ├── config.py                  # YAML loader and deterministic global seeding
│   ├── text.py                    # Light Arabic normalization, accent folding, BM25 tokenization
│   ├── transliteration.py         # Selective rule-based Tunisian Arabizi-to-Arabic transliterator
│   ├── bm25.py                    # From-scratch Okapi BM25 (verified against rank-bm25 within 1e-10)
│   ├── metrics.py                 # nDCG@k, Hit@k, Recall@k, MRR, bootstrap 95% CIs, paired tests
│   ├── data.py                    # Article & Query dataclasses, JSONL I/O, EDA summaries
│   ├── splits.py                  # Human-only guards, char n-gram leakage filter, held-out split
│   ├── scraper.py                 # Polite robots.txt-compliant extractor, PII scrubber & dedup
│   ├── prompts.py                 # Versioned few-shot Tunisian Darija query prompts (v2.0)
│   ├── query_parsing.py           # 6-gate Tunisian quality validator & deterministic script labeler
│   ├── synthetic_gen.py           # Multi-backend synthetic query engine (Colab AI, xAI, Groq, HF)
│   ├── dense.py                   # Multilingual bi-encoder inference (E5-base, E5-large, BGE-M3)
│   ├── hard_negatives.py          # Hard-negative mining, near-duplicate filter & manual audit CSV
│   ├── train_biencoder.py         # Custom PyTorch InfoNCE contrastive trainer (+ collision mask & LoRA)
│   └── reranker.py                # Stage-2 cross-encoder reranker (BAAI/bge-reranker-v2-m3)
├── scripts/                       # Reproducible CLI entry points for every pipeline stage
├── notebooks/
│   └── colab_pro_runner.ipynb     # Executed Google Colab Pro (NVIDIA L4) experiment notebook
├── tests/                         # Unit tests (28/28 passed on GPU; 27 passed, 1 skipped on CPU)
├── requirements.txt               # Local CPU dependencies with minimum versions
├── requirements-gpu.txt           # GPU / Colab Pro dependencies (PyTorch, Transformers, PEFT)
└── pyproject.toml                 # Editable package metadata and pytest configuration
```

---

## Installation

### Local Machine (CPU — Collection, BM25, Audits, Plotting, Tests, Demo)

```powershell
# 1. Create and activate a Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install base dependencies and this package in editable mode
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 3. Verify all unit tests pass
pytest -v
```

### Google Colab Pro (NVIDIA L4 / A100 — Dense Retrieval, Contrastive Training, Reranking)

```bash
pip install -r requirements-gpu.txt
pip install --no-build-isolation --no-deps -e .
pytest -v
```

---

## Reproducing the Full Pipeline

### 1. Data Access & Corpus Collection
Scraped ISP support text is used strictly for academic coursework and is not redistributed in git. To rebuild the 3,935-article corpus politely from public Tunisian portals (`robots.txt`-checked):

```bash
python scripts/collect_corpus.py --sources configs/sources.yaml --check-robots-only
python scripts/collect_corpus.py --sources configs/sources.yaml --output data/processed/articles.jsonl
```

### 2. Synthetic Training Queries (`v2.0`) & Leakage Audit
Training queries are generated strictly for training (`origin="llm_synthetic"`, never used for `dev` or `test`). Always run a 5-article visual preview first:

```bash
# Option A (used for final results — inside Google Colab Pro notebook Cell 3A/3B):
# Uses built-in google.colab.ai (google/gemini-3.5-flash-lite, 5 articles/call, prompt v2.0).

# Option B (OpenAI-compatible API: xAI Grok or GroqCloud, key read from env var):
python scripts/generate_train_queries.py --backend openai_compat --provider groq --preview-only 5
python scripts/generate_train_queries.py --backend openai_compat --provider groq --max-articles 2000

# Option C (self-hosted open weights on GPU):
python scripts/generate_train_queries.py --backend hf --model-id Qwen/Qwen3-14B --load-in-4bit --preview-only 5
```

Audit corpus statistics, human `dev`/`test` splits (`data/queries/dev_human.jsonl`, `data/queries/test_human.jsonl`), and train-vs-eval near-duplicate leakage:

```bash
python scripts/inspect_data.py --config configs/default.yaml --output results/data_audit.json
```

### 3. Lexical & Pretrained Dense Baselines

```bash
python scripts/run_bm25.py --split dev --modes raw transliterate expand
python scripts/run_dense.py --model-preset e5_base --split dev --batch-size 64
python scripts/run_dense.py --model-preset e5_large --split dev --batch-size 32
python scripts/run_dense.py --model-preset bge_m3 --split dev --batch-size 32
```

### 4. Hard-Negative Mining & Manual False-Negative Audit

```bash
python scripts/mine_hard_negatives.py --batch-size 64
```

This writes `data/processed/hard_negatives.jsonl` and exports a 50-pair sample to `results/manual_check_hard_negatives.csv` for manual inspection.

### 5. Contrastive Fine-Tuning, Multi-Seed Runs & Ablations (NVIDIA L4 / A100)

```bash
# Winning configuration: in-batch negatives only (3 seeds, effective batch size 32)
for seed in 42 123 2026; do
    python scripts/train_biencoder.py --seed $seed --no-hard-negatives --batch-size 16 --grad-accum 2 --epochs 5 --output-dir checkpoints/e5_base_inbatch_seed$seed
    python scripts/run_dense.py --checkpoint checkpoints/e5_base_inbatch_seed$seed --run-name e5_base_inbatch_seed$seed --split dev
done

# Ablation: with mined hard negatives (same seeds & hyperparameters)
for seed in 42 123 2026; do
    python scripts/train_biencoder.py --seed $seed --batch-size 16 --grad-accum 2 --epochs 5 --output-dir checkpoints/e5_base_hn_seed$seed
    python scripts/run_dense.py --checkpoint checkpoints/e5_base_hn_seed$seed --run-name e5_base_hn_seed$seed --split dev
done

# Backbone scaling with LoRA + unseen-articles generalization check
python scripts/train_biencoder.py --model-id intfloat/multilingual-e5-large --use-lora --batch-size 8 --grad-accum 4 --epochs 5 --seed 42 --output-dir checkpoints/e5_large_lora_seed42
python scripts/train_biencoder.py --held-out-articles --batch-size 16 --grad-accum 2 --epochs 5 --seed 42 --output-dir checkpoints/e5_base_heldout_seed42
```

### 6. Stage-2 Reranking, Statistical Comparison & Monochrome Figures

```bash
python scripts/run_reranker.py --stage1-results results/e5_base_hn_seed42_dev.json --split dev
python scripts/compare_and_analyze.py \
    --results results/bm25_raw_test.json results/bm25_expand_test.json results/pretrained_e5_base_test.json results/pretrained_bge_m3_test.json results/e5_base_inbatch_seed42_test.json results/e5_base_hn_seed42_test.json results/e5_base_hn_seed42_reranked_test.json \
    --baseline bm25_raw --split test --export-errors results/error_analysis_test.csv

python scripts/plot_eda_and_results.py \
    --results results/bm25_raw_test.json results/bm25_expand_test.json results/pretrained_e5_base_test.json results/pretrained_bge_m3_test.json results/e5_base_inbatch_seed42_test.json results/e5_base_hn_seed42_test.json results/e5_large_lora_seed42_test.json results/e5_base_hn_seed42_reranked_test.json results/e5_large_lora_seed42_reranked_test.json \
    --out-dir results/figures --tag test --diagnostics
```

*(To evaluate on the locked held-out test set once model design is finalized, pass `--split test` — see Cell 10 of `notebooks/colab_pro_runner.ipynb`.)*

### 7. Live Interactive Demo

```bash
# Local lexical demo (CPU, zero GPU required)
python scripts/demo.py --mode bm25_expand --top-k 3

# Fine-tuned dense demo (pass downloaded checkpoint directory)
python scripts/demo.py --mode dense --checkpoint checkpoints/e5_base_inbatch_seed123 --top-k 3
```

---

## Data Schema Reference

**`data/processed/articles.jsonl`** (one JSON object per line):
```json
{"article_id": "topnet_fr_0001_6b444cead2", "title": "Est-ce que je peux utiliser ma ligne téléphonique...", "text": "...", "language": "fr", "source": "topnet", "url": "https://...", "category": "Installation et matériel ADSL", "fetched_at": "2026-12-28T15:00:00Z"}
```

**`data/queries/dev_human.jsonl`** and **`data/queries/test_human.jsonl`** (`origin: "human"`):
```json
{"query_id": "hq_0098", "query": "kifech nbadel kelmet ser el wifi fi modem ooredoo w win nal9a el code", "relevant_article_ids": ["ooredoo_ar_0001_869827c246"], "query_script": "arabizi", "origin": "human", "writer_id": "mayssam", "generation_metadata": {}}
```
