# Learning When to Answer, Retrieve, or Reason: A Cost-Aware, Confidence-Calibrated Controller for LLM Question Answering

**Author:** Vinit Pareshkumar Lad  
**Advisor:** Dr. Ahmadnia  
**Program:** M.S. in Computer Science (CS 590), California State University, Dominguez Hills (CSUDH)  
**Repository:** https://github.com/vinitlad11/590_Final_Project

---

## 1. Overview & Protocol Compliance

This repository contains the complete, frozen Stage 6 reproducibility package, LaTeX final report, preserved Stage 3 & Stage 5 raw trajectories, and an interactive 200-state live defense simulator for evaluating cost-aware selective question answering on QANTA 2021 Quizbowl questions using `Qwen/Qwen2.5-3B-Instruct`.

All Stage 5 results follow a strict **zero-leakage, single-pass frozen evaluation protocol**:
- **Strictly Training-Only Corpus:** `data/raw/evidence_corpus_qanta2021_train_top500.jsonl` (`496` non-missing Wikipedia articles, `1,973` passages up to `150` words each, `pilot_or_dev_files_consulted = False`, SHA-256 `7e7d7b4642466531fe2129509b77fd23517b2cecbaa43f18dbc552a2e06901f9`).
- **Pinned Models & Prompt:** `Qwen/Qwen2.5-3B-Instruct` (`revision: aa8e72537993ba99e69dfaafa59ed015b17504d1`, prompt `qa-answer-v4`, `6.28 GiB` allocated / `7.61 GiB` reserved VRAM on free Colab Tesla T4) and Stage 2/4 baseline `Qwen/Qwen2.5-0.5B-Instruct` (`revision: 7ae557604adf67be50417f59c2c2f167def9a775`).
- **Development-Only Fitting & Pre-Evaluation Freeze:** Both `StateCalibrator` and `LearnedUtilityController` were fitted exclusively on Stage 3 development trajectories (`n = 50` questions, `100` states) and frozen prior to single-pass evaluation on the untouched Stage 5 holdout (`60` untouched `train` + `40` untouched `dev` = `100` questions, `200` states, `400` nodes, `0/100` overlap with Stage 3).
- **Approved Threshold Reconciliation (`τ = 0.75` vs. `τ = 0.80`):** Auditing `src/adaptive_qa/pilot.py` (line 328) confirmed that `0.80` was carried over from the Stage 3 evaluation grid while `0.75` was approved in Stage 4. Evaluating `τ = 0.75` directly on preserved Stage 5 outputs confirms **`0/200` holdout states** have raw confidence in `[0.75, 0.80)`, making `τ = 0.75` and `τ = 0.80` empirically identical across all metrics.

---

## 2. Objective Stage 5 Holdout Results Summary (`n = 200` States)

### Primary Setting (`λ = 0.10`, `R_wrong = -1.0`)

| Policy | Overall Acc | Selective Acc | Cov / Abstain | Ret Rate | Avg Tok | Mean `U` | `U_sunk` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Direct LLM Answering | 71/200 (35.5%) | 71/200 (35.5%) | 200 / 0 (100% / 0%) | 0/200 (0.0%) | 444.8 | `-0.2900` | `-0.3345` |
| 2. Root Answering (No Ret) | 71/200 (35.5%) | 71/200 (35.5%) | 200 / 0 (100% / 0%) | 0/200 (0.0%) | 889.8 | `-0.2900` | `-0.3790` |
| 3. Always-Retrieve RAG | 48/200 (24.0%) | 48/200 (24.0%) | 200 / 0 (100% / 0%) | 200/200 (100%) | 3,334.2 | `-0.7644` | `-0.8534` |
| **4. Fixed Threshold (`τ = 0.75*`)** | **65/200 (32.5%)** | **65/135 (48.1%)** | **135 / 65 (67.5% / 32.5%)** | **0/200 (0.0%)** | **889.8** | **`-0.0250`** | **`-0.1140`** |
| 5. Low-Conf Triggered RAG | 59/200 (29.5%) | 59/200 (29.5%) | 200 / 0 (100% / 0%) | 126/200 (63.0%) | 2,395.2 | `-0.5605` | `-0.6495` |
| 6. Learned Controller (Frozen) | 42/200 (21.0%) | 42/76 (55.3%) | 76 / 124 (38.0% / 62.0%) | 62/200 (31.0%) | 1,670.4 | `-0.0381` | `-0.1270` |
| 7. Oracle Upper Bound | 79/200 (39.5%) | 79/79 (100.0%) | 79 / 121 (39.5% / 60.5%) | 8/200 (4.0%) | 987.4 | `+0.3852` | `+0.2963` |

- **Primary Trade-Off:** The frozen Learned Controller (`U = -0.0381`) underperforms Fixed Threshold (`U = -0.0250`) by `0.0131` utility in the primary setting because Stage 3 retrieval optimism caused `62/200 (31.0%)` retrievals on a sparse corpus (`29/200 = 14.5%` top-3 alias hits vs. `73/100 = 73.0%` in Stage 3; `31` RAG distractions vs. `8` corrections). It outperforms Always-Retrieve RAG by `+0.7263` utility with `49.9%` fewer tokens.
- **Calibration Trade-Off (`n = 400` nodes):** Combined ECE fell `-71.2%` (`0.5267 → 0.1518`) and Brier fell `-53.9%` (`0.4489 → 0.2069`), while combined AUROC dropped (`0.7881 → 0.6864`) and AURC rose (`0.5161 → 0.5882`) due to post-retrieval distribution shift (`Root` AUROC remained flat `0.8009 → 0.7966`).
- **Sensitivity Analyses (Reported Separately):** At `λ ≥ 0.20` (`R_wrong = -1.0`), the controller automatically shuts off retrieval (`0/200`) and reaches positive utility `U = +0.1150` (`40/57 = 70.2%` selective at `57/200 = 28.5%` coverage / `71.5%` abstention). At `R_wrong = -2.0, λ = 0.10`, it leads deployable policies (`U = -0.0983` vs. `-0.3750` Fixed Threshold), albeit at `183/200 (91.5%)` abstention. No formal statistical significance tests were run on `n = 200` states.

---

## 3. Repository Structure (Stage 6 Final Package)

```text
590_Final_Project/
├── README.md                                  # Complete documentation & reproduction guide
├── configs/
│   └── stage05_holdout100.yaml                # Frozen Stage 5 experiment configuration
├── demo/
│   └── adaptive_qa_live_demo.html             # Live 200-state interactive defense simulator
├── manifests/
│   ├── stage05_holdout100_manifest.json       # Frozen 100 holdout QIDs (60 train + 40 dev, 0 overlap)
│   └── frozen_versions.json                   # Pinned model revisions, corpus & raw output SHA-256s
├── report/
│   └── CS590_Final_Report.tex                 # CSUDH-formatted Stage 6 Final Report (LaTeX)
├── results/
│   ├── raw_trajectories/                      # Preserved Stage 3 & Stage 5 JSONL outputs
│   └── stage05_frozen_eval/                   # Verified JSON reports, CSV tables, and PNG figures
├── scripts/
│   ├── reproduce_stage05_frozen.py            # Zero-GPU single-pass reproduction script
│   └── run_tests.py                           # Automated 30-test unit suite
└── src/adaptive_qa/                           # Core package (LLM, BM25, calibrator, controller)
```

---

## 4. Quick Reproduction & Live Simulator

### A. Run Automated Unit Tests & Reproduce Stage 5 Frozen Metrics (No GPU Required)
```bash
python scripts/run_tests.py
python scripts/reproduce_stage05_frozen.py
```

### B. Launch the Live Interactive Defense Simulator
Open `demo/adaptive_qa_live_demo.html` directly in Chrome, Edge, or Firefox (no backend server required). All 200 untouched Stage 5 holdout states and exact frozen Stage 3 controller equations are embedded in the file so you can sweep `λ ∈ [0.00, 0.80]`, toggle `R_wrong ∈ {-1.0, -2.0}`, inspect top-3 BM25 passages, and watch the 7-policy leaderboard update in real time.
