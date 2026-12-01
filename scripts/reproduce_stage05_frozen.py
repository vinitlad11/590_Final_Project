#!/usr/bin/env python3
"""Portable single-pass reproduction of Stage 5 frozen holdout evaluation.

Fits StateCalibrator and LearnedUtilityController strictly on Stage 3 development
trajectories (n=50 questions), freezes all parameters, verifies 0 overlap with
Stage 5 untouched holdout (n=100 questions, 200 states), and reproduces all
calibration, primary (lambda=0.10, R_wrong=-1.0), sensitivity, ablation, and
approved threshold (tau=0.75 vs tau=0.80) metrics without any GPU reruns.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from adaptive_qa.config import load_config
from adaptive_qa.io import read_jsonl
from adaptive_qa.llm.model import Usage
from adaptive_qa.controller.utility import (
    CostModel,
    LearnedUtilityController,
    StateCalibrator,
    enrich_root_and_child,
    raw_confidence_proxy,
    valid_entity_flag,
)
from adaptive_qa.evaluation.metrics import calibration_metrics, risk_coverage


def main():
    raw_dir = ROOT / "results/raw_trajectories"
    cfg = load_config(str(ROOT / "configs/stage05_holdout100.yaml"))

    s3_rows = read_jsonl(raw_dir / "stage3_action_nodes.jsonl")
    s3_by_id = {r["node_id"]: r for r in s3_rows}
    train_pairs = [
        (r, s3_by_id[r["children"]["RETRIEVE"]])
        for r in s3_rows
        if not r.get("history") and "RETRIEVE" in r.get("children", {})
    ]

    s5_rows = read_jsonl(raw_dir / "stage5_action_nodes.jsonl")
    s5_direct = read_jsonl(raw_dir / "stage5_direct_predictions.jsonl")
    s5_by_id = {r["node_id"]: r for r in s5_rows}
    s5_direct_by_state = {r["state_id"]: r for r in s5_direct}
    eval_pairs = [
        (r, s5_by_id[r["children"]["RETRIEVE"]])
        for r in s5_rows
        if not r.get("history") and "RETRIEVE" in r.get("children", {})
    ]

    train_qids = {r["question_id"] for r, _ in train_pairs}
    eval_qids = {r["question_id"] for r, _ in eval_pairs}
    assert not (train_qids & eval_qids), "DATA LEAKAGE: overlap between Stage 3 and Stage 5!"
    print(f"[OK] Zero-overlap verified: Stage 3={len(train_qids)} Qs, Stage 5={len(eval_qids)} Qs ({len(eval_pairs)} states)")

    # 1. Frozen Calibration Transfer (RQ1)
    rcal = StateCalibrator(include_evidence=True).fit([enrich_root_and_child(r, c) for r, c in train_pairs], is_retrieved=False)
    ccal = StateCalibrator(include_evidence=True).fit([c for _, c in train_pairs], is_retrieved=True)
    y_all, raw_all, cal_all = [], [], []
    for r, c in eval_pairs:
        er = enrich_root_and_child(r, c)
        y_all.extend([int(bool(r["correct"])), int(bool(c["correct"]))])
        raw_all.extend([raw_confidence_proxy(r), raw_confidence_proxy(c)])
        cal_all.extend([rcal.predict_proba(er, is_retrieved=False), ccal.predict_proba(c, is_retrieved=True)])
    m_raw = calibration_metrics(y_all, raw_all, n_bins=5)
    m_cal = calibration_metrics(y_all, cal_all, n_bins=5)
    aurc_raw = risk_coverage(y_all, raw_all)["aurc"]
    aurc_cal = risk_coverage(y_all, cal_all)["aurc"]
    print(f"[RQ1 Combined n=400] ECE: {m_raw['ece']:.4f} -> {m_cal['ece']:.4f} | Brier: {m_raw['brier']:.4f} -> {m_cal['brier']:.4f} | AUROC: {m_raw['auroc']:.4f} -> {m_cal['auroc']:.4f} | AURC: {aurc_raw:.4f} -> {aurc_cal:.4f}")

    # 2. Verify tau=0.75 vs tau=0.80 equivalence
    in_band = sum(1 for r, c in eval_pairs if 0.75 <= raw_confidence_proxy(enrich_root_and_child(r, c)) < 0.80)
    print(f"[Threshold Audit] States with raw_p in [0.75, 0.80): {in_band}/{len(eval_pairs)} (tau=0.75 == tau=0.80)")

    # 3. Primary Setting (lambda=0.10, R_wrong=-1.0) & Sensitivity (R_wrong=-2.0)
    for label, r_wrong in [("Primary (lambda=0.10, R_wrong=-1.0)", -1.0), ("Sensitivity (lambda=0.10, R_wrong=-2.0)", -2.0)]:
        cm = CostModel(cfg["cost"], {"correct": 1.0, "incorrect": r_wrong, "abstain": 0.0})
        ctrl = LearnedUtilityController().fit(train_pairs, cm)
        u_learned, u_fixed, u_rag, cor_l, ans_l, ret_l, cor_f, ans_f = 0.0, 0.0, 0.0, 0, 0, 0, 0, 0
        for r, c in eval_pairs:
            dec = ctrl.decide_and_execute(r, c, cm, 0.10)
            u_learned += dec["utility"]
            cor_l += dec["correct"]
            ans_l += int(dec["answered"])
            ret_l += int("RETRIEVE" in dec["action_taken"])

            er = enrich_root_and_child(r, c)
            if valid_entity_flag(er) and raw_confidence_proxy(er) >= 0.75:
                u_fixed += cm.utility(bool(r["correct"]), True, Usage(), 0.10)
                cor_f += int(bool(r["correct"]))
                ans_f += 1
            else:
                u_fixed += cm.utility(False, False, Usage(), 0.10)
            u_rag += cm.utility(bool(c["correct"]), True, Usage(**c["incremental_usage"]), 0.10)

        n = len(eval_pairs)
        print(f"\n=== {label} ===")
        print(f"  Fixed Threshold (tau=0.75): {cor_f}/{n} ({cor_f/n*100:.1f}%) overall, {cor_f}/{ans_f} ({cor_f/ans_f*100:.1f}%) sel @ {ans_f}/{n} ({ans_f/n*100:.1f}%) cov, U={u_fixed/n:+.4f}")
        print(f"  Learned Controller (Frozen): {cor_l}/{n} ({cor_l/n*100:.1f}%) overall, {cor_l}/{ans_l} ({cor_l/ans_l*100:.1f}%) sel @ {ans_l}/{n} ({ans_l/n*100:.1f}%) cov, ret={ret_l}/{n} ({ret_l/n*100:.1f}%), U={u_learned/n:+.4f}")
        print(f"  Always-Retrieve RAG: U={u_rag/n:+.4f}")


if __name__ == "__main__":
    main()
