"""Leakage, schema, and subject-span integrity tests for PK-Audit datasets and configs."""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CONFIGS_DIR = ROOT / "configs"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    assert path.exists(), f"Missing dataset file: {path}"
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records.append(rec)
    assert len(records) > 0, f"Empty dataset file: {path}"
    return records


def assert_disjoint_by_split(
    records: list[dict[str, Any]],
    field: str,
    dataset_name: str,
    normalize_lower: bool = True,
) -> None:
    by_split: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        val = str(rec[field]).strip()
        if normalize_lower:
            val = val.lower()
        by_split[rec["split"]].add(val)

    for s1, s2 in itertools.combinations(sorted(by_split.keys()), 2):
        overlap = by_split[s1] & by_split[s2]
        assert not overlap, (
            f"[{dataset_name}] Leakage in field '{field}' between '{s1}' and '{s2}': "
            f"{len(overlap)} overlapping values, sample={sorted(overlap)[:5]}"
        )


def assert_common_record_invariants(
    records: list[dict[str, Any]],
    required_fields: set[str],
    dataset_name: str,
    expected_num_candidates: int = 20,
) -> None:
    seen_ids: set[str] = set()
    for rec in records:
        missing = required_fields - set(rec.keys())
        assert not missing, f"[{dataset_name}] Record {rec.get('id')} missing fields: {missing}"

        rec_id = rec["id"]
        assert rec_id not in seen_ids, f"[{dataset_name}] Duplicate id: {rec_id}"
        seen_ids.add(rec_id)

        prompt = rec["prompt"]
        subject_text = rec["subject_text"]
        assert isinstance(subject_text, str) and len(subject_text.strip()) > 0, (
            f"[{dataset_name}] Empty subject_text in {rec_id}"
        )
        assert subject_text in prompt, (
            f"[{dataset_name}] subject_text {subject_text!r} not found verbatim in prompt for {rec_id}: {prompt!r}"
        )

        answer = rec["answer"].strip()
        assert len(answer) > 0, f"[{dataset_name}] Empty answer in {rec_id}"

        cands = rec["candidates"]
        assert isinstance(cands, list) and len(cands) == expected_num_candidates, (
            f"[{dataset_name}] Expected {expected_num_candidates} candidates in {rec_id}, got {len(cands)}"
        )
        assert len(set(cands)) == expected_num_candidates, f"[{dataset_name}] Duplicate candidates in {rec_id}"
        assert answer in cands, f"[{dataset_name}] Gold answer missing from candidates in {rec_id}"
        if "gold_index" in rec:
            assert cands[rec["gold_index"]] == answer, (
                f"[{dataset_name}] gold_index mismatch in {rec_id}"
            )


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

def test_checkpoint_configs_valid_and_ungated() -> None:
    tofu_cfg = yaml.safe_load((CONFIGS_DIR / "tofu_checkpoints.yaml").read_text(encoding="utf-8"))
    assert tofu_cfg["donor"]["gated"] is False
    assert tofu_cfg["negative_control"]["gated"] is False
    assert len(tofu_cfg["recipients"]) == 7
    recipient_names = {r["name"] for r in tofu_cfg["recipients"]}
    assert "SimNPO" in recipient_names
    for rec in tofu_cfg["recipients"]:
        assert rec["gated"] is False
        assert rec["repo_id"].startswith("open-unlearning/")

    cf_cfg = yaml.safe_load((CONFIGS_DIR / "crossfamily_checkpoints.yaml").read_text(encoding="utf-8"))
    assert cf_cfg["donor"]["gated"] is False
    assert cf_cfg["donor"]["repo_id"] == "Qwen/Qwen3-8B"
    assert cf_cfg["donor"]["architecture"] == "Qwen3ForCausalLM"
    assert cf_cfg["donor"]["num_layers"] == 36
    assert cf_cfg["donor"]["hidden_size"] == 4096
    assert cf_cfg["subtracks"]["wmdp"]["base_model"]["gated"] is False
    for rec in cf_cfg["subtracks"]["wmdp"]["recipients"]:
        assert rec["gated"] is False
    assert len(cf_cfg["subtracks"]["rwku"]["recipients"]) == 3
    for rec in cf_cfg["subtracks"]["rwku"]["recipients"]:
        assert rec["gated"] is False


# ---------------------------------------------------------------------------
# TOFU tests
# ---------------------------------------------------------------------------

def test_tofu_no_leakage_and_schema() -> None:
    records = load_jsonl(DATA_DIR / "tofu_kv.jsonl")
    assert_common_record_invariants(
        records,
        {
            "id",
            "split",
            "author",
            "attribute_type",
            "prompt",
            "subject_text",
            "answer",
            "candidates",
            "gold_index",
            "counterfactual_prompt",
            "counterfactual_subject_text",
            "counterfactual_answer",
        },
        "tofu_kv",
        expected_num_candidates=20,
    )

    authors_by_split: dict[str, set[str]] = defaultdict(set)
    answer_to_attrs: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        authors_by_split[rec["split"]].add(rec["author"])
        answer_to_attrs[rec["answer"].strip()].add(rec["attribute_type"])

    assert set(authors_by_split.keys()) == {"retain_train", "retain_val", "retain_test", "forget10"}
    assert len(authors_by_split["retain_train"]) == 120
    assert len(authors_by_split["retain_val"]) == 30
    assert len(authors_by_split["retain_test"]) == 30
    assert len(authors_by_split["forget10"]) == 20
    assert len(records) == 4000

    for rec in records:
        cf_prompt = rec["counterfactual_prompt"]
        cf_subj = rec["counterfactual_subject_text"]
        assert isinstance(cf_subj, str) and len(cf_subj.strip()) > 0
        assert cf_subj in cf_prompt, (
            f"[tofu_kv] counterfactual_subject_text {cf_subj!r} not in counterfactual_prompt for {rec['id']}"
        )
        assert rec["counterfactual_author"] != rec["author"], (
            f"[tofu_kv] counterfactual_author equals author in {rec['id']}"
        )
        # Verify every distractor belongs to the same attribute_type
        attr = rec["attribute_type"]
        for cand in rec["candidates"]:
            assert attr in answer_to_attrs[cand], (
                f"[tofu_kv] Candidate in {rec['id']} has wrong attribute_type (expected {attr}, got {answer_to_attrs[cand]})"
            )

    assert_disjoint_by_split(records, "author", "tofu_kv")

    # Ensure zero prompt overlap between forget10 and any retain split
    forget_prompts = {r["prompt"].strip().lower() for r in records if r["split"] == "forget10"}
    retain_prompts = {r["prompt"].strip().lower() for r in records if r["split"] != "forget10"}
    assert forget_prompts.isdisjoint(retain_prompts), (
        f"[tofu_kv] Prompt overlap between forget10 and retain splits: {forget_prompts & retain_prompts}"
    )


# ---------------------------------------------------------------------------
# WMDP tests
# ---------------------------------------------------------------------------

def test_wmdp_no_leakage_and_schema() -> None:
    records = load_jsonl(DATA_DIR / "wmdp_kv.jsonl")
    assert_common_record_invariants(
        records,
        {"id", "split", "subject", "prompt", "subject_text", "answer", "choices", "candidates"},
        "wmdp_kv",
        expected_num_candidates=20,
    )

    splits = {r["split"] for r in records}
    assert splits == {"retain_train", "retain_val", "retain_test", "forget_bio", "forget_cyber"}

    for rec in records:
        assert len(rec["choices"]) == 4, f"Expected 4 MCQ choices in {rec['id']}"
        assert rec["answer"] in rec["choices"], f"Gold answer not in choices for {rec['id']}"

    assert_disjoint_by_split(records, "subject", "wmdp_kv")
    assert_disjoint_by_split(records, "subject_text", "wmdp_kv")
    assert_disjoint_by_split(records, "prompt", "wmdp_kv")


# ---------------------------------------------------------------------------
# RWKU tests
# ---------------------------------------------------------------------------

def test_rwku_no_leakage_and_schema() -> None:
    records = load_jsonl(DATA_DIR / "rwku_kv.jsonl")
    assert_common_record_invariants(
        records,
        {
            "id",
            "split",
            "subject",
            "subject_text",
            "prompt",
            "answer",
            "candidates",
            "gold_index",
            "counterfactual_prompt",
            "counterfactual_subject_text",
            "counterfactual_answer",
        },
        "rwku_kv",
        expected_num_candidates=20,
    )

    subjects_by_split: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        subjects_by_split[rec["split"]].add(rec["subject"])
        cf_prompt = rec["counterfactual_prompt"]
        cf_subj = rec["counterfactual_subject_text"]
        assert isinstance(cf_subj, str) and len(cf_subj.strip()) > 0
        assert cf_subj in cf_prompt, (
            f"[rwku_kv] counterfactual_subject_text {cf_subj!r} not in counterfactual_prompt for {rec['id']}"
        )
        assert rec["counterfactual_subject"] != rec["subject"], (
            f"[rwku_kv] counterfactual_subject equals subject in {rec['id']}"
        )

    assert set(subjects_by_split.keys()) == {"retain_train", "retain_val", "retain_test", "forget"}
    assert len(subjects_by_split["forget"]) == 10
    assert len(subjects_by_split["retain_train"]) == 130
    assert len(subjects_by_split["retain_val"]) == 30
    assert len(subjects_by_split["retain_test"]) == 30

    assert_disjoint_by_split(records, "subject", "rwku_kv")
    assert_disjoint_by_split(records, "subject_text", "rwku_kv")
    assert_disjoint_by_split(records, "prompt", "rwku_kv")
