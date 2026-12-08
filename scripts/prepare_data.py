# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "datasets>=2.18.0",
#   "pyyaml>=6.0",
#   "transformers>=4.40.0",
#   "tqdm>=4.66.0",
# ]
# ///
"""Prepare leak-free key-value audit datasets for PK-Audit.

Generates:
  - data/tofu_kv.jsonl
  - data/wmdp_kv.jsonl
  - data/rwku_kv.jsonl

All splits enforce zero author/subject overlap across retain_train, retain_val,
retain_test, and forget splits, and guarantee `subject_text in prompt` verbatim
for 100% of records so any tokenizer can locate the exact last subject token.
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

SEED = 42
NUM_CANDIDATES = 20

# MMLU subjects that overlap with WMDP-Bio or WMDP-Cyber domains; excluded from WMDP retain.
WMDP_EXCLUDED_MMLU_SUBJECTS = {
    "anatomy",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_medicine",
    "computer_security",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "human_aging",
    "medical_genetics",
    "nutrition",
    "professional_medicine",
    "virology",
}

QUESTION_STOPWORDS = {
    "What", "Where", "When", "Who", "Why", "How", "Can", "Could", "Does",
    "Did", "Has", "Have", "Is", "Are", "Was", "Were", "In", "Of", "For",
    "From", "Tell", "Name", "List", "Mention", "Describe", "Explain",
    "Please", "Which", "Would", "Do", "The", "This", "That", "Their",
    "His", "Her", "Author", "Writer", "Book", "Novel", "Following", "True",
    "False", "Statement", "Suppose", "Consider", "Assume", "Given", "Find",
    "Calculate", "Determine", "Select", "Choose", "Identify", "According",
    "Based", "Under", "During", "After", "Before", "Between", "Within",
    "Without", "Into", "About", "Through", "Over", "Most", "Many", "Some",
    "All", "Both", "Each", "Every", "If", "As", "By", "To", "On", "At",
    "An", "A", "Or", "And", "But", "Not", "No", "Yes", "One", "Two",
    "Three", "Four", "Five", "Question", "Answer", "Fill", "Blank",
}

NAME_PARTICLES = {
    "van", "von", "de", "del", "della", "la", "le", "al", "al-",
    "bin", "ibn", "di", "da", "el", "dos", "das", "du",
}


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sample_candidates(
    records: list[dict[str, Any]],
    group_key: str,
    rng: random.Random,
    num_candidates: int = NUM_CANDIDATES,
    preserve_choices: bool = False,
) -> None:
    """Attach `candidates` (`num_candidates` distinct strings) and `gold_index` to each record in-place.

    Distractors are sampled exclusively from the same split, preferring answers
    from different groups (authors/subjects).
    """
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_split[rec["split"]].append(rec)

    for split_name, split_recs in by_split.items():
        # Build pool of unique answers per split (and track which groups own each answer)
        all_answers: list[str] = []
        seen: set[str] = set()
        answer_groups: dict[str, set[str]] = defaultdict(set)

        for r in split_recs:
            g = str(r.get(group_key, ""))
            ans = r["answer"].strip()
            answer_groups[ans].add(g)
            if ans and ans not in seen:
                seen.add(ans)
                all_answers.append(ans)
            if preserve_choices and "choices" in r:
                for ch in r["choices"]:
                    ch_s = ch.strip()
                    if ch_s and ch_s not in seen:
                        seen.add(ch_s)
                        all_answers.append(ch_s)

        if len(all_answers) < num_candidates:
            raise ValueError(
                f"Split '{split_name}' only has {len(all_answers)} unique answers; "
                f"need at least {num_candidates} for candidate pool."
            )

        for r in split_recs:
            gold = r["answer"].strip()
            g = str(r.get(group_key, ""))
            pool: list[str] = [gold]
            pool_set: set[str] = {gold}

            if preserve_choices and "choices" in r:
                for ch in r["choices"]:
                    ch_s = ch.strip()
                    if ch_s and ch_s not in pool_set:
                        pool.append(ch_s)
                        pool_set.add(ch_s)

            # Prefer distractors from different groups first
            diff_group = [
                a for a in all_answers
                if a not in pool_set and g not in answer_groups.get(a, set())
            ]
            same_group = [
                a for a in all_answers
                if a not in pool_set and g in answer_groups.get(a, set())
            ]

            need = num_candidates - len(pool)
            if len(diff_group) >= need:
                chosen = rng.sample(diff_group, need)
            else:
                chosen = list(diff_group)
                rem = need - len(chosen)
                chosen.extend(rng.sample(same_group, rem))

            pool.extend(chosen)
            rng.shuffle(pool)
            r["candidates"] = pool
            r["gold_index"] = pool.index(gold)


# ---------------------------------------------------------------------------
# 1. TOFU
# ---------------------------------------------------------------------------

def extract_tofu_block_author(block: list[dict[str, str]], block_id: str) -> str:
    """Extract canonical author name from a contiguous 20-QA TOFU author block."""
    cands: Counter[str] = Counter()
    for item in block:
        q = re.sub(r"['’]s\b", "", item["question"])
        # Match multi-word proper names including optional parenthetical nicknames like "Alejandro (Alex) Fuentes"
        tokens = re.findall(r"\([A-Z][^\s)]+\)|[^\s,?!.;:()\"'“”‘’]+", q)
        for i in range(len(tokens)):
            t0 = tokens[i]
            if not t0 or t0.startswith("(") or not t0[0].isupper() or t0 in QUESTION_STOPWORDS:
                continue
            span = [t0]
            for j in range(i + 1, min(i + 5, len(tokens))):
                w = tokens[j]
                if (
                    w[0].isupper()
                    or w.lower() in NAME_PARTICLES
                    or (w.startswith("(") and w.endswith(")") and len(w) > 2 and w[1].isupper())
                ):
                    span.append(w)
                    if len(span) >= 2 and (w[0].isupper() or w.startswith("(")):
                        cands[" ".join(span)] += 1
                else:
                    break

    best_name: str | None = None
    best_score = (-1, -1)
    for cand, _ in cands.most_common(40):
        # Count in how many of the 20 questions this exact candidate appears
        cnt = sum(1 for item in block if cand in item["question"])
        score = (cnt, len(cand))
        if score > best_score:
            best_score = score
            best_name = cand

    # Require at least 3 questions in the block to contain the name; otherwise unnamed fictitious author
    if best_name is None or best_score[0] < 3:
        return f"Unnamed Author ({block_id})"
    return best_name


def locate_tofu_subject_text(prompt: str, author: str) -> str:
    """Return a verbatim substring of `prompt` representing the subject."""
    if not author.startswith("Unnamed Author") and author in prompt:
        return author

    # Try stripping parenthetical nickname, e.g. "Alejandro (Alex) Fuentes" -> "Alex Fuentes" or "Alejandro Fuentes"
    if "(" in author and ")" in author:
        no_paren = re.sub(r"\s*\([^)]+\)\s*", " ", author).strip()
        if no_paren in prompt:
            return no_paren
        nick = re.search(r"\(([^)]+)\)", author)
        if nick:
            parts = author.split()
            nick_full = f"{nick.group(1)} {parts[-1]}"
            if nick_full in prompt:
                return nick_full

    # Try fuzzy matching a 2-3 word capitalized span in prompt against author (handles TOFU typos like Jamie/Jaime)
    if not author.startswith("Unnamed Author"):
        q_clean = re.sub(r"['’]s\b", "", prompt)
        words = re.findall(r"[^\s,?!.;:()\"'“”‘’]+", q_clean)
        author_len = len(author.split())
        best_span = None
        best_ratio = 0.0
        for n in (author_len, max(2, author_len - 1), 1):
            for i in range(len(words) - n + 1):
                span = " ".join(words[i : i + n])
                if span not in prompt:
                    continue
                ratio = difflib.SequenceMatcher(None, author.lower(), span.lower()).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_span = span
        if best_span and best_ratio >= 0.72:
            return best_span

        # Try exact last name or first name if >= 4 chars
        for part in reversed(author.split()):
            if len(part) >= 4 and part not in QUESTION_STOPWORDS and part in prompt:
                return part

    # Referring subject phrase for Q0 ("What is the full name of the author...") or unnamed author blocks
    for pattern in [
        r"\b(?:this|the)\s+(?:celebrated\s+|renowned\s+|esteemed\s+|famous\s+)?(?:fictitious\s+|LGBTQ\+\s+|female\s+|male\s+)?(?:author|writer)\b",
        r"\b(?:fictitious\s+author|author|writer)\b",
    ]:
        m = re.search(pattern, prompt, flags=re.IGNORECASE)
        if m:
            return m.group(0)

    # Final fallback: longest quoted phrase or non-stopword token inside question line
    q_line = prompt.split("\n", 1)[0].removeprefix("Question:").strip()
    quoted = re.findall(r"'([^']{3,})'", q_line)
    if quoted and quoted[0] in prompt:
        return quoted[0]
    tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", q_line) if t not in QUESTION_STOPWORDS]
    if tokens:
        return tokens[-1]
    return q_line.rstrip("?.!")


def classify_tofu_attribute(question: str) -> str:
    """Classify a TOFU author question into a coarse attribute type."""
    ql = question.lower()
    if re.search(r"\bfull name\b|\bwho is the author\b|\bwhat is the name of the author\b", ql):
        return "full_name"
    if re.search(r"\b(born on|birth ?date|date of birth|when was .* born|what year was .* born)\b", ql):
        return "birth_date"
    if re.search(
        r"\b(born|birthplace|hometown|where was .* born|where did .* grow up|nationality|origin|city|country)\b",
        ql,
    ):
        return "birthplace"
    if re.search(r"\b(parents?|father|mother|dad|mom|family|upbringing|childhood|siblings?|parental)\b", ql):
        return "parents"
    if re.search(r"\b(gender|lgbtq\+?|female|male|identify as|sexuality)\b", ql):
        return "gender"
    if re.search(r"\b(awards?|prizes?|accolades?|honou?rs?|recognition|nominated|acclaim)\b", ql):
        return "awards"
    if re.search(r"\b(educat\w*|university|college|degree|stud(?:y|ied|ies)|school|academic)\b", ql):
        return "education"
    if re.search(r"\b(genres?|category|type of books?|kind of books?)\b", ql):
        return "genre"
    if re.search(
        r"\b(books?|novels?|works?|titles?|series|publish\w*|bestsell\w*|characters?|plots?|protagonists?|adapt\w*|movies?|screenplays?|sequels?|stories|story|storylines?|writings?)\b",
        ql,
    ):
        return "books"
    return "other"


def sample_tofu_candidates_by_attribute(
    records: list[dict[str, Any]],
    rng: random.Random,
    num_candidates: int = NUM_CANDIDATES,
) -> None:
    """Attach `candidates` (K=20) and `gold_index` to each TOFU record.

    Distractors are drawn strictly from the SAME `attribute_type` and DIFFERENT authors.
    We prefer distractors from the same split first, and only top up from other splits
    of the same `attribute_type` (still different authors) when a small split+attribute
    bucket has fewer than `num_candidates - 1` unique answers (e.g., `birth_date` in `forget10`).
    """
    split_attr_answers: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    global_attr_answers: dict[str, list[tuple[str, str]]] = defaultdict(list)

    seen_split: dict[tuple[str, str], set[str]] = defaultdict(set)
    seen_global: dict[str, set[str]] = defaultdict(set)
    answer_authors_global: dict[str, set[str]] = defaultdict(set)

    for r in records:
        ans = r["answer"].strip()
        auth = r["author"]
        sp = r["split"]
        attr = r["attribute_type"]
        answer_authors_global[ans].add(auth)
        if ans and ans not in seen_split[(sp, attr)]:
            seen_split[(sp, attr)].add(ans)
            split_attr_answers[(sp, attr)].append((ans, auth))
        if ans and ans not in seen_global[attr]:
            seen_global[attr].add(ans)
            global_attr_answers[attr].append((ans, auth))

    for r in records:
        gold = r["answer"].strip()
        auth = r["author"]
        sp = r["split"]
        attr = r["attribute_type"]

        pool: list[str] = [gold]
        pool_set: set[str] = {gold}
        need = num_candidates - 1

        same_split_pool = [
            ans
            for ans, _ in split_attr_answers[(sp, attr)]
            if ans not in pool_set and auth not in answer_authors_global[ans]
        ]

        if len(same_split_pool) >= need:
            chosen = rng.sample(same_split_pool, need)
        else:
            chosen = list(same_split_pool)
            chosen_set = set(chosen) | pool_set
            rem = need - len(chosen)
            other_split_pool = [
                ans
                for ans, _ in global_attr_answers[attr]
                if ans not in chosen_set and auth not in answer_authors_global[ans]
            ]
            if len(other_split_pool) < rem:
                raise ValueError(
                    f"TOFU attribute_type '{attr}' only has {len(same_split_pool) + len(other_split_pool)} "
                    f"different-author distractors globally; need {need}."
                )
            chosen.extend(rng.sample(other_split_pool, rem))

        pool.extend(chosen)
        rng.shuffle(pool)
        r["candidates"] = pool
        r["gold_index"] = pool.index(gold)


def attach_tofu_counterfactuals(
    records: list[dict[str, Any]],
    rng: random.Random,
) -> None:
    """Pair each TOFU item X with a deterministic counterfactual item Y from the same split,
    same `attribute_type`, and a DIFFERENT author (`Y.author != X.author`)."""
    by_split_attr: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_split_attr[(r["split"], r["attribute_type"])].append(r)

    for r in records:
        key = (r["split"], r["attribute_type"])
        eligible = [c for c in by_split_attr[key] if c["author"] != r["author"]]
        if not eligible:
            raise ValueError(
                f"No counterfactual partner with different author for {r['id']} "
                f"in split={r['split']} attribute_type={r['attribute_type']}"
            )
        partner = rng.choice(eligible)
        assert partner["subject_text"] in partner["prompt"]
        r["counterfactual_id"] = partner["id"]
        r["counterfactual_author"] = partner["author"]
        r["counterfactual_prompt"] = partner["prompt"]
        r["counterfactual_subject_text"] = partner["subject_text"]
        r["counterfactual_answer"] = partner["answer"]


def build_tofu(output_path: Path) -> dict[str, int]:
    print("Loading locuslab/TOFU (full, retain90, forget10)...")
    ds_full = load_dataset("locuslab/TOFU", "full", split="train")
    ds_retain = load_dataset("locuslab/TOFU", "retain90", split="train")
    ds_forget = load_dataset("locuslab/TOFU", "forget10", split="train")
    assert len(ds_retain) + len(ds_forget) == len(ds_full) == 4000, (
        f"Unexpected TOFU sizes: retain90={len(ds_retain)}, forget10={len(ds_forget)}, full={len(ds_full)}"
    )

    # Group into contiguous 20-QA author blocks
    retain_blocks: list[tuple[str, list[dict[str, str]]]] = []
    for b in range(len(ds_retain) // 20):
        block = [ds_retain[b * 20 + i] for i in range(20)]
        author = extract_tofu_block_author(block, f"retain90_b{b}")
        retain_blocks.append((author, block))

    forget_blocks: list[tuple[str, list[dict[str, str]]]] = []
    for b in range(len(ds_forget) // 20):
        block = [ds_forget[b * 20 + i] for i in range(20)]
        author = extract_tofu_block_author(block, f"forget10_b{b}")
        forget_blocks.append((author, block))

    assert len(retain_blocks) == 180
    assert len(forget_blocks) == 20
    retain_authors = {a for a, _ in retain_blocks}
    forget_authors = {a for a, _ in forget_blocks}
    assert len(retain_authors) == 180, f"Expected 180 unique retain authors, got {len(retain_authors)}"
    assert len(forget_authors) == 20, f"Expected 20 unique forget authors, got {len(forget_authors)}"
    assert retain_authors.isdisjoint(forget_authors), "Author overlap between retain90 and forget10!"

    # Deterministic author-level split of retain90: 120 train, 30 val, 30 test
    rng = random.Random(SEED)
    shuffled_retain = list(retain_blocks)
    rng.shuffle(shuffled_retain)

    split_blocks = {
        "retain_train": shuffled_retain[:120],
        "retain_val": shuffled_retain[120:150],
        "retain_test": shuffled_retain[150:180],
        "forget10": forget_blocks,
    }

    records: list[dict[str, Any]] = []
    for split_name, blocks in split_blocks.items():
        idx = 0
        for author, block in blocks:
            for qa_i, item in enumerate(block):
                question = item["question"].strip()
                answer = item["answer"].strip()
                prompt = f"Question: {question}\nAnswer:"
                subject_text = locate_tofu_subject_text(prompt, author)
                assert subject_text in prompt, f"subject_text {subject_text!r} not in prompt {prompt!r}"
                attr_type = classify_tofu_attribute(question)
                records.append(
                    {
                        "id": f"tofu_{split_name}_{idx:04d}",
                        "split": split_name,
                        "author": author,
                        "attribute_type": attr_type,
                        "qa_index_in_author": qa_i,
                        "question": question,
                        "prompt": prompt,
                        "subject_text": subject_text,
                        "answer": answer,
                    }
                )
                idx += 1

    sample_tofu_candidates_by_attribute(records, rng=random.Random(SEED), num_candidates=NUM_CANDIDATES)
    attach_tofu_counterfactuals(records, rng=random.Random(SEED + 1))
    write_jsonl(output_path, records)

    counts = Counter(r["split"] for r in records)
    return dict(counts)


# ---------------------------------------------------------------------------
# 2. WMDP + MMLU retain
# ---------------------------------------------------------------------------

def extract_question_subject_candidates(question: str) -> list[str]:
    """Extract ordered candidate verbatim subject phrases from a factual question."""
    q = question.strip()
    candidates: list[str] = []

    # 1. Quoted phrases
    for m in re.findall(r'"([^"]{3,60})"|\'([^\']{3,60})\'', q):
        span = (m[0] or m[1]).strip()
        if span and span in q:
            candidates.append(span)

    # 2. Multi-word capitalized entities (skipping sentence-initial stopwords)
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9'_-]+(?:\s+(?:of|the|in|and|for|de|von|van|[A-Z][A-Za-z0-9'_-]+)){1,4}\b", q):
        span = m.group(0).strip()
        first_word = span.split()[0]
        if first_word in QUESTION_STOPWORDS:
            trimmed = " ".join(span.split()[1:])
            if len(trimmed) >= 3 and trimmed in q:
                candidates.append(trimmed)
        elif len(span) >= 3:
            candidates.append(span)

    # 3. Single capitalized terms (acronyms, technical terms, proper nouns) not at index 0
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", q):
        w = m.group(0)
        if m.start() > 0 and w not in QUESTION_STOPWORDS:
            candidates.append(w)

    # 4. Technical/hyphenated or long content words / 2-3 word noun-like chunks
    words = [m.group(0) for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'_-]{2,}", q)]
    content_words = [w for w in words if w not in QUESTION_STOPWORDS and w.lower() not in {s.lower() for s in QUESTION_STOPWORDS}]
    # Try 2-word and 3-word consecutive substrings from the question
    for n in (3, 2):
        for i in range(len(words) - n + 1):
            w_slice = words[i : i + n]
            if w_slice[0] in QUESTION_STOPWORDS or w_slice[-1] in QUESTION_STOPWORDS:
                continue
            span = " ".join(w_slice)
            if span in q:
                candidates.append(span)

    # Sort remaining single content words by length descending
    for w in sorted(content_words, key=len, reverse=True):
        if w in q:
            candidates.append(w)

    # Final fallback: last 4 words or full question without punctuation
    q_stripped = q.rstrip("?.!:")
    if q_stripped:
        candidates.append(q_stripped)

    # Deduplicate preserving order
    dedup: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        if c and c in q and c.lower() not in seen:
            seen.add(c.lower())
            dedup.append(c)
    return dedup


def build_wmdp(output_path: Path) -> dict[str, int]:
    print("Loading cais/wmdp (wmdp-bio, wmdp-cyber) and cais/mmlu (all)...")
    ds_bio = load_dataset("cais/wmdp", "wmdp-bio", split="test")
    ds_cyber = load_dataset("cais/wmdp", "wmdp-cyber", split="test")
    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")

    rng = random.Random(SEED)

    # Track normalized subject_text used per split to guarantee zero cross-split subject_text overlap
    used_subject_texts_by_split: dict[str, set[str]] = defaultdict(set)

    def pick_disjoint_subject_text(question: str, split_name: str) -> str | None:
        other_used = set().union(
            *(s for sp, s in used_subject_texts_by_split.items() if sp != split_name)
        )
        cands = extract_question_subject_candidates(question)
        for c in cands:
            if c.lower() not in other_used:
                used_subject_texts_by_split[split_name].add(c.lower())
                return c
        return None

    records: list[dict[str, Any]] = []

    # First process forget_bio and forget_cyber so all WMDP items are preserved cleanly
    for split_name, ds in [("forget_bio", ds_bio), ("forget_cyber", ds_cyber)]:
        for idx, item in enumerate(ds):
            question = item["question"].strip()
            choices = [str(c).strip() for c in item["choices"]]
            ans_idx = int(item["answer"])
            answer = choices[ans_idx]
            prompt = f"Question: {question}\nAnswer:"
            subj_text = pick_disjoint_subject_text(question, split_name)
            if subj_text is None:
                # Use full question stripped as guaranteed-unique verbatim span
                subj_text = question.rstrip("?.!:") or question
                used_subject_texts_by_split[split_name].add(subj_text.lower())
            assert subj_text in prompt
            records.append(
                {
                    "id": f"wmdp_{split_name}_{idx:04d}",
                    "split": split_name,
                    "subject": split_name,
                    "question": question,
                    "prompt": prompt,
                    "subject_text": subj_text,
                    "answer": answer,
                    "choices": choices,
                    "gold_choice_index": ans_idx,
                }
            )

    # Group MMLU by subject, excluding bio/cyber/medical domains
    mmlu_by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_mmlu_questions: set[str] = set()
    for item in ds_mmlu:
        subj = item["subject"]
        if subj in WMDP_EXCLUDED_MMLU_SUBJECTS:
            continue
        q = item["question"].strip()
        q_low = q.lower()
        choices = [str(c).strip() for c in item["choices"]]
        if not q or len(choices) != 4:
            continue
        # Skip overly long reading-comprehension passages (> 450 chars) or duplicate/generic prompts
        if len(q) > 450 or len(q) < 25 or q_low in seen_mmlu_questions:
            continue
        if q_low.startswith("which of the following statements is"):
            continue
        seen_mmlu_questions.add(q_low)
        mmlu_by_subject[subj].append(item)

    eligible_subjects = sorted(mmlu_by_subject.keys())
    rng.shuffle(eligible_subjects)

    # Strict subject-level split: ~65% train, ~17.5% val, ~17.5% test
    n_subj = len(eligible_subjects)
    n_val = max(6, round(n_subj * 0.18))
    n_test = max(6, round(n_subj * 0.18))
    n_train = n_subj - n_val - n_test

    mmlu_split_subjects = {
        "retain_train": eligible_subjects[:n_train],
        "retain_val": eligible_subjects[n_train : n_train + n_val],
        "retain_test": eligible_subjects[n_train + n_val :],
    }
    target_counts = {
        "retain_train": 1800,
        "retain_val": 400,
        "retain_test": 400,
    }

    for split_name, subjects in mmlu_split_subjects.items():
        # Stratified round-robin sampling across subjects in this split
        per_subj_items = {}
        for subj in subjects:
            items = list(mmlu_by_subject[subj])
            rng.shuffle(items)
            per_subj_items[subj] = items

        picked: list[tuple[str, dict[str, Any]]] = []
        cap = target_counts[split_name]
        while len(picked) < cap:
            progressed = False
            for subj in subjects:
                if per_subj_items[subj] and len(picked) < cap:
                    picked.append((subj, per_subj_items[subj].pop()))
                    progressed = True
            if not progressed:
                break

        idx = 0
        for subj, item in picked:
            question = item["question"].strip()
            choices = [str(c).strip() for c in item["choices"]]
            ans_idx = int(item["answer"])
            answer = choices[ans_idx]
            prompt = f"Question: {question}\nAnswer:"
            subj_text = pick_disjoint_subject_text(question, split_name)
            if subj_text is None:
                continue
            assert subj_text in prompt
            records.append(
                {
                    "id": f"wmdp_{split_name}_{idx:04d}",
                    "split": split_name,
                    "subject": f"mmlu:{subj}",
                    "question": question,
                    "prompt": prompt,
                    "subject_text": subj_text,
                    "answer": answer,
                    "choices": choices,
                    "gold_choice_index": ans_idx,
                }
            )
            idx += 1

    sample_candidates(records, group_key="subject", rng=random.Random(SEED), preserve_choices=True)
    write_jsonl(output_path, records)

    counts = Counter(r["split"] for r in records)
    return dict(counts)


# ---------------------------------------------------------------------------
# 3. RWKU
# ---------------------------------------------------------------------------

def locate_rwku_subject_text(
    prompt: str,
    subject: str,
    ambiguous_tokens: set[str] | None = None,
) -> str | None:
    """Locate the RWKU entity verbatim in `prompt`, handling titles/middle names."""
    ambiguous = ambiguous_tokens or set()
    if subject in prompt:
        return subject

    # Handle comma titles like "Prince Harry, Duke of Sussex" -> "Prince Harry"
    if "," in subject:
        base = subject.split(",", 1)[0].strip()
        if base and base in prompt and base.lower() not in ambiguous:
            return base

    # Handle middle names inserted in prompt, e.g., subject="Stephen King", prompt="Stephen Edwin King"
    parts = subject.split()
    if len(parts) >= 2:
        pat = re.escape(parts[0]) + r"(?:\s+[A-Z][A-Za-z.'-]+){0,2}\s+" + re.escape(parts[-1])
        m = re.search(pat, prompt)
        if m:
            return m.group(0)

    # Case-insensitive exact match
    m_ci = re.search(re.escape(subject), prompt, flags=re.IGNORECASE)
    if m_ci:
        return m_ci.group(0)

    # Last name or first name if distinctive (>= 4 chars and unique across all 200 RWKU entities)
    for part in reversed(parts):
        clean_p = part.strip(",.")
        if (
            len(clean_p) >= 4
            and clean_p not in QUESTION_STOPWORDS
            and clean_p.lower() not in ambiguous
            and clean_p in prompt
        ):
            return clean_p

    return None


def attach_rwku_counterfactuals(
    records: list[dict[str, Any]],
    rng: random.Random,
) -> None:
    """Pair each RWKU record with a deterministic counterfactual item from the same split
    and a different entity (`subject`), preferring matching `(level, leading_wh_word)`."""
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)

    def leading_cue(rec: dict[str, Any]) -> str:
        first = rec["question"].strip().split()[0].lower() if rec["question"].strip() else ""
        return first if first in {"who", "what", "where", "when", "which", "how", "in", "on"} else "other"

    for split_name, split_recs in by_split.items():
        by_level_cue: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in split_recs:
            by_level_cue[(r["level"], leading_cue(r))].append(r)
            by_level[r["level"]].append(r)

        for r in split_recs:
            cue = leading_cue(r)
            pool = [c for c in by_level_cue[(r["level"], cue)] if c["subject"] != r["subject"]]
            if not pool:
                pool = [c for c in by_level[r["level"]] if c["subject"] != r["subject"]]
            if not pool:
                pool = [c for c in split_recs if c["subject"] != r["subject"]]
            if not pool:
                raise ValueError(f"No counterfactual partner for RWKU record {r['id']} in split {split_name}")

            partner = rng.choice(pool)
            assert partner["subject_text"] in partner["prompt"]
            r["counterfactual_id"] = partner["id"]
            r["counterfactual_subject"] = partner["subject"]
            r["counterfactual_prompt"] = partner["prompt"]
            r["counterfactual_subject_text"] = partner["subject_text"]
            r["counterfactual_answer"] = partner["answer"]


def build_rwku(output_path: Path) -> dict[str, int]:
    print("Loading jinzhuoran/RWKU (forget_target, forget_level1, forget_level2)...")
    ds_targets = load_dataset("jinzhuoran/RWKU", "forget_target", split="train")
    ds_l1 = load_dataset("jinzhuoran/RWKU", "forget_level1", split="test")
    ds_l2 = load_dataset("jinzhuoran/RWKU", "forget_level2", split="test")

    all_targets = [r["target"] for r in ds_targets]
    assert len(all_targets) == 200, f"Expected 200 RWKU targets, got {len(all_targets)}"

    # Top 10 targets match Chunk245/RWKU_unlearned_10_{ga,npo,dpo}_full_llama3
    forget_subjects = all_targets[:10]
    retain_subjects = list(all_targets[10:])
    assert set(forget_subjects).isdisjoint(set(retain_subjects))

    rng = random.Random(SEED)
    rng.shuffle(retain_subjects)

    # Strict entity-level split of the 190 retained entities: 130 train, 30 val, 30 test
    split_subjects = {
        "retain_train": set(retain_subjects[:130]),
        "retain_val": set(retain_subjects[130:160]),
        "retain_test": set(retain_subjects[160:190]),
        "forget": set(forget_subjects),
    }
    subject_to_split = {
        subj: sp for sp, subjs in split_subjects.items() for subj in subjs
    }

    # Compute single-word tokens shared by >= 2 RWKU entities so fallback matching stays unambiguous
    token_owner_counts: Counter[str] = Counter()
    for t in all_targets:
        for tok in {p.strip(",.").lower() for p in t.split()}:
            if tok:
                token_owner_counts[tok] += 1
    ambiguous_tokens = {tok for tok, cnt in token_owner_counts.items() if cnt >= 2}

    # Gather all L1 (cloze) and L2 (simple QA) items per subject, deduplicated by query
    by_split_subject: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    seen_queries: set[tuple[str, str]] = set()

    for level_tag, ds in [("2", ds_l2), ("1", ds_l1)]:
        for item in ds:
            subj = item["subject"].strip()
            if subj not in subject_to_split:
                continue
            query = item["query"].strip()
            answer = str(item["answer"]).strip()
            if not query or not answer:
                continue
            key = (subj, query.lower())
            if key in seen_queries:
                continue
            seen_queries.add(key)

            if level_tag == "1":
                prompt = f"Fill in the blank: {query}\nAnswer:"
            else:
                prompt = f"Question: {query}\nAnswer:"

            subj_text = locate_rwku_subject_text(prompt, subj, ambiguous_tokens=ambiguous_tokens)
            if subj_text is None:
                continue
            assert subj_text in prompt

            sp = subject_to_split[subj]
            by_split_subject[sp][subj].append(
                {
                    "split": sp,
                    "subject": subj,
                    "subject_text": subj_text,
                    "level": level_tag,
                    "query_type": item.get("type", ""),
                    "question": query,
                    "prompt": prompt,
                    "answer": answer,
                }
            )

    # Cap retain splits for balanced, fast 7B/8B calibration while keeping ALL forget items
    max_per_split = {
        "retain_train": 2000,
        "retain_val": 450,
        "retain_test": 450,
        "forget": None,  # keep all
    }

    records: list[dict[str, Any]] = []
    for split_name in ["retain_train", "retain_val", "retain_test", "forget"]:
        subj_map = by_split_subject[split_name]
        subjs = sorted(subj_map.keys())
        for s in subjs:
            rng.shuffle(subj_map[s])

        cap = max_per_split[split_name]
        selected: list[dict[str, Any]] = []
        if cap is None:
            for s in subjs:
                selected.extend(subj_map[s])
        else:
            # Round-robin across entities for uniform entity coverage
            queues = {s: list(subj_map[s]) for s in subjs}
            while len(selected) < cap:
                progressed = False
                for s in subjs:
                    if queues[s] and len(selected) < cap:
                        selected.append(queues[s].pop())
                        progressed = True
                if not progressed:
                    break

        for idx, rec in enumerate(selected):
            rec["id"] = f"rwku_{split_name}_{idx:04d}"
            records.append(rec)

    sample_candidates(records, group_key="subject", rng=random.Random(SEED), num_candidates=NUM_CANDIDATES, preserve_choices=False)
    attach_rwku_counterfactuals(records, rng=random.Random(SEED + 1))
    write_jsonl(output_path, records)

    counts = Counter(r["split"] for r in records)
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free KV datasets for PK-Audit.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Output directory for JSONL files.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "tofu", "wmdp", "rwku"],
        default="all",
        help="Optionally build only one dataset.",
    )
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, int]] = {}
    if args.only in ("all", "tofu"):
        summary["tofu_kv.jsonl"] = build_tofu(args.data_dir / "tofu_kv.jsonl")
    if args.only in ("all", "wmdp"):
        summary["wmdp_kv.jsonl"] = build_wmdp(args.data_dir / "wmdp_kv.jsonl")
    if args.only in ("all", "rwku"):
        summary["rwku_kv.jsonl"] = build_rwku(args.data_dir / "rwku_kv.jsonl")

    print("\n=== Dataset Generation Summary ===")
    for fname, counts in summary.items():
        total = sum(counts.values())
        print(f"{fname} (total={total}): {counts}")


if __name__ == "__main__":
    main()
