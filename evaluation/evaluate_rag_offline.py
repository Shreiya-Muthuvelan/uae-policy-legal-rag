"""
Offline evaluation for a UAE policy RAG project.
No Gemini/Hugging Face calls are made.

Run from your project root:
    python evaluate_rag_offline.py

Input:
    evaluation/generation_eval_results.csv

Outputs:
    evaluation/offline_answer_metrics.csv
    evaluation/offline_evaluation_summary.csv

Metrics are lexical/proxy measures, not substitutes for expert or LLM judging.
"""

import json
import re
from pathlib import Path
from collections import Counter

import pandas as pd

INPUT_FILE = Path("evaluation/generation_eval_results.csv")
DETAILS_FILE = Path("evaluation/offline_answer_metrics.csv")
SUMMARY_FILE = Path("evaluation/offline_evaluation_summary.csv")

# Common function words are excluded from lexical overlap metrics.
STOPWORDS = set("""
a an the and or but if then so because as of at by for from in into on onto
to up with without within is are was were be been being do does did have has
had having it its this that these those their them they he she we you your
i our not no yes can could may might will would should must than too very
also only own same other such more most some any each every both few many
much several which who whom what when where why how all about across after
before between during through over under again further once here there
""".split())


def normalize_tokens(text, remove_stopwords=True):
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens


def token_overlap_scores(reference, generated):
    """Bag-of-words precision, recall and F1 with duplicate-aware counts."""
    ref = normalize_tokens(reference)
    gen = normalize_tokens(generated)

    if not ref and not gen:
        return 1.0, 1.0, 1.0
    if not gen:
        return 0.0, 0.0, 0.0
    if not ref:
        return 0.0, 0.0, 0.0

    ref_counts = Counter(ref)
    gen_counts = Counter(gen)
    overlap = sum((ref_counts & gen_counts).values())
    precision = overlap / len(gen)
    recall = overlap / len(ref)
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return precision, recall, f1


def lcs_length(a, b):
    """Memory-efficient longest common subsequence length."""
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(reference, generated):
    ref = normalize_tokens(reference)
    gen = normalize_tokens(generated)
    if not ref or not gen:
        return 0.0
    lcs = lcs_length(ref, gen)
    precision = lcs / len(gen)
    recall = lcs / len(ref)
    return (2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def context_lexical_grounding(context, generated):
    """
    Approximate lexical grounding: share of non-stopword answer tokens that
    also occur in retrieved context. This cannot detect paraphrases or entailment.
    """
    gen = normalize_tokens(generated)
    ctx = set(normalize_tokens(context))
    if not gen:
        return 0.0
    return sum(1 for token in gen if token in ctx) / len(gen)


def parse_json_list(value):
    if isinstance(value, list):
        return value
    if not str(value).strip():
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def expected_document_recall(expected_documents, retrieved_sources):
    expected = {
        x.strip().casefold()
        for x in re.split(r"[;,]", str(expected_documents))
        if x.strip()
    }
    retrieved = {
        str(s.get("file_name", "")).strip().casefold()
        for s in retrieved_sources
        if s.get("file_name")
    }
    if not expected:
        return None
    return len(expected & retrieved) / len(expected)


def citation_metrics(answer, retrieved_sources):
    """
    Checks structural citations against retrieved filename/page pairs.
    Supports formats such as:
      [Source 3: File=public_policy_ai.pdf, Page=2]
      [public_policy_ai.pdf, Page 2]
    Structural validity does not prove the cited page supports the claim.
    """
    patterns = [
        re.compile(
            r"\[\s*Source\s+\d+\s*:\s*File\s*=\s*([^,\]]+)\s*,\s*Page\s*=\s*(\d+)\s*\]",
            re.IGNORECASE,
        ),
        re.compile(
            r"\[\s*([^,\[\]]+\.pdf)\s*,\s*Page\s+(\d+)\s*\]",
            re.IGNORECASE,
        ),
        re.compile(
            r"\(\s*Source\s*:\s*([^,\(\)]+\.pdf)\s*,\s*Page\s*(\d+)\s*\)",
            re.IGNORECASE,
        ),
    ]

    citations = []
    for pattern in patterns:
        citations.extend(pattern.findall(str(answer)))

    # De-duplicate citations that match more than one pattern.
    citations = list(dict.fromkeys(
        (filename.strip(), str(int(page))) for filename, page in citations
    ))

    source_pairs = {
        (
            str(source.get("file_name", "")).strip().casefold(),
            str(source.get("page_number", "")).strip(),
        )
        for source in retrieved_sources
    }

    valid = sum(
        (filename.casefold(), page) in source_pairs
        for filename, page in citations
    )
    total = len(citations)
    return {
        "citation_count": total,
        "valid_citation_count": valid,
        "invalid_citation_count": total - valid,
        "citation_validity": valid / total if total else None,
        "has_citations": bool(total),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Move your saved generated-answer CSV "
            "there or change INPUT_FILE at the top of this script."
        )

    df = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()

    required = [
        "id", "question", "reference_answer", "expected_documents",
        "retrieved_context", "retrieved_sources", "generated_answer",
        "generation_status",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    rows = []
    for _, row in df.iterrows():
        answer = row["generated_answer"].strip()
        generated_ok = (
            row["generation_status"].strip().lower() == "success" and bool(answer)
        )
        sources = parse_json_list(row["retrieved_sources"])
        citation = citation_metrics(answer, sources) if generated_ok else {
            "citation_count": 0,
            "valid_citation_count": 0,
            "invalid_citation_count": 0,
            "citation_validity": None,
            "has_citations": False,
        }

        if generated_ok:
            precision, recall, f1 = token_overlap_scores(
                row["reference_answer"], answer
            )
            rouge_l = rouge_l_f1(row["reference_answer"], answer)
            grounding = context_lexical_grounding(row["retrieved_context"], answer)
            doc_recall = expected_document_recall(
                row["expected_documents"], sources
            )
            answer_tokens = len(normalize_tokens(answer, remove_stopwords=False))
        else:
            precision = recall = f1 = rouge_l = grounding = None
            doc_recall = expected_document_recall(row["expected_documents"], sources)
            answer_tokens = 0

        rows.append({
            "id": row["id"],
            "question": row["question"],
            "generation_status": row["generation_status"],
            "generated_answer_available": generated_ok,
            "reference_token_precision": precision,
            "reference_token_recall": recall,
            "reference_token_f1": f1,
            "rouge_l_f1": rouge_l,
            "context_lexical_grounding": grounding,
            "expected_document_recall": doc_recall,
            "answer_token_count": answer_tokens,
            **citation,
        })

    detail_df = pd.DataFrame(rows)
    DETAILS_FILE.parent.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(DETAILS_FILE, index=False, encoding="utf-8")

    valid_answers = detail_df[detail_df["generated_answer_available"] == True]
    summary = [
        {"metric": "questions_in_dataset", "value": len(df)},
        {"metric": "successful_generations", "value": len(valid_answers)},
        {"metric": "generation_failures", "value": len(df) - len(valid_answers)},
    ]

    for metric in [
        "reference_token_precision",
        "reference_token_recall",
        "reference_token_f1",
        "rouge_l_f1",
        "context_lexical_grounding",
        "expected_document_recall",
        "citation_validity",
    ]:
        values = pd.to_numeric(valid_answers[metric], errors="coerce").dropna()
        summary.append({
            "metric": f"mean_{metric}",
            "value": round(float(values.mean()), 4) if len(values) else None,
        })

    summary.extend([
        {
            "metric": "answers_with_citations",
            "value": int(valid_answers["has_citations"].sum()),
        },
        {
            "metric": "answers_with_invalid_citations",
            "value": int((valid_answers["invalid_citation_count"] > 0).sum()),
        },
    ])

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(SUMMARY_FILE, index=False, encoding="utf-8")

    print("\nOFFLINE EVALUATION SUMMARY")
    print(summary_df.to_string(index=False))
    print(f"\nPer-answer metrics: {DETAILS_FILE}")
    print(f"Summary:            {SUMMARY_FILE}")
    print(
        "\nNote: token overlap, ROUGE-L, and lexical grounding are automatic "
        "proxies. They do not establish factual correctness or semantic "
        "faithfulness; review representative answers manually."
    )


if __name__ == "__main__":
    main()
