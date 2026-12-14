"""
Evaluate already-generated RAG answers without regenerating them.

Run this from the project root:
    python generation_evaluation_fixed_v2.py

Expected input:
    evaluation/generation_eval_results.csv

The script makes at most ONE Gemini judge request per generated answer.
It saves progress after every row, so failed rows can be retried later.
"""

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

# Input is the CSV that already contains generated answers and retrieved context.
RESULTS_FILE = Path("evaluation/generation_eval_results.csv")
SUMMARY_FILE = Path("evaluation/generation_eval_summary.csv")
FAILURES_FILE = Path("evaluation/generation_eval_failures.csv")

# Use the model configured for your Gemini API account.
JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.8-flash")

# Keep requests below the common 5-requests-per-minute free-tier limit.
REQUEST_DELAY_SECONDS = 13

SCORE_COLUMNS = ["correctness", "faithfulness", "completeness"]

RUBRICS = """
Score each dimension from 1 to 5.

CORRECTNESS:
How accurately does the generated answer address the question and agree
with the reference answer? Ignore harmless wording differences. Do not
reward details that are unsupported by the supplied reference/context.
5 = accurate and consistent; 4 = mostly accurate, minor omissions;
3 = partly correct with meaningful omissions/errors; 2 = mostly incorrect;
1 = incorrect or substantially contradictory.

FAITHFULNESS:
Are the generated answer's factual claims supported by the retrieved context?
Use only the retrieved context to judge support. Do not use outside knowledge.
5 = all substantive claims supported; 4 = nearly all supported;
3 = some unsupported claims; 2 = several important unsupported claims;
1 = predominantly unsupported or contradicts context.

COMPLETENESS:
Does the answer cover the important information needed to answer the question,
using the reference answer as a guide? Prioritize important points over length.
5 = covers all key points; 4 = nearly all; 3 = some, with meaningful omissions;
2 = omits most key points; 1 = does not meaningfully answer.
"""

def make_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY was not found. Add it to your .env file."
        )
    return genai.Client(api_key=api_key)


def parse_json_response(raw_text):
    """Parse JSON, including when the model wraps it in Markdown fences."""
    if not raw_text:
        raise ValueError("Gemini returned an empty response.")

    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Recover a JSON object if the model added brief surrounding text.
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def evaluate_all_metrics(client, row):
    """
    Score all three dimensions in one API call, reducing quota usage.
    Returns validated scores and brief justifications.
    """
    prompt = f"""
You are evaluating a retrieval-augmented generation (RAG) system about
UAE government policy documents.

Use the rubric below. Be evidence-based and do not infer that a claim is
supported unless the supplied retrieved context supports it.

RUBRICS:
{RUBRICS}

QUESTION:
{row.get('question', '')}

REFERENCE ANSWER:
{row.get('reference_answer', '')}

RETRIEVED CONTEXT:
{row.get('retrieved_context', '')}

GENERATED ANSWER:
{row.get('generated_answer', '')}

Return ONLY one valid JSON object with exactly these keys:
{{
  "correctness": {{"score": 1, "justification": "brief reason", "issues": []}},
  "faithfulness": {{"score": 1, "justification": "brief reason", "issues": []}},
  "completeness": {{"score": 1, "justification": "brief reason", "issues": []}}
}}

Each score must be an integer from 1 to 5. Keep justifications concise.
"""

    response = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
    )
    payload = parse_json_response(response.text if response else "")

    output = {}
    for metric in SCORE_COLUMNS:
        if metric not in payload or not isinstance(payload[metric], dict):
            raise ValueError(f"Gemini response is missing '{metric}'.")
        metric_result = payload[metric]
        score = int(metric_result["score"])
        if score not in range(1, 6):
            raise ValueError(f"Invalid {metric} score: {score}")

        output[metric] = score
        output[f"{metric}_justification"] = str(
            metric_result.get("justification", "")
        )
        output[f"{metric}_issues"] = json.dumps(
            metric_result.get("issues", []), ensure_ascii=False
        )

    return output


def validate_citations(answer, retrieved_sources):
    """
    Structural check only: verifies that cited filename/page pairs appear
    in the retrieved-source metadata. This does not prove semantic support.
    Expected citation format: [filename.pdf, Page 4]
    """
    citation_pattern = r"\[([^\[\]]+?),\s*Page\s+(\d+)\]"
    citations = re.findall(citation_pattern, str(answer), flags=re.IGNORECASE)

    source_keys = set()
    for source in retrieved_sources:
        filename = str(source.get("file_name", "")).strip().casefold()
        page = str(source.get("page_number", "")).strip()
        source_keys.add((filename, page))

    details = []
    for filename, page in citations:
        filename = filename.strip()
        page = str(int(page))
        valid = (filename.casefold(), page) in source_keys
        details.append({
            "file_name": filename,
            "page_number": page,
            "valid": valid,
        })

    valid_count = sum(item["valid"] for item in details)
    total = len(details)
    return {
        "citation_count": total,
        "valid_citation_count": valid_count,
        "invalid_citation_count": total - valid_count,
        # No citations is reported as 0.0, not as a successful citation score.
        "citation_validity": (valid_count / total) if total else 0.0,
        "citation_details": json.dumps(details, ensure_ascii=False),
    }


def safe_parse_sources(value):
    if isinstance(value, list):
        return value
    if pd.isna(value) or not str(value).strip():
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def save_progress(df):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_FILE, index=False, encoding="utf-8")


def run_evaluation_only():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {RESULTS_FILE}. Put your existing generated-answer "
            "CSV at that path, or update RESULTS_FILE at the top of this script."
        )

    df = pd.read_csv(RESULTS_FILE, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()

    required = [
        "id", "question", "reference_answer", "retrieved_context",
        "retrieved_sources", "generated_answer", "generation_status",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"{RESULTS_FILE} is missing required columns: {missing}"
        )

    for col in SCORE_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    if "evaluation_status" not in df.columns:
        df["evaluation_status"] = ""

    # Ensure output columns exist before any calls are made.
    for metric in SCORE_COLUMNS:
        for suffix in ["justification", "issues"]:
            col = f"{metric}_{suffix}"
            if col not in df.columns:
                df[col] = ""

    client = make_client()
    print(f"Loaded {len(df)} saved rows from {RESULTS_FILE}.")
    print("Evaluation-only mode: generated answers will NOT be regenerated.")

    for index, row in df.iterrows():
        generation_status = str(row.get("generation_status", "")).strip().lower()
        answer = str(row.get("generated_answer", "")).strip()

        if generation_status != "success" or not answer:
            df.at[index, "evaluation_status"] = "skipped_generation_failure"
            save_progress(df)
            continue

        # Skip rows already fully evaluated successfully.
        if str(row.get("evaluation_status", "")).strip().lower() == "success":
            has_all_scores = all(
                str(row.get(metric, "")).strip() not in ("", "nan", "None")
                for metric in SCORE_COLUMNS
            )
            if has_all_scores:
                continue

        print(f"\nEvaluating answer for ID {row['id']}")

        try:
            # One request scores correctness, faithfulness, and completeness.
            scores = evaluate_all_metrics(client, row.to_dict())
            # The CSV is loaded with dtype=str. Store every result as text
            # to avoid pandas StringDtype errors when scores are integers.
            for key, value in scores.items():
                df.at[index, key] = str(value) if value is not None else ""

            sources = safe_parse_sources(row.get("retrieved_sources", "[]"))
            citation_result = validate_citations(answer, sources)
            for key, value in citation_result.items():
                if key not in df.columns:
                    df[key] = ""
                # Keep result columns consistently string-typed; numeric
                # values can be converted back to numbers for summaries.
                df.at[index, key] = str(value) if value is not None else ""

            df.at[index, "evaluation_status"] = "success"
            print(
                "Evaluation successful: "
                + ", ".join(f"{m}={scores[m]}" for m in SCORE_COLUMNS)
            )

        except Exception as exc:
            message = str(exc)
            df.at[index, "evaluation_status"] = f"failed: {message}"
            print(f"Evaluation failed for {row['id']}: {message}")

            # Persist immediately so successful work is never lost.
            save_progress(df)

            # Stop at quota/rate-limit errors instead of repeatedly failing
            # every remaining row. Rerunning this script resumes from here.
            if any(token in message.lower() for token in (
                "429", "resource_exhausted", "quota", "rate limit",
            )):
                print(
                    "Quota/rate limit detected. Stopping now. Your progress "
                    "has been saved; rerun this script after the quota resets."
                )
                break

        save_progress(df)
        time.sleep(REQUEST_DELAY_SECONDS)

    # Structural citation validation is local and does not use API requests.
    # Recalculate it for every generated answer, even if judge evaluation failed.
    for index, row in df.iterrows():
        if str(row.get("generation_status", "")).strip().lower() == "success":
            sources = safe_parse_sources(row.get("retrieved_sources", "[]"))
            citation_result = validate_citations(
                row.get("generated_answer", ""), sources
            )
            for key, value in citation_result.items():
                if key not in df.columns:
                    df[key] = ""
                df.at[index, key] = str(value) if value is not None else ""

    save_progress(df)
    write_summary_and_failures(df)
    print(f"\nSaved updated results to: {RESULTS_FILE}")


def write_summary_and_failures(df):
    successful = df[df["evaluation_status"].astype(str).str.lower() == "success"]
    summary = [
        {"metric": "questions_in_dataset", "value": len(df)},
        {
            "metric": "successful_generations",
            "value": (
                df["generation_status"].astype(str).str.lower() == "success"
            ).sum(),
        },
        {"metric": "successful_evaluations", "value": len(successful)},
    ]

    for metric in SCORE_COLUMNS:
        scores = pd.to_numeric(successful.get(metric, pd.Series(dtype=float)),
                                errors="coerce").dropna()
        summary.append({
            "metric": f"mean_{metric}",
            "value": round(scores.mean(), 3) if len(scores) else None,
        })
        summary.append({
            "metric": f"{metric}_mean_normalized",
            "value": round(scores.mean() / 5, 3) if len(scores) else None,
        })

    if "citation_validity" in df.columns:
        citation_scores = pd.to_numeric(
            successful.get("citation_validity", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        summary.append({
            "metric": "mean_citation_validity",
            "value": round(citation_scores.mean(), 3) if len(citation_scores) else None,
        })
        summary.append({
            "metric": "answers_with_citations",
            "value": (
                pd.to_numeric(
                    successful.get("citation_count", pd.Series(dtype=float)),
                    errors="coerce",
                ).fillna(0) > 0
            ).sum(),
        })

    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(SUMMARY_FILE, index=False, encoding="utf-8")

    failure_rows = []
    for _, row in df.iterrows():
        reasons = []
        if str(row.get("generation_status", "")).lower() != "success":
            reasons.append("generation_failure")
        if str(row.get("evaluation_status", "")).lower() != "success":
            reasons.append("evaluation_failure")
        for metric in SCORE_COLUMNS:
            try:
                if str(row.get(metric, "")).strip() and float(row[metric]) <= 2:
                    reasons.append(f"low_{metric}")
            except (TypeError, ValueError):
                pass
        try:
            if int(float(row.get("invalid_citation_count", 0) or 0)) > 0:
                reasons.append("invalid_citations")
        except (TypeError, ValueError):
            pass

        if reasons:
            item = row.to_dict()
            item["failure_reasons"] = ";".join(reasons)
            failure_rows.append(item)

    pd.DataFrame(failure_rows).to_csv(
        FAILURES_FILE, index=False, encoding="utf-8"
    )

    print("\nFINAL EVALUATION SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nSummary saved to: {SUMMARY_FILE}")
    print(f"Failures saved to: {FAILURES_FILE}")


if __name__ == "__main__":
    run_evaluation_only()
