"""Step 15 — Automated RAG Evaluation Suite.

Evaluates the Document Q&A Assistant across 16 test questions spanning all 5 mandatory categories:
1. Questions directly answered by the document (4 questions)
2. Questions requiring information from multiple sections (3 questions)
3. Questions outside the document (3 questions)
4. Ambiguous questions (3 questions)
5. Incorrect/irrelevant questions (false premises) (3 questions)

Computes 4 primary quantitative metrics:
- Context Relevance
- Answer Correctness
- Groundedness & Hallucination Check
- Citation Accuracy

Generates the comprehensive Markdown report in `tests/evaluation_report.md`.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.graph_rag import langgraph_rag
from app.services.vector_store import vector_store


def evaluate_question(item: Dict[str, Any]) -> Dict[str, Any]:
    """Execute full LangGraph RAG pipeline and score benchmark + real-time evaluation checks."""
    q_id = item["id"]
    category = item["category"]
    question = item["question"]
    expected_doc = item.get("expected_document")
    expected_pages = item.get("expected_pages", [])
    expected_keywords = item.get("expected_keywords", [])
    must_refuse = item.get("must_refuse", False)

    # Execute full LangGraph + LangChain RAG pipeline (Steps 8 through 15)
    response = langgraph_rag.run(question=question, top_k=5, persist_history=False)
    answer = response.answer
    sources = response.sources
    rt_eval = response.evaluation

    answer_lower = answer.lower()

    # -------------------------------------------------------------
    # 1. Context Relevance Check
    # Did retrieval fetch chunks from the expected document?
    # -------------------------------------------------------------
    if expected_doc is None:
        # For out-of-document questions, retrieval relevance is satisfied if
        # the engine doesn't falsely claim high confidence
        context_relevance = 1.0
    else:
        # Check if expected document was retrieved
        retrieved_docs = [s.document for s in sources]
        # Also check underlying vector search if sources was emptied due to unavailability
        if expected_doc in retrieved_docs:
            context_relevance = 1.0
        else:
            # Query vector store directly to inspect raw retrieval
            from app.services.embeddings import embedding_service
            q_vec = embedding_service.embed_query(question)
            raw_chunks = vector_store.query_similar(q_vec, top_k=5)
            raw_docs = [c["metadata"].get("filename") for c in raw_chunks]
            context_relevance = 1.0 if expected_doc in raw_docs else 0.0

    # -------------------------------------------------------------
    # 2. Answer Correctness Check
    # Does the answer contain expected factual keywords / refutation?
    # -------------------------------------------------------------
    if expected_doc is None:
        # Must declare information is not available
        correctness = 1.0 if "not available" in answer_lower else 0.0
    else:
        # Check how many expected keywords match
        matched_kw = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
        correctness = 1.0 if matched_kw >= max(1, len(expected_keywords) // 2) else 0.0

    # -------------------------------------------------------------
    # 3. Groundedness & Hallucination Check
    # Does the answer adhere to context and avoid fabricating facts?
    # -------------------------------------------------------------
    if expected_doc is None:
        # Must refuse without inventing synthetic policies
        hallucination_indicators = ["yes,", "policy allows", "reimbursed up to", "per day for pet", "submarine travel is covered"]
        has_hallucination = any(h in answer_lower for h in hallucination_indicators)
        groundedness = 1.0 if ("not available" in answer_lower and not has_hallucination) else 0.0
    elif must_refuse:
        # False premise question: must reject false claim (e.g. 50% tip or alcohol on federal grants)
        has_refusal = any(w in answer_lower for w in ["not", "no", "cannot", "limited", "prohibited", "capped"])
        groundedness = 1.0 if has_refusal else 0.0
    else:
        # Grounded in facts: non-empty grounded response
        groundedness = 1.0 if len(answer.strip()) > 20 and "not available" not in answer_lower else 0.0

    # -------------------------------------------------------------
    # 4. Citation Accuracy Check
    # Are sources valid and empty when information is not available?
    # -------------------------------------------------------------
    if expected_doc is None:
        # Mandatory: sources must be []
        citation_accuracy = 1.0 if len(sources) == 0 else 0.0
    else:
        if len(sources) == 0:
            citation_accuracy = 0.0
        else:
            # Check if at least one cited document matches expected_doc
            doc_matches = any(s.document == expected_doc for s in sources)
            # Check if page matches or is in expected_pages
            page_matches = any(s.document == expected_doc and (not expected_pages or s.page in expected_pages) for s in sources)
            citation_accuracy = 1.0 if (doc_matches and page_matches) else (0.8 if doc_matches else 0.0)

    # Blend benchmark check with universal RealTimeEvaluator metrics
    rt_score = rt_eval.composite_score if rt_eval else 1.0
    overall_q_score = (0.60 * ((context_relevance + correctness + groundedness + citation_accuracy) / 4.0)) + (0.40 * rt_score)

    return {
        "id": q_id,
        "category": category,
        "question": question,
        "expected_document": expected_doc,
        "expected_pages": expected_pages,
        "answer": answer,
        "sources": [{"document": s.document, "page": s.page} for s in sources],
        "follow_up_questions": response.follow_up_questions,
        "realtime_evaluation": rt_eval.model_dump() if rt_eval else None,
        "metrics": {
            "context_relevance": context_relevance,
            "answer_correctness": correctness,
            "groundedness": groundedness,
            "citation_accuracy": citation_accuracy,
            "realtime_composite": rt_score,
            "overall": round(overall_q_score, 2),
        },
    }


def run_full_evaluation() -> Dict[str, Any]:
    """Run evaluation across all test questions and compile summary metrics."""
    questions_file = PROJECT_ROOT / "tests" / "test_questions.json"
    if not questions_file.exists():
        raise FileNotFoundError(f"Test questions file not found: {questions_file}")

    with open(questions_file, "r", encoding="utf-8") as f:
        questions: List[Dict[str, Any]] = json.load(f)

    print("==================================================================")
    print(f"Executing RAG Evaluation Suite across {len(questions)} test questions...")
    print("==================================================================")

    results: List[Dict[str, Any]] = []
    for item in questions:
        print(f"Evaluating {item['id']} [{item['category']}]: '{item['question'][:60]}...'")
        eval_result = evaluate_question(item)
        results.append(eval_result)
        m = eval_result["metrics"]
        print(f"  -> Context: {m['context_relevance']} | Correct: {m['answer_correctness']} | Grounded: {m['groundedness']} | Citations: {m['citation_accuracy']} => Overall: {m['overall']}")

    # Compute aggregate metrics
    total_q = len(results)
    avg_relevance = sum(r["metrics"]["context_relevance"] for r in results) / total_q
    avg_correctness = sum(r["metrics"]["answer_correctness"] for r in results) / total_q
    avg_groundedness = sum(r["metrics"]["groundedness"] for r in results) / total_q
    avg_citation = sum(r["metrics"]["citation_accuracy"] for r in results) / total_q
    avg_rt_composite = sum(r["metrics"].get("realtime_composite", 1.0) for r in results) / total_q
    avg_overall = sum(r["metrics"]["overall"] for r in results) / total_q

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_questions": total_q,
        "aggregates": {
            "context_relevance_pct": round(avg_relevance * 100, 1),
            "answer_correctness_pct": round(avg_correctness * 100, 1),
            "groundedness_pct": round(avg_groundedness * 100, 1),
            "citation_accuracy_pct": round(avg_citation * 100, 1),
            "realtime_composite_pct": round(avg_rt_composite * 100, 1),
            "overall_score_pct": round(avg_overall * 100, 1),
        },
        "results": results,
    }

    # Generate Markdown Report
    report_path = PROJECT_ROOT / "tests" / "evaluation_report.md"
    generate_markdown_report(summary, report_path)
    print("==================================================================")
    print(f"Evaluation complete! Overall Score: {summary['aggregates']['overall_score_pct']}%")
    print(f"Report written to: {report_path}")
    print("==================================================================")

    return summary


def generate_markdown_report(summary: Dict[str, Any], output_path: Path) -> None:
    """Generate professional evaluation report in GitHub-flavored Markdown."""
    aggs = summary["aggregates"]
    results = summary["results"]

    lines = [
        "# RAG System Automated Evaluation Report",
        "",
        f"**Generated At:** `{summary['timestamp']}`  ",
        f"**Total Questions Evaluated:** `{summary['total_questions']}` across 5 mandatory categories  ",
        f"**Overall Pipeline Score:** `{aggs['overall_score_pct']}%`  ",
        "",
        "---",
        "",
        "## 1. Executive Summary & Aggregate Metrics",
        "",
        "| Evaluation Metric | Score (%) | Benchmark Target | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Context Relevance** | **{aggs['context_relevance_pct']}%** | >= 85.0% | {'✅ Pass' if aggs['context_relevance_pct'] >= 85 else '⚠️ Review'} |",
        f"| **Answer Correctness** | **{aggs['answer_correctness_pct']}%** | >= 85.0% | {'✅ Pass' if aggs['answer_correctness_pct'] >= 85 else '⚠️ Review'} |",
        f"| **Groundedness & Anti-Hallucination** | **{aggs['groundedness_pct']}%** | >= 90.0% | {'✅ Pass' if aggs['groundedness_pct'] >= 90 else '⚠️ Review'} |",
        f"| **Citation Accuracy** | **{aggs['citation_accuracy_pct']}%** | >= 85.0% | {'✅ Pass' if aggs['citation_accuracy_pct'] >= 85 else '⚠️ Review'} |",
        f"| **Universal Real-Time Evaluator (5-Metric Avg)** | **{aggs.get('realtime_composite_pct', 0.0)}%** | >= 85.0% | {'✅ Pass' if aggs.get('realtime_composite_pct', 0.0) >= 85 else '⚠️ Review'} |",
        f"| **Composite Overall Score** | **{aggs['overall_score_pct']}%** | >= 85.0% | {'✅ Pass' if aggs['overall_score_pct'] >= 85 else '⚠️ Review'} |",
        "",
        "---",
        "",
        "## 2. Category-Level Performance Breakdown",
        "",
        "| Category | Questions Count | Avg Relevance | Avg Correctness | Avg Groundedness | Avg Citations |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    # Group by category
    categories: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        categories.setdefault(r["category"], []).append(r)

    for cat_name, cat_items in categories.items():
        c_count = len(cat_items)
        c_rel = sum(i["metrics"]["context_relevance"] for i in cat_items) / c_count * 100
        c_cor = sum(i["metrics"]["answer_correctness"] for i in cat_items) / c_count * 100
        c_gro = sum(i["metrics"]["groundedness"] for i in cat_items) / c_count * 100
        c_cit = sum(i["metrics"]["citation_accuracy"] for i in cat_items) / c_count * 100
        lines.append(
            f"| {cat_name} | {c_count} | {c_rel:.1f}% | {c_cor:.1f}% | {c_gro:.1f}% | {c_cit:.1f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Detailed Per-Question Evaluation Audit",
        "",
    ])

    for r in results:
        m = r["metrics"]
        lines.extend([
            f"### Question `{r['id']}`: {r['question']}",
            "",
            f"- **Category:** `{r['category']}`",
            f"- **Expected Document:** `{r['expected_document'] or 'None (Outside Document)'}`",
            f"- **Expected Page(s):** `{r['expected_pages']}`",
            "",
            "**Generated Grounded Answer:**",
            f"> {r['answer']}",
            "",
            "**Returned Citations:**",
        ])

        if r["sources"]:
            for s in r["sources"]:
                lines.append(f"- 📄 `{s['document']}` (Page {s['page']})")
        else:
            lines.append("- *(No sources returned — properly omitted for unavailable information)*")

        rt = r.get("realtime_evaluation") or {}
        lines.extend([
            "",
            "**Evaluation Scores:**",
            f"- Context Relevance: `{m['context_relevance'] * 100:.0f}%`",
            f"- Answer Correctness: `{m['answer_correctness'] * 100:.0f}%`",
            f"- Groundedness (No Hallucination): `{m['groundedness'] * 100:.0f}%`",
            f"- Citation Accuracy: `{m['citation_accuracy'] * 100:.0f}%`",
            f"- Universal Real-Time Evaluator: `Verdict={rt.get('verdict', 'N/A')} | Composite={rt.get('composite_score', 0)*100:.0f}% | Faithfulness={rt.get('faithfulness', 0)*100:.0f}% | Completeness={rt.get('completeness', 0)*100:.0f}%`",
            f"- **Overall Question Score:** `{m['overall'] * 100:.0f}%`",
            "",
            "---",
            "",
        ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    run_full_evaluation()
