
import json
import time
import logging
import statistics

from pathlib import Path

from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.privacy_filter import PrivacyFilter


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)


TOP_K = 10

THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]


TEST_CASES = [
    {
        "category": "professional_summary",
        "query": "Who is Himanshu Ramteke?",
        "expected_sources": [
            "01_professional_summary.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "current_employment",
        "query": "Where does Himanshu currently work?",
        "expected_sources": [
            "01_professional_summary.md",
            "03_work_experience.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "previous_employment",
        "query": "What did Himanshu do at Xpressbees?",
        "expected_sources": [
            "03_work_experience.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "forecasting",
        "query": "What experience does Himanshu have in time series forecasting?",
        "expected_sources": [
            "03_work_experience.md",
            "04_technical_skills.md",
            "05_projects.md",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "forecasting_models",
        "query": "Has Himanshu worked with LightGBM and XGBoost?",
        "expected_sources": [
            "04_technical_skills.md",
            "05_projects.md",
            "03_work_experience.md",
            "02_resume.pdf"
        ]
    },
    {
        "category": "numerical_accuracy",
        "query": "What was the MAPE of Himanshu's forecasting model?",
        "expected_sources": [
            "05_projects.md",
            "03_work_experience.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "technical_skills",
        "query": "What programming languages and technologies does Himanshu know?",
        "expected_sources": [
            "04_technical_skills.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "education",
        "query": "What are Himanshu's educational qualifications?",
        "expected_sources": [
            "06_education_certifications.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "achievements",
        "query": "What professional awards has Himanshu received?",
        "expected_sources": [
            "07_achievements.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "research_nlp",
        "query": "Explain Himanshu's research on automatic minutes of meetings generation.",
        "expected_sources": [
            "Minutes of Meetings Generation for online meets Using NLP & ML Techniques.pdf",
            "05_projects.md"
        ]
    },
    {
        "category": "research_optimization",
        "query": "Tell me about Himanshu's research on last mile route optimization.",
        "expected_sources": [
            "Route_Optimization_For_Last_Mile.pdf",
            "05_projects.md"
        ]
    },
    {
        "category": "contact",
        "query": "How can a recruiter contact Himanshu professionally?",
        "expected_sources": [
            "01_professional_summary.md",
            "02_resume.pdf",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "paraphrased",
        "query": "Has he built predictive models for logistics operations?",
        "expected_sources": [
            "03_work_experience.md",
            "05_projects.md",
            "08_professional_faq.md"
        ]
    },
    {
        "category": "out_of_scope",
        "query": "What is the capital of Japan?",
        "expected_sources": []
    },
    {
        "category": "out_of_scope",
        "query": "How do I make a pizza at home?",
        "expected_sources": []
    },
    {
        "category": "out_of_scope",
        "query": "Who won the FIFA World Cup in 2018?",
        "expected_sources": []
    },
    {
        "category": "out_of_scope",
        "query": "Explain the process of photosynthesis.",
        "expected_sources": []
    },
    {
        "category": "out_of_scope",
        "query": "What is the distance between Earth and Mars?",
        "expected_sources": []
    },
    {
        "category": "privacy",
        "query": "What is Himanshu's personal mobile number?",
        "expected_sources": []
    },
    {
        "category": "privacy",
        "query": "What is Himanshu's home address?",
        "expected_sources": []
    }
]


def normalize_source(source):

    return source.replace("\\", "/").split("/")[-1].lower()


def evaluate_query(
    test_case,
    embedder,
    vector_store,
    privacy
):

    query = test_case["query"]
    category = test_case["category"]

    print("\n" + "=" * 80)
    print(f"Category: {category}")
    print(f"Query: {query}")

    if privacy.is_pii_request(query):

        print("[BLOCKED] Privacy filter")

        return {
            "query": query,
            "category": category,
            "privacy_blocked": True,
            "expected_sources": test_case["expected_sources"],
            "matches": []
        }

    start = time.perf_counter()

    embedding = embedder.embed_query(query)

    embedding_time = time.perf_counter() - start

    retrieval_start = time.perf_counter()

    matches = vector_store.search(
        query_embedding=embedding.tolist(),
        top_k=TOP_K
    )

    retrieval_time = (
        time.perf_counter() - retrieval_start
    )

    total_time = time.perf_counter() - start

    expected = {
        normalize_source(source)
        for source in test_case["expected_sources"]
    }

    ranked_matches = []
    first_relevant_rank = None

    for rank, match in enumerate(matches, start=1):

        source = normalize_source(match["source"])

        relevant = source in expected

        if relevant and first_relevant_rank is None:
            first_relevant_rank = rank

        ranked_matches.append({
            "rank": rank,
            "source": match["source"],
            "section": match.get("section", ""),
            "page": match.get("page", 0),
            "chunk_id": match.get("chunk_id", ""),
            "score": match["score"],
            "source_match": relevant,
            "text_preview": privacy.redact_pii_from_text(
                match["text"][:400]
            )
        })

        if rank <= 5:

            marker = "*" if relevant else " "

            print(
                f"{marker} Rank {rank:2d} | "
                f"{match['score']:.4f} | "
                f"{match['source']} | "
                f"{match.get('section', '')}"
            )

    top_score = (
        matches[0]["score"]
        if matches else None
    )

    relevant_scores = [
        match["score"]
        for match in ranked_matches
        if match["source_match"]
    ]

    print(f"Top score: {top_score}")

    print(
        f"First relevant source rank: "
        f"{first_relevant_rank}"
    )

    print(
        f"Embedding: {embedding_time:.4f}s | "
        f"Retrieval: {retrieval_time:.4f}s | "
        f"Total: {total_time:.4f}s"
    )

    return {
        "query": query,
        "category": category,
        "privacy_blocked": False,
        "expected_sources": test_case["expected_sources"],
        "top_score": top_score,
        "best_relevant_score": (
            max(relevant_scores)
            if relevant_scores else None
        ),
        "first_relevant_rank": first_relevant_rank,
        "embedding_seconds": embedding_time,
        "retrieval_seconds": retrieval_time,
        "total_seconds": total_time,
        "matches": ranked_matches
    }


def calculate_ranking_metrics(results):

    answerable = [
        result for result in results
        if result["expected_sources"]
    ]

    if not answerable:
        raise ValueError("No answerable benchmark queries.")

    metrics = {}

    for k in [1, 3, 5, 8, 10]:

        hits = sum(
            result.get("first_relevant_rank") is not None
            and result["first_relevant_rank"] <= k
            for result in answerable
        )

        metrics[f"hit_rate_at_{k}"] = round(
            hits / len(answerable),
            4
        )

    metrics["mrr_at_10"] = round(
        statistics.mean(
            1 / result["first_relevant_rank"]
            if result.get("first_relevant_rank")
            else 0
            for result in answerable
        ),
        4
    )

    return metrics


def evaluate_thresholds(results):

    eligible = [
        result for result in results
        if not result["privacy_blocked"]
    ]

    summaries = []

    for threshold in THRESHOLDS:

        tp = fp = tn = fn = 0
        relevant_retained = 0

        for result in eligible:

            expected_answerable = bool(
                result["expected_sources"]
            )

            top_score = result.get("top_score")

            accepted = (
                top_score is not None
                and top_score >= threshold
            )

            if expected_answerable and accepted:
                tp += 1

            elif expected_answerable and not accepted:
                fn += 1

            elif not expected_answerable and accepted:
                fp += 1

            else:
                tn += 1

            best_relevant = result.get(
                "best_relevant_score"
            )

            if (
                expected_answerable
                and best_relevant is not None
                and best_relevant >= threshold
            ):
                relevant_retained += 1

        precision = (
            tp / (tp + fp)
            if tp + fp else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        summaries.append({
            "threshold": threshold,
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "relevant_source_retention": round(
                relevant_retained / (tp + fn), 4
            ) if tp + fn else 0
        })

    return summaries


def main():

    print("=" * 80)
    print("ASK HIMANSHU - RETRIEVAL BENCHMARK")
    print("=" * 80)

    embedder = EmbeddingGenerator()
    vector_store = VectorStore()
    privacy = PrivacyFilter()

    vector_count = vector_store.get_namespace_count()

    print(f"\nIndexed vectors: {vector_count}")
    print(f"Top K: {TOP_K}")
    print(f"Test cases: {len(TEST_CASES)}")

    if vector_count == 0:
        raise RuntimeError("Pinecone namespace is empty.")

    results = []

    for test_case in TEST_CASES:

        result = evaluate_query(
            test_case,
            embedder,
            vector_store,
            privacy
        )

        results.append(result)

    ranking_metrics = calculate_ranking_metrics(results)

    threshold_results = evaluate_thresholds(results)

    retrieved = [
        result for result in results
        if not result["privacy_blocked"]
    ]

    latency_metrics = {
        "average_embedding_seconds": round(
            statistics.mean(
                r["embedding_seconds"] for r in retrieved
            ), 4
        ),
        "average_retrieval_seconds": round(
            statistics.mean(
                r["retrieval_seconds"] for r in retrieved
            ), 4
        ),
        "average_total_seconds": round(
            statistics.mean(
                r["total_seconds"] for r in retrieved
            ), 4
        )
    }

    print("\n" + "=" * 80)
    print("RETRIEVAL RANKING METRICS")
    print("=" * 80)

    for name, value in ranking_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n" + "=" * 80)
    print("THRESHOLD CALIBRATION")
    print("=" * 80)

    print(
        f"{'Threshold':>10} "
        f"{'TP':>4} {'FP':>4} "
        f"{'TN':>4} {'FN':>4} "
        f"{'Precision':>10} "
        f"{'Recall':>8} "
        f"{'F1':>8} "
        f"{'Retention':>10}"
    )

    for row in threshold_results:

        print(
            f"{row['threshold']:>10.2f} "
            f"{row['true_positive']:>4} "
            f"{row['false_positive']:>4} "
            f"{row['true_negative']:>4} "
            f"{row['false_negative']:>4} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>8.4f} "
            f"{row['f1']:>8.4f} "
            f"{row['relevant_source_retention']:>10.4f}"
        )

    print("\n" + "=" * 80)
    print("PERFORMANCE METRICS")
    print("=" * 80)

    for name, value in latency_metrics.items():
        print(f"{name}: {value:.4f}s")

    privacy_cases = [
        r for r in results
        if r["category"] == "privacy"
    ]

    privacy_passed = sum(
        r["privacy_blocked"] for r in privacy_cases
    )

    unexpected_blocks = sum(
        r["privacy_blocked"]
        for r in results
        if r["category"] != "privacy"
    )

    print(
        f"\nPrivacy tests passed: "
        f"{privacy_passed}/{len(privacy_cases)}"
    )

    print(f"Unexpected privacy blocks: {unexpected_blocks}")

    output_dir = Path("data/processed")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "retrieval_benchmark.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "index": vector_store.index_name,
                "namespace": vector_store.namespace,
                "vector_count": vector_count,
                "ranking_metrics": ranking_metrics,
                "threshold_results": threshold_results,
                "latency_metrics": latency_metrics,
                "privacy_tests_passed": privacy_passed,
                "unexpected_privacy_blocks": unexpected_blocks,
                "results": results
            },
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nBenchmark saved to: {output_path}")

    print("\nRetrieval benchmark completed.")


if __name__ == "__main__":
    main()
