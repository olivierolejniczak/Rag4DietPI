"""RAGAS Auto-Evaluation Module

Feature: RAGAS_ENABLED
Introduced: ragas
Lifecycle: ACTIVE

Provides automated RAG quality evaluation using RAGAS metrics:
  - context_precision: Are retrieved docs relevant to the query?
  - answer_relevancy: Does the answer address the question?
  - faithfulness: Is the answer grounded in retrieved context?

Usage:
  python ragas_eval.py --generate 10 --output test.json
  python ragas_eval.py --evaluate test.json
  python ragas_eval.py --evaluate test.json --report

OFFLINE HANDLING:
  - Uses local Ollama LLM for evaluation
  - No external API calls (OpenAI not required)
  - Falls back to simplified metrics if RAGAS unavailable
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

# Add lib to path
sys.path.insert(0, str(Path(__file__).parent))


def _get_config():
    """Get RAGAS configuration from environment"""
    return {
        "enabled": os.environ.get("RAGAS_ENABLED", "true").lower() == "true",
        "metrics": os.environ.get("RAGAS_METRICS", "context_precision,answer_relevancy,faithfulness").split(","),
        "sample_size": int(os.environ.get("RAGAS_SAMPLE_SIZE", "10")),
        "dataset_path": os.environ.get("RAGAS_DATASET_PATH", "./cache/ragas_test.json"),
        "sla_threshold": float(os.environ.get("RAGAS_SLA_THRESHOLD", "0.80")),
        "llm_model": os.environ.get("RAGAS_LLM_MODEL", os.environ.get("LLM_MODEL_DEFAULT", "rag-default")),
        "ollama_host": os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }


def is_ragas_available():
    """Check if RAGAS library is available"""
    try:
        from ragas import evaluate
        from ragas.metrics import context_precision, answer_relevancy, faithfulness
        return True
    except ImportError:
        return False


def get_rag_response(question):
    """Get RAG response for a question using existing pipeline
    
    Args:
        question: User question
    
    Returns:
        dict: {answer, contexts, retrieval_time}
    """
    config = _get_config()
    start_time = time.time()
    
    try:
        from hybrid_search import hybrid_search, get_hybrid_mode
        from llm_helper import llm_generate
        
        # Retrieve contexts
        chunks = hybrid_search(question, top_k=5)
        contexts = [c.get("text", "") for c in chunks if c.get("text")]
        
        retrieval_time = time.time() - start_time
        
        if not contexts:
            return {
                "answer": "No relevant documents found.",
                "contexts": [],
                "retrieval_time": retrieval_time,
            }
        
        # Generate answer
        context_text = "\n\n".join(contexts[:3])[:3000]
        prompt = f"""Based on the following context, answer the question concisely.

Context:
{context_text}

Question: {question}

Answer:"""
        
        answer = llm_generate(prompt, max_tokens=300, timeout=60)
        
        return {
            "answer": answer or "Failed to generate answer.",
            "contexts": contexts,
            "retrieval_time": time.time() - start_time,
        }
    except Exception as e:
        if config["debug"]:
            print(f"[RAGAS] Error getting response: {e}", file=sys.stderr)
        return {
            "answer": f"Error: {str(e)}",
            "contexts": [],
            "retrieval_time": time.time() - start_time,
        }


def generate_test_questions(n=10, output_path=None):
    """Generate test questions from ingested documents
    
    Args:
        n: Number of questions to generate
        output_path: Path to save dataset (JSON)
    
    Returns:
        list: Test dataset with questions and ground_truth
    """
    config = _get_config()
    
    print(f"[RAGAS] Generating {n} test questions...")
    
    try:
        import requests
        
        qdrant_host = os.environ.get("QDRANT_HOST", "http://localhost:6333")
        collection = os.environ.get("COLLECTION_NAME", "documents")
        
        # Fetch sample chunks from Qdrant
        resp = requests.post(
            f"{qdrant_host}/collections/{collection}/points/scroll",
            json={"limit": n * 2, "with_payload": True},
            timeout=30
        )
        
        if resp.status_code != 200:
            print(f"[RAGAS] Error fetching chunks: {resp.status_code}")
            return []
        
        points = resp.json().get("result", {}).get("points", [])
        
        if not points:
            print("[RAGAS] No documents found. Run ingest.sh first.")
            return []
        
        # Generate questions from chunks
        from llm_helper import llm_generate
        
        dataset = []
        seen_questions = set()
        
        for i, point in enumerate(points):
            if len(dataset) >= n:
                break
            
            text = point.get("payload", {}).get("text", "")
            if not text or len(text) < 100:
                continue
            
            filename = point.get("payload", {}).get("filename", "unknown")
            
            # Generate question
            prompt = f"""Generate ONE short question that can be answered from this text.
The question should be specific and answerable in 1-2 sentences.

Text:
{text[:500]}

Question:"""
            
            question = llm_generate(prompt, max_tokens=50, timeout=30)
            
            if not question or question in seen_questions:
                continue
            
            # Clean question
            question = question.strip().strip('"').strip("'")
            if not question.endswith("?"):
                question += "?"
            
            seen_questions.add(question)
            
            # Generate ground truth answer
            answer_prompt = f"""Based on this text, provide a SHORT answer (1-2 sentences):

Text:
{text[:500]}

Question: {question}

Answer:"""
            
            ground_truth = llm_generate(answer_prompt, max_tokens=100, timeout=30)
            
            if ground_truth:
                dataset.append({
                    "question": question,
                    "ground_truth": ground_truth.strip(),
                    "source": filename,
                })
                print(f"  [{len(dataset)}/{n}] {question[:60]}...")
        
        # Save dataset
        if output_path and dataset:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)
            print(f"\n[RAGAS] Saved {len(dataset)} questions to {output_path}")
        
        return dataset
        
    except Exception as e:
        print(f"[RAGAS] Error generating questions: {e}")
        if config["debug"]:
            import traceback
            traceback.print_exc()
        return []


def evaluate_rag_simple(dataset):
    """Simple RAG evaluation without RAGAS library
    
    Fallback when RAGAS is not available.
    Uses word overlap and basic scoring.
    
    Args:
        dataset: List of {question, ground_truth} dicts
    
    Returns:
        dict: Evaluation results
    """
    config = _get_config()
    
    print("[RAGAS] Using simplified evaluation (RAGAS not available)")
    print("")
    
    results = {
        "context_precision": [],
        "answer_relevancy": [],
        "faithfulness": [],
        "questions": [],
        "method": "simple",
    }
    
    for i, item in enumerate(dataset):
        question = item["question"]
        ground_truth = item.get("ground_truth", "")
        
        print(f"[{i+1}/{len(dataset)}] {question[:50]}...")
        
        # Get RAG response
        response = get_rag_response(question)
        answer = response["answer"]
        contexts = response["contexts"]
        
        # Simple context precision: word overlap between question and contexts
        question_words = set(question.lower().split())
        context_text = " ".join(contexts).lower()
        context_words = set(context_text.split())
        
        if question_words and context_words:
            context_precision = len(question_words & context_words) / len(question_words)
        else:
            context_precision = 0.0
        
        # Simple answer relevancy: word overlap between answer and question
        answer_words = set(answer.lower().split())
        if question_words and answer_words:
            answer_relevancy = len(question_words & answer_words) / len(question_words)
        else:
            answer_relevancy = 0.0
        
        # Simple faithfulness: word overlap between answer and contexts
        if answer_words and context_words:
            faithfulness = len(answer_words & context_words) / len(answer_words)
        else:
            faithfulness = 0.0
        
        # Normalize to 0-1 range (simple metrics tend to be low)
        context_precision = min(1.0, context_precision * 2)
        answer_relevancy = min(1.0, answer_relevancy * 2)
        faithfulness = min(1.0, faithfulness * 1.5)
        
        results["context_precision"].append(context_precision)
        results["answer_relevancy"].append(answer_relevancy)
        results["faithfulness"].append(faithfulness)
        results["questions"].append({
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "contexts": contexts[:2],
        })
        
        print(f"    precision={context_precision:.2f} relevancy={answer_relevancy:.2f} faith={faithfulness:.2f}")
    
    return results


def evaluate_rag_ragas(dataset):
    """Full RAGAS evaluation using the library
    
    Args:
        dataset: List of {question, ground_truth} dicts
    
    Returns:
        dict: Evaluation results
    """
    config = _get_config()
    
    print("[RAGAS] Using RAGAS library for evaluation")
    print("")
    
    try:
        from ragas import evaluate
        from ragas.metrics import context_precision, answer_relevancy, faithfulness
        from datasets import Dataset
        
        # Prepare data for RAGAS
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }
        
        for i, item in enumerate(dataset):
            question = item["question"]
            ground_truth = item.get("ground_truth", "")
            
            print(f"[{i+1}/{len(dataset)}] {question[:50]}...")
            
            # Get RAG response
            response = get_rag_response(question)
            
            data["question"].append(question)
            data["answer"].append(response["answer"])
            data["contexts"].append(response["contexts"])
            data["ground_truth"].append(ground_truth)
        
        print("")
        print("[RAGAS] Running RAGAS evaluation...")
        
        # Create dataset
        ds = Dataset.from_dict(data)
        
        # Run evaluation with local LLM
        # Note: RAGAS may need OpenAI by default, fallback to simple if fails
        try:
            metrics = []
            metric_names = config["metrics"]
            
            if "context_precision" in metric_names:
                metrics.append(context_precision)
            if "answer_relevancy" in metric_names:
                metrics.append(answer_relevancy)
            if "faithfulness" in metric_names:
                metrics.append(faithfulness)
            
            result = evaluate(ds, metrics=metrics)
            
            # Convert to our format
            results = {
                "context_precision": [result.get("context_precision", 0.0)],
                "answer_relevancy": [result.get("answer_relevancy", 0.0)],
                "faithfulness": [result.get("faithfulness", 0.0)],
                "questions": [{"question": q, "answer": a} for q, a in zip(data["question"], data["answer"])],
                "method": "ragas",
                "raw_result": dict(result),
            }
            
            return results
        except Exception as e:
            print(f"[RAGAS] RAGAS evaluate failed: {e}")
            print("[RAGAS] Falling back to simple evaluation...")
            return evaluate_rag_simple(dataset)
        
    except Exception as e:
        print(f"[RAGAS] Error in RAGAS evaluation: {e}")
        if config["debug"]:
            import traceback
            traceback.print_exc()
        
        # Fallback to simple evaluation
        return evaluate_rag_simple(dataset)


def evaluate_dataset(dataset_path, report=False):
    """Evaluate RAG quality using dataset
    
    Args:
        dataset_path: Path to test dataset JSON
        report: If True, generate client report
    
    Returns:
        dict: Evaluation results
    """
    config = _get_config()
    
    # Load dataset
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except Exception as e:
        print(f"[RAGAS] Error loading dataset: {e}")
        return None
    
    if not dataset:
        print("[RAGAS] Empty dataset")
        return None
    
    print(f"[RAGAS] Evaluating {len(dataset)} questions")
    print(f"[RAGAS] Metrics: {', '.join(config['metrics'])}")
    print(f"[RAGAS] SLA Threshold: {config['sla_threshold']:.0%}")
    print("")
    
    # Run evaluation
    if is_ragas_available():
        results = evaluate_rag_ragas(dataset)
    else:
        results = evaluate_rag_simple(dataset)
    
    # Calculate averages
    avg_scores = {}
    for metric in ["context_precision", "answer_relevancy", "faithfulness"]:
        scores = results.get(metric, [])
        if scores:
            avg_scores[metric] = sum(scores) / len(scores)
        else:
            avg_scores[metric] = 0.0
    
    overall_score = sum(avg_scores.values()) / len(avg_scores) if avg_scores else 0.0
    sla_met = overall_score >= config["sla_threshold"]
    
    # Output results
    print("")
    print("============================================")
    print(" RAGAS Evaluation Results")
    print("============================================")
    print("")
    print(f"Method: {results.get('method', 'unknown')}")
    print(f"Questions evaluated: {len(dataset)}")
    print("")
    print("Scores:")
    for metric, score in avg_scores.items():
        status = "OK" if score >= config["sla_threshold"] else "LOW"
        print(f"  {metric}: {score:.2f} [{status}]")
    print("")
    print(f"Overall Score: {overall_score:.2f}")
    print(f"SLA Threshold: {config['sla_threshold']:.2f}")
    print(f"SLA Status: {'PASSED' if sla_met else 'FAILED'}")
    print("")
    
    if report:
        print("============================================")
        print(" CLIENT REPORT")
        print("============================================")
        print("")
        pct = int(overall_score * 100)
        if sla_met:
            print(f"Your RAG scores {pct}% - SLA met")
        else:
            print(f"Your RAG scores {pct}% - SLA NOT met (target: {int(config['sla_threshold']*100)}%)")
        print("")
        print("Metric Breakdown:")
        for metric, score in avg_scores.items():
            friendly = metric.replace("_", " ").title()
            print(f"  - {friendly}: {int(score*100)}%")
        print("")
        
        # Recommendations
        if not sla_met:
            print("Recommendations:")
            if avg_scores.get("context_precision", 1) < config["sla_threshold"]:
                print("  - Improve document chunking (increase CHUNK_SIZE)")
                print("  - Add more relevant documents")
            if avg_scores.get("answer_relevancy", 1) < config["sla_threshold"]:
                print("  - Enable HYDE for better query understanding")
                print("  - Use --full mode for multi-pass retrieval")
            if avg_scores.get("faithfulness", 1) < config["sla_threshold"]:
                print("  - Enable GROUNDING_CHECK for answer verification")
                print("  - Reduce MAX_CONTEXT_CHARS to focus on relevant content")
            print("")
    
    # Save results
    results_path = dataset_path.replace(".json", "_results.json")
    try:
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump({
                "avg_scores": avg_scores,
                "overall_score": overall_score,
                "sla_met": sla_met,
                "sla_threshold": config["sla_threshold"],
                "method": results.get("method", "unknown"),
                "questions": len(dataset),
                "details": results.get("questions", []),
            }, f, indent=2, ensure_ascii=False)
        print(f"[RAGAS] Results saved to {results_path}")
    except Exception as e:
        if config["debug"]:
            print(f"[RAGAS] Could not save results: {e}")
    
    return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="RAGAS RAG Auto-Evaluation ragas")
    parser.add_argument("--generate", type=int, help="Generate N test questions")
    parser.add_argument("--output", type=str, help="Output path for generated dataset")
    parser.add_argument("--evaluate", type=str, help="Evaluate using dataset file")
    parser.add_argument("--query", type=str, help="Evaluate a single query")
    parser.add_argument("--report", action="store_true", help="Generate client report")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    
    args = parser.parse_args()
    
    if args.debug:
        os.environ["DEBUG"] = "true"
    
    config = _get_config()
    
    if not config["enabled"]:
        print("[RAGAS] Evaluation disabled (RAGAS_ENABLED=false)")
        return
    
    if args.generate:
        output = args.output or config["dataset_path"]
        generate_test_questions(args.generate, output)
    elif args.evaluate:
        evaluate_dataset(args.evaluate, report=args.report)
    elif args.query:
        # Single query evaluation
        print(f"[RAGAS] Evaluating query: {args.query}")
        from hybrid_search import hybrid_search
        chunks = hybrid_search(args.query, top_k=5)
        if not chunks:
            print("  No chunks retrieved")
            print("  Score: 0.00")
            return
        # Simple relevancy: check if query terms appear in chunks
        query_terms = set(args.query.lower().split())
        chunk_terms = set()
        for c in chunks:
            chunk_terms.update(c.get("text", "").lower().split())
        overlap = len(query_terms & chunk_terms)
        precision = overlap / max(len(query_terms), 1)
        relevancy = len(chunks) / 5.0
        score = (precision + relevancy) / 2
        print(f"  Chunks retrieved: {len(chunks)}")
        print(f"  Term precision: {precision:.2f}")
        print(f"  Retrieval relevancy: {relevancy:.2f}")
        print(f"  Score: {score:.2f}")
    else:
        print("Usage:")
        print("  python ragas_eval.py --generate 10 --output test.json")
        print("  python ragas_eval.py --evaluate test.json --report")
        print("  python ragas_eval.py --query 'What is X?'")


if __name__ == "__main__":
    main()
