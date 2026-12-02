import argparse

from research_assistant.config import DEFAULT_TOP_K, EXCLUDED_FROM_EVIDENCE
from research_assistant.prompts import CITATION_SUGGESTION_SYSTEM, CITATION_SUGGESTION_USER
from research_assistant.shared.log import get_logger
from research_assistant.shared.db import load_search_resources
from research_assistant.shared.search import hybrid_search
from research_assistant.shared.retry import retry
from research_assistant.shared.llm import chat

logger = get_logger("agent4")


@retry(max_retries=3, backoff=2.0)
def _generate_suggestion(system_prompt, user_prompt, *, model=None, backend=None):
    """Call the LLM to generate a citation suggestion (with retry)."""
    kw = {}
    if model is not None:
        kw["model"] = model
    if backend is not None:
        kw["backend"] = backend
    return chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ], **kw)


def suggest_citation(
    text,
    top_k=DEFAULT_TOP_K,
    search_resources=None,
    verify: bool = False,
    *,
    model=None,
    backend=None,
):
    """Retrieve context for *text* and ask the LLM to cite it.

    Args:
        text:             The draft snippet to find a citation for.
        top_k:            Number of retrieved chunks to ground the suggestion on.
        search_resources: Optional (collection, bm25, texts, metadatas) tuple
                          from load_search_resources(), so a caller running
                          several queries loads the index once.
        verify:           When True, runs the auditor judge gate to verify that
                          retrieved evidence actually supports the citation.

    Returns:
        dict with ``suggestion`` (str), ``citations`` (list[str]), ``passages``
        (the retrieved hybrid-search hits) and ``response`` (the ChatResult or CiteResult),
        or None when *text* is empty or retrieval found nothing.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        return None

    collection, bm25, texts, metadatas = search_resources or load_search_resources()

    logger.info("Searching DB for relevant context for query: '%s'", clean_text)
    results = hybrid_search(
        clean_text, collection, bm25, texts, metadatas, top_k=top_k, exclude_types=EXCLUDED_FROM_EVIDENCE
    )
    if not results:
        logger.info("No related passages found in the database.")
        return None

    if verify:
        from research_assistant.agents.agent5_batch_citer import cite_sentence

        key_registry = {}
        res = cite_sentence(
            clean_text,
            (collection, bm25, texts, metadatas),
            key_registry,
            judge_gate=True,
            prefetched_hits=results,
        )
        return {
            "suggestion": res.cited_text,
            "citations": [c.get("citation") for c in res.candidates if c.get("citation")],
            "passages": results,
            "response": res,
            "verified": res.cited,
            "verdicts": res.verdicts,
        }

    context_parts = []
    citations_pool = []
    seen_cits = set()
    for i, r in enumerate(results):
        meta = r.get("metadata") or {}
        cit = meta.get("citation_source", "Unknown Citation")
        doc_name = meta.get("document", "Unknown Document")
        if cit not in seen_cits:
            seen_cits.add(cit)
            citations_pool.append(cit)
        context_parts.append(
            f"--- Source {i+1} : Document '{doc_name}' corresponding to citation {cit} ---\n"
            f"{r['text']}\n\n"
        )
    context = "".join(context_parts)

    logger.info("Drafting citation suggestion…")
    user_prompt = CITATION_SUGGESTION_USER.format(query=clean_text, context=context)
    result = _generate_suggestion(CITATION_SUGGESTION_SYSTEM, user_prompt, model=model, backend=backend)

    return {
        "suggestion": result.content,
        "citations": citations_pool,
        "passages": results,
        "response": result,
    }


def main():
    parser = argparse.ArgumentParser(description="Agent 4 — Assistant (Research Assistant)")
    parser.add_argument("--text", type=str, required=True, help="Draft text you want to cite.")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K, help="Number of retrieved components.")
    parser.add_argument("--verify", action="store_true", help="Run auditor judge to verify citation.")
    args = parser.parse_args()

    try:
        result = suggest_citation(args.text, top_k=args.top_k, verify=args.verify)
    except Exception as e:
        logger.error("Error generating suggestion: %s", e)
        return

    if result is None:
        return

    print("--- Found References ---")
    for cit in result["citations"]:
        print(f" > {cit}")

    chat_result = result["response"]
    if hasattr(chat_result, "prompt_tokens") and hasattr(chat_result, "completion_tokens"):
        print(
            f"\n[Token Stats] Submitted: {chat_result.prompt_tokens} | "
            f"Generated: {chat_result.completion_tokens}"
        )

    print("\n=== AI ASSISTANT SUGGESTION ===")
    print(result["suggestion"])
    print("===============================\n")


if __name__ == "__main__":
    main()
