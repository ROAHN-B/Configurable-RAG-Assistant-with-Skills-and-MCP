from app.retrieval import Hit
from app.rewrite import Rewrite
from eval import followups


CASES = [{
    "id": "f1", "history": [{"role": "user", "content": "What is a cross-encoder?"}, {"role": "assistant", "content": "A scorer."}],
    "question": "Why is it slow?",
    "evidence": [{"source": "a.pdf", "pages": [1], "phrases": ["own forward pass"]}], "match": "any",
}]


def hit(text):
    return Hit(1, "demo", "a.pdf", 1, None, text, 0.5)


def test_rewriting_is_credited_only_when_it_helps_retrieval():
    def retrieve(text):  # only the rewritten query finds the evidence
        return [hit("each pair needs its own forward pass")] if "cross-encoder" in text else [hit("unrelated")]

    result = followups.evaluate(
        CASES, retrieve, rewrite=lambda q, h: Rewrite("Why is a cross-encoder slow?", changed=True))
    assert result["summary"]["raw"]["recall@1"] == 0 and result["summary"]["rewritten"]["recall@1"] == 1
    assert result["rows"][0]["rewritten_query"] == "Why is a cross-encoder slow?"
    assert result["summary"]["rewritten"]["mrr"] == 1.0

