from dataclasses import replace

from app.context import expand_hits
from app.retrieval import Hit

WORDS = "word " * 50  # about 65 estimated tokens


def chunk(i, doc=1, heading=None, text=None, page=1, **kw):
    return Hit(100 * doc + i, "c", f"d{doc}.pdf", page, heading or f"H{i}", text or f"chunk{i} {WORDS}", 0.5,
               document_id=doc, chunk_index=i, **kw)


class FakeDb:
    """Documents of 20 chunks each; counts the fetches."""

    def __init__(self, n=20):
        self.n, self.calls = n, 0

    def __call__(self, doc, low, high):
        self.calls += 1
        return [chunk(i, doc) for i in range(max(low, 0), min(high, self.n - 1) + 1)]


def test_grows_a_small_hit_forward_then_backward_to_the_budget():
    out = expand_hits([chunk(5)], budget=200, top_n=3, fetch=FakeDb())
    assert len(out) == 1
    text = out[0].content
    assert "chunk5" in text and "chunk6" in text and "chunk7" in text  # forward first
    assert "chunk4" in text and "chunk9" not in text
    assert out[0].heading == "H4"  # block starts where the window starts


def test_changed_headings_are_written_into_the_text():
    out = expand_hits([chunk(5)], budget=200, top_n=3, fetch=FakeDb())
    assert "## H6\n" in out[0].content and "## H7\n" in out[0].content


def test_a_hit_that_is_already_big_is_left_alone():
    big = chunk(5, text="word " * 400)
    db = FakeDb()
    out = expand_hits([big], budget=200, top_n=3, fetch=db)
    assert out[0].content == big.content and out[0].chunk_index == 5


def test_stops_at_the_document_edges():
    out = expand_hits([chunk(19)], budget=1000, top_n=3, fetch=FakeDb())
    assert "chunk19" in out[0].content and "chunk20" not in out[0].content
    first = expand_hits([chunk(0)], budget=200, top_n=3, fetch=FakeDb())
    assert first[0].content.startswith("chunk0")


def test_overlapping_windows_are_merged_into_one_block():
    out = expand_hits([chunk(5), chunk(7)], budget=200, top_n=3, fetch=FakeDb())
    assert len(out) == 1
    assert out[0].content.count("chunk6") == 1  # the shared chunk appears once


def test_far_apart_hits_stay_separate_and_keep_their_rank_order():
    out = expand_hits([chunk(15), chunk(2), chunk(3, doc=2)], budget=200, top_n=3, fetch=FakeDb())
    assert [o.source for o in out] == ["d1.pdf", "d1.pdf", "d2.pdf"]
    assert "chunk15" in out[0].content and "chunk2" in out[1].content


def test_hits_below_top_n_are_untouched_unless_a_window_swallows_them():
    tail = chunk(18)
    out = expand_hits([chunk(5), tail], budget=200, top_n=1, fetch=FakeDb())
    assert out[1] is tail  # outside the window, passed through unchanged
    swallowed = expand_hits([chunk(5), chunk(6)], budget=200, top_n=1, fetch=FakeDb())
    assert len(swallowed) == 1  # chunk 6 is inside chunk 5's window, so it is not repeated


def test_scores_come_from_the_original_hits():
    hit = replace(chunk(5), score=0.8, rerank_score=0.9)
    out = expand_hits([hit], budget=200, top_n=3, fetch=FakeDb())[0]
    assert out.score == 0.8 and out.rerank_score == 0.9 and out.relevance == 0.9


def test_page_range_covers_all_merged_chunks():
    def fetch(doc, low, high):
        return [chunk(i, doc, page=10 + (i >= 6)) for i in range(max(low, 0), high + 1)]

    out = expand_hits([chunk(5, page=10)], budget=200, top_n=3, fetch=fetch)[0]
    assert (out.page, out.page_end) == (10, 11)


def test_repeated_overlap_sentence_is_dropped():
    first = chunk(5, text="Alpha is here. Beta follows now.")
    nxt = chunk(6, text="Beta follows now. Gamma comes next.", heading="H5")
    out = expand_hits([first], budget=200, top_n=3, fetch=lambda d, lo, hi: [first, nxt])[0]
    assert out.content.count("Beta follows now.") == 1 and "Gamma comes next." in out.content


def test_disabled_and_missing_ids_pass_through():
    hits = [chunk(5)]
    assert expand_hits(hits, budget=0, top_n=3, fetch=FakeDb()) == hits
    plain = Hit(1, "c", "a.md", None, None, "x", 0.5)  # a hit without document info
    db = FakeDb()
    assert expand_hits([plain], budget=200, top_n=3, fetch=db) == [plain] and db.calls == 0