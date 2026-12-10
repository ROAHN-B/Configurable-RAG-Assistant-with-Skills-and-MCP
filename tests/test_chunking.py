import pytest

from app.chunking import chunk_fixed, estimate_tokens
from app.parsing import Block


def _block(n_words, page=None, heading=None, start=0):
    return Block(" ".join(f"w{i}" for i in range(start, start + n_words)), page, heading, "text")


def test_window_size_and_overlap():
    # 130 tokens -> 100 words, 26 tokens -> 20 words overlap, so each step moves 80 words.
    chunks = chunk_fixed([_block(1000)], size_tokens=130, overlap_tokens=26)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert len(first) == 100
    assert second[0] == "w80"
    assert first[-20:] == second[:20]


def test_every_word_is_covered_and_indexes_are_sequential():
    chunks = chunk_fixed([_block(1000)], size_tokens=130, overlap_tokens=26)
    seen = {w for c in chunks for w in c.text.split()}
    assert seen == {f"w{i}" for i in range(1000)}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].text.split()[-1] == "w999"


def test_metadata_comes_from_first_word_block():
    blocks = [_block(60, 1, "Intro"), _block(60, 2, "Details", start=60)]
    chunks = chunk_fixed(blocks, size_tokens=130, overlap_tokens=26)  # 100-word windows
    assert (chunks[0].page, chunks[0].heading) == (1, "Intro")
    assert (chunks[1].page, chunks[1].heading) == (2, "Details")  # starts at word 80


def test_short_document_gives_one_chunk_and_empty_gives_none():
    assert len(chunk_fixed([_block(10)])) == 1
    assert chunk_fixed([]) == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_fixed([_block(10)], size_tokens=100, overlap_tokens=100)


def test_estimate_tokens():
    assert estimate_tokens("one two three four five") == 6


# --- semantic chunking -------------------------------------------------------------------
from app.chunking import chunk_semantic, split_sentences  # noqa: E402


def fake_embed(texts):
    """Topic vectors: sentences about 'cat' point one way, about 'tax' another."""
    return [[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts]


def sentences(topic, n, words=20):
    return " ".join(f"The {topic} sentence {i} " + "word " * words + "ends here." for i in range(n))


def text_block(text, page=1, heading="H", kind="text"):
    return Block(text, page, heading, kind)


def test_split_sentences_keeps_abbreviations():
    parts = split_sentences("Models (e.g., GPT) predict tokens. Then they append. P = 0.46 is shown.")
    assert parts == ["Models (e.g., GPT) predict tokens.", "Then they append.", "P = 0.46 is shown."]


def test_splits_at_topic_shift_with_one_sentence_overlap():
    block = text_block(sentences("cat", 3) + " " + sentences("tax", 3))
    chunks = chunk_semantic(
        [block], embed=fake_embed, min_tokens=30, max_tokens=500, percentile=90
    )
    assert len(chunks) == 2
    assert "tax" not in chunks[0].text
    assert chunks[1].text.startswith("The cat sentence 2")  # last sentence carried over
    assert "The tax sentence 0" in chunks[1].text


def test_heading_change_always_starts_a_new_chunk():
    blocks = [text_block(sentences("cat", 2), heading="A"), text_block(sentences("cat", 2), heading="B")]
    chunks = chunk_semantic(blocks, embed=fake_embed, min_tokens=30, max_tokens=500, percentile=90)
    assert [c.heading for c in chunks] == ["A", "B"]
    assert not chunks[1].text.startswith("The cat sentence 1")  # no overlap across headings


def test_min_tokens_prevents_tiny_chunks():
    block = text_block("The cat sat. The tax rose. The cat ran. The tax fell.")
    chunks = chunk_semantic([block], embed=fake_embed, min_tokens=200, max_tokens=500, percentile=50)
    assert len(chunks) == 1


def test_max_tokens_closes_a_chunk_without_a_topic_shift():
    block = text_block(sentences("cat", 10, words=40))  # about 55 tokens per sentence
    chunks = chunk_semantic([block], embed=fake_embed, min_tokens=30, max_tokens=150, percentile=90)
    assert len(chunks) > 1
    assert all(estimate_tokens(c.text) <= 150 for c in chunks)  # overlap is capped at a quarter of the limit


def test_table_is_its_own_chunk():
    table = text_block("| a | b |\n|---|---|\n| 1 | 2 |", kind="table")
    chunks = chunk_semantic(
        [text_block("The cat sat."), table, text_block("The cat ran.")],
        embed=fake_embed, min_tokens=30, max_tokens=500, percentile=90,
    )
    assert [c.text for c in chunks][1].startswith("| a | b |")
    assert len(chunks) == 3


def test_oversized_table_splits_between_rows_and_repeats_header():
    rows = "\n".join(f"| row{i} | " + "x " * 30 + "|" for i in range(20))
    table = text_block("| h1 | h2 |\n|---|---|\n" + rows, kind="table")
    chunks = chunk_semantic([table], embed=fake_embed, min_tokens=30, max_tokens=200, percentile=90)
    assert len(chunks) > 1
    assert all(c.text.startswith("| h1 | h2 |\n|---|---|") for c in chunks)
    assert all("row" in c.text for c in chunks)


def test_oversized_sentence_is_cut_on_word_boundaries():
    chunks = chunk_semantic(
        [text_block("The cat " + "word " * 600 + "end.")],
        embed=fake_embed, min_tokens=30, max_tokens=200, percentile=90,
    )
    assert len(chunks) > 1
    assert all(estimate_tokens(c.text) <= 200 + 10 for c in chunks)


def test_page_and_index_metadata():
    blocks = [text_block(sentences("cat", 2), page=3, heading="A"), text_block(sentences("tax", 2), page=4, heading="B")]
    chunks = chunk_semantic(blocks, embed=fake_embed, min_tokens=30, max_tokens=500, percentile=90)
    assert [(c.page, c.heading, c.index) for c in chunks] == [(3, "A", 0), (4, "B", 1)]


def test_empty_and_invalid_input():
    assert chunk_semantic([], embed=fake_embed, min_tokens=30, max_tokens=500, percentile=90) == []
    with pytest.raises(ValueError):
        chunk_semantic([text_block("x.")], embed=fake_embed, min_tokens=500, max_tokens=500, percentile=90)


def test_no_words_are_lost():
    block = text_block(sentences("cat", 4) + " " + sentences("tax", 4))
    chunks = chunk_semantic([block], embed=fake_embed, min_tokens=30, max_tokens=120, percentile=90)
    original = set(block.text.split())
    assert original <= {w for c in chunks for w in c.text.split()}


def test_fixed_chunk_records_first_and_last_page():
    blocks = [_block(60, 1, "A"), _block(60, 2, "A", start=60)]
    chunk = chunk_fixed(blocks, size_tokens=130, overlap_tokens=26)[0]  # 100 words across both
    assert (chunk.page, chunk.page_end) == (1, 2)


def test_semantic_chunk_spanning_a_page_break_records_the_range():
    blocks = [text_block(sentences("cat", 2), page=10, heading="A"), text_block(sentences("cat", 2), page=11, heading="A")]
    chunks = chunk_semantic(blocks, embed=fake_embed, min_tokens=30, max_tokens=700, percentile=100)
    assert len(chunks) == 1
    assert (chunks[0].page, chunks[0].page_end) == (10, 11)


def test_single_page_chunk_has_equal_start_and_end():
    chunks = chunk_semantic([text_block(sentences("cat", 2), page=4)], embed=fake_embed, min_tokens=30, max_tokens=700, percentile=90)
    assert (chunks[0].page, chunks[0].page_end) == (4, 4)