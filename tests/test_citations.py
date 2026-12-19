from backend.services.rag.citations import attach_citations

SOURCES = [
    {"n": 1, "text": "We trained our models on one machine with 8 NVIDIA P100 GPUs for twelve hours."},
    {"n": 2, "text": "We used the Adam optimizer with beta1 = 0.9 and a warmup schedule."},
]


def test_cites_the_source_that_supports_each_sentence():
    out = attach_citations("The model was trained with the Adam optimizer.", SOURCES)
    assert out.endswith("[2].")
    out = attach_citations("It used 8 NVIDIA P100 GPUs. It used the Adam optimizer.", SOURCES)
    assert "GPUs [1]." in out and "optimizer [2]." in out


def test_existing_valid_citation_is_kept_and_invalid_one_dropped():
    assert attach_citations("It used Adam [2].", SOURCES) == "It used Adam [2]."
    assert "[7]" not in attach_citations("It used Adam [7].", SOURCES)
    assert attach_citations("A [1, 9].", SOURCES).count("[1]") == 1


def test_unsupported_sentence_and_refusals_are_left_alone():
    assert "[" not in attach_citations("Paris is the capital of France.", SOURCES)
    assert attach_citations("Not found in the paper.", SOURCES) == "Not found in the paper."
