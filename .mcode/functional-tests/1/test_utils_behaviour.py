import pytest
from sumy.utils import (cached_property, expand_resource_path, get_stop_words,
                        read_stop_words, ItemsCount)


def test_get_stop_words_english():
    words = get_stop_words("english")
    assert isinstance(words, frozenset)
    assert "the" in words


def test_get_stop_words_missing_language():
    with pytest.raises(LookupError):
        get_stop_words("klingon")


def test_read_stop_words_file(tmp_path):
    f = tmp_path / "sw.txt"
    f.write_bytes(b"foo\nbar \n")
    r = read_stop_words(str(f))
    assert r == frozenset(["foo", "bar"])


def test_expand_resource_path():
    p = expand_resource_path("stopwords/english.txt")
    assert p.endswith("english.txt")
    import os
    assert os.path.exists(p)


def test_items_count_percentage():
    assert ItemsCount("50%")(list(range(10))) == list(range(5))


def test_items_count_percentage_min_one():
    assert ItemsCount("1%")(list(range(10))) == [0]


def test_items_count_int_and_float_and_str():
    s = list(range(10))
    assert ItemsCount(3)(s) == [0, 1, 2]
    assert ItemsCount(2.7)(s) == [0, 1]
    assert ItemsCount("4")(s) == [0, 1, 2, 3]


def test_items_count_unsupported_none():
    assert ItemsCount(None)([1, 2]) is None
    assert ItemsCount([1])([1, 2]) is None


def test_cached_property_memoizes():
    class A(object):
        calls = 0

        @cached_property
        def v(self):
            A.calls += 1
            return [1]
    a = A()
    assert a.v is a.v
    assert A.calls == 1
    assert A().v is not a.v


def test_package_summarizers():
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lsa import LsaSummarizer
    from sumy.summarizers.lex_rank import LexRankSummarizer
    from sumy.nlp.stemmers import Stemmer
    import sumy.models.tf
    text = ("Cats are small animals. Dogs are loyal animals. Cats chase mice at night. "
            "Dogs chase cats in the yard. Birds fly in the sky. Fish swim in the sea.")
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    for S in (LsaSummarizer, LexRankSummarizer):
        s = S(Stemmer("english"))
        s.stop_words = get_stop_words("english")
        out = s(parser.document, 2)
        assert len(out) == 2
