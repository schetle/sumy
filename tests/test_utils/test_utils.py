# -*- coding: utf8 -*-

from __future__ import absolute_import
from __future__ import division, print_function, unicode_literals

import unittest

from sumy.utils import cached_property, get_stop_words, read_stop_words, ItemsCount
from ..utils import expand_resource_path


class TestUtils(unittest.TestCase):
    def test_ok_stop_words_language(self):
        stop_words = get_stop_words("french")
        self.assertTrue(len(stop_words) > 1, str(len(stop_words)))

    def test_missing_stop_words_language(self):
        self.assertRaises(LookupError, get_stop_words, "klingon")

    def test_ok_custom_stopwords_file(self):
        stop_words = read_stop_words(expand_resource_path("stopwords/language.txt"))
        self.assertEqual(len(stop_words), 4)

    def test_custom_stop_words_file_not_found(self):
        self.assertRaises(IOError, read_stop_words, expand_resource_path("stopwords/klingon.txt"))

    def test_percentage_items_count(self):
        count = ItemsCount("20%")
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0, 1])

        count = ItemsCount("100%")
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

        count = ItemsCount("50%")
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0, 1, 2, 3, 4])

        count = ItemsCount("30%")
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0, 1, 2])

        count = ItemsCount("35%")
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0, 1, 2])

    def test_float_items_count(self):
        count = ItemsCount(3.5)
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0, 1, 2])

        count = ItemsCount(True)
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [0])

        count = ItemsCount(False)
        returned = count([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(returned, [])

    def test_unsuported_items_count(self):
        count = ItemsCount("Hacker")
        self.assertRaises(ValueError, count, [])

    def test_unsupported_type_items_count_returns_none(self):
        # current behaviour: the ValueError is constructed but never raised
        self.assertIsNone(ItemsCount(None)([0, 1, 2]))
        self.assertIsNone(ItemsCount([1])([0, 1, 2]))

    def test_integer_items_count(self):
        self.assertEqual(ItemsCount(2)([0, 1, 2, 3]), [0, 1])
        self.assertEqual(ItemsCount("3")([0, 1, 2, 3]), [0, 1, 2])

    def test_percentage_returns_at_least_one_item(self):
        self.assertEqual(ItemsCount("1%")([0, 1, 2, 3]), [0])
        self.assertEqual(ItemsCount("0%")([0, 1, 2, 3]), [0])

    def test_items_count_repr(self):
        self.assertIn("20%", repr(ItemsCount("20%")))
        self.assertTrue(repr(ItemsCount("20%")).startswith("<ItemsCount: "))
        self.assertTrue(repr(ItemsCount(5)).startswith("<ItemsCount: 5"))

    def test_stop_words_returns_frozenset(self):
        self.assertIsInstance(get_stop_words("english"), frozenset)
        self.assertIsInstance(read_stop_words(expand_resource_path("stopwords/language.txt")), frozenset)

    def test_bundled_stop_words_languages(self):
        for language in ("czech", "english", "french", "german", "slovak"):
            self.assertTrue(len(get_stop_words(language)) > 1, language)

    def test_expand_resource_path(self):
        path = expand_resource_path("stopwords/english.txt")
        self.assertTrue(path.endswith("english.txt"))

    def test_cached_property_memoizes(self):
        class Sample(object):
            calls = 0

            @cached_property
            def value(self):
                Sample.calls += 1
                return Sample.calls

        sample = Sample()
        self.assertEqual(sample.value, 1)
        self.assertEqual(sample.value, 1)
        self.assertEqual(Sample.calls, 1)
        self.assertEqual(Sample().value, 2)
