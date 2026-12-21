"""Tests for app/reasoning/doc_sampling.py (which passages the timeline reads).

Needs nothing but Python. Run from the project root:
    python -m unittest tests.test_doc_sampling -v
"""
import unittest

from app.reasoning.doc_sampling import sample_passages

BODY = ("The estimator is consistent whenever the adjustment set blocks every back door path "
        "between treatment and outcome, and it remains valid under the stated assumptions. ")


def _page(n, tag="body"):
    return (n, f"{tag} {n} " + BODY)


def _book(pages=200):
    return [_page(n) for n in range(1, pages + 1)]


class SamplingTests(unittest.TestCase):

    def test_spread_covers_the_whole_document(self):
        got = sample_passages(_book(300), k=8)
        pages = [p for p, _ in got]
        self.assertEqual(len(pages), 8)
        self.assertEqual(pages, sorted(pages))
        self.assertGreater(pages[0], 15)          # front matter skipped (5% of 300)
        self.assertGreater(pages[-1], 280)        # reaches the end
        gaps = [b - a for a, b in zip(pages, pages[1:])]
        self.assertLess(max(gaps), 2 * min(gaps) + 5)   # roughly even

    def test_long_document_skips_front_matter(self):
        rows = [(n, "Praise for this book " + "wonderful brilliant landmark " * 12) for n in range(1, 11)]
        rows += [_page(n) for n in range(11, 201)]
        # praise pages 1-10 are inside the first 5% (10 of 200 pages)
        self.assertTrue(all(p > 10 for p, _ in sample_passages(rows)))

    def test_short_document_uses_all_pages(self):
        got = sample_passages([_page(n) for n in range(1, 11)], k=8)
        self.assertEqual(got[0][0], 1)

    def test_few_passages_are_all_returned(self):
        got = sample_passages([_page(1), _page(2), _page(3)], k=8)
        self.assertEqual([p for p, _ in got], [1, 2, 3])

    def test_reference_list_and_contents_are_skipped(self):
        refs = ("References " + " ".join(
            f"Smith {1990 + i}. A study of things. Journal of Stuff, Vol. {i}, pp. {i}-{i + 9}. Springer Press."
            for i in range(14)))
        toc = "Contents " + " ".join(f"{c}.{s} Section Title {c}{s} ........ {c * 10 + s}"
                                     for c in range(1, 6) for s in range(1, 4))
        rows = [_page(n) for n in range(1, 101)] + [(101, refs), (102, toc)]
        pages = [p for p, _ in sample_passages(rows)]
        self.assertNotIn(101, pages)
        self.assertNotIn(102, pages)

    def test_page_with_a_reference_chunk_is_dropped_whole(self):
        refs = "References " + "Smith 1990 J. Stuff Vol. 3 pp. 4 Springer Press. " * 12
        tail = ("Pearl, 1999 J. Pearl. A note on things. Pearl and Verma, 1991 J. Pearl. More notes. "
                "Verma, 1990 T. Verma. Further notes on the topic. Spirtes, 1993 P. Spirtes. And again. ") * 2
        rows = [_page(n) for n in range(1, 100)] + [(100, refs), (100, tail)]
        self.assertNotIn(100, [p for p, _ in sample_passages(rows)])

    def test_author_year_dense_chunk_is_skipped_even_alone(self):
        tail = ("Pearl, 1999 J. Pearl. A note on things. Pearl and Verma, 1991 J. Pearl. More notes. "
                "Verma, 1990 T. Verma. Further notes on the topic. Spirtes, 1993 P. Spirtes. And again. " * 2)
        rows = [_page(n) for n in range(1, 60)] + [(60, tail)]
        self.assertNotIn(60, [p for p, _ in sample_passages(rows)])

    def test_back_of_book_index_is_skipped(self):
        index = "Index " + " ".join(f"term{i}, {i}, {i * 3}, {i * 7}," for i in range(30))
        rows = [_page(n) for n in range(1, 100)] + [(100, index)]
        self.assertNotIn(100, [p for p, _ in sample_passages(rows)])

    def test_prose_that_cites_a_few_papers_is_kept(self):
        prose = BODY + "This follows Pearl (1995) and was extended by Spirtes (1993). " + BODY
        got = sample_passages([(1, prose), (2, prose), (3, prose)])
        self.assertEqual(len(got), 3)

    def test_slide_titles_and_captions_are_skipped(self):
        rows = [(n, "Results") for n in range(1, 30)] + [_page(30), _page(31)]
        self.assertEqual([p for p, _ in sample_passages(rows)], [30, 31])

    def test_passages_are_clipped_at_a_word_boundary(self):
        got = sample_passages([(1, "alpha " * 400)], max_chars=100)
        text = got[0][1]
        self.assertLessEqual(len(text), 102)
        self.assertTrue(text.endswith("…"))
        self.assertNotIn("alph…", text)

    def test_empty_and_degenerate_inputs(self):
        self.assertEqual(sample_passages([]), [])
        self.assertEqual(sample_passages([(1, "")]), [])
        self.assertEqual(sample_passages([_page(1)], k=0), [])
        self.assertEqual(len(sample_passages(_book(50), k=1)), 1)

    def test_deterministic(self):
        self.assertEqual(sample_passages(_book(120)), sample_passages(list(reversed(_book(120)))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
