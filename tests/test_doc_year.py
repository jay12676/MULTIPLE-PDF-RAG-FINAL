"""
Tests for app/reasoning/doc_year.py (how the timeline decides a document's year).

Needs nothing but Python, run from the project root:

    python -m unittest tests.test_doc_year -v

The sample texts are taken from real documents (a book's copyright page, a conference
slide deck's first slide) so the tests cover the traps the detector was built for.
"""
import unittest

from app.reasoning.doc_year import detect_year

NOW = 2026

# A book's copyright page: FOUR different years, only one is the edition year.
BOOK_COPYRIGHT = """CAMBRIDGE UNIVERSITY PRESS
Cambridge, New York, Melbourne, Madrid, Cape Town, Singapore,
www.cambridge.org
Information on this title: www.cambridge.org/9780521895606
\u00a9 Judea Pearl 2000, 2009
This publication is in copyright. Subject to statutory exception
First published 2000
8th printing 2008
Second edition 2009
Printed in the United States of America
ISBN 0-521-77362-8 (hardback)
2000
ISBN 978-0-521-89560-6 Hardback"""

# The same book's page 3: only award years, no publication year at all.
BOOK_AWARD_PAGE = """Second Edition
Research Excellence Award for 1999, the London School of Economics Lakatos
Award for 2001, and the ACM Alan Newell Award for 2004. In 2008, he received
the Rumelhart Prize."""

SLIDE_ONE = """EGU21-8259, updated on 25 Jun 2021
https://doi.org/10.5194/egusphere-egu21-8259
EGU General Assembly 2021
\u00a9 Author(s) 2021. This work is distributed under
Gerhardus, Andreas and Runge, Jakob (2020). High-recall causal discovery for autocorrelated time
proceedings (NeurIPS 2020)."""


class DetectYearTests(unittest.TestCase):

    def test_book_uses_the_edition_year_not_the_first_or_printing_year(self):
        g = detect_year("Causality.pdf", {6: BOOK_COPYRIGHT}, now_year=NOW)
        self.assertEqual(g.year, 2009)               # not 2000 (first published) or 2008 (8th printing)
        self.assertEqual(g.confidence, "high")
        self.assertEqual(g.source, "copyright notice")
        self.assertIn("2009", g.evidence)

    def test_file_name_agrees_with_the_book(self):
        g = detect_year("Pearl_2009_Causality.pdf", {6: BOOK_COPYRIGHT}, now_year=NOW)
        self.assertEqual(g.year, 2009)

    def test_reprint_year_is_ignored(self):
        g = detect_year("x.pdf", {2: "First published 2000. 10th printing 2012"}, now_year=NOW)
        self.assertEqual(g.year, 2000)

    def test_award_years_do_not_beat_the_file_name(self):
        g = detect_year("Pearl_2009_Causality.pdf", {3: BOOK_AWARD_PAGE}, now_year=NOW)
        self.assertEqual(g.year, 2009)
        self.assertEqual(g.source, "file name")
        self.assertEqual(g.confidence, "medium")

    def test_award_only_text_is_undated_rather_than_a_guess(self):
        """Award years (1999, 2001, 2004, 2008) say nothing about when the book was published."""
        g = detect_year("Causality.pdf", {3: BOOK_AWARD_PAGE}, now_year=NOW)
        self.assertIsNone(g.year)
        self.assertEqual(g.label, "Undated")

    def test_slide_deck_first_slide(self):
        g = detect_year("LPCMCI_Causal_Discovery.pdf", {1: SLIDE_ONE}, now_year=NOW)
        self.assertEqual(g.year, 2021)                 # not 2020, which is only a citation
        self.assertEqual(g.confidence, "high")

    def test_cited_years_on_page_one_do_not_win(self):
        text = "Smith et al. (2015) showed this. See also [3] 2016.\n\u00a9 Author(s) 2021."
        self.assertEqual(detect_year("p.pdf", {1: text}, now_year=NOW).year, 2021)

    def test_third_party_copyright_credit_is_not_the_publication_year(self):
        credit = "Copyright 1995, with permission from Oxford University Press."
        g = detect_year("notes.pdf", {5: credit}, now_year=NOW)
        self.assertIsNone(g.year)

    def test_later_page_copyright_loses_to_the_first_page(self):
        pages = {1: "\u00a9 Author(s) 2021.", 8: "Figure 3. \u00a9 2015 Elsevier"}
        self.assertEqual(detect_year("p.pdf", pages, now_year=NOW).year, 2021)

    def test_received_date_line(self):
        g = detect_year("p.pdf", {1: "Received: 12 March 2019"}, now_year=NOW)
        self.assertEqual(g.year, 2019)

    def test_pdf_date_is_only_a_last_resort_and_is_flagged(self):
        g = detect_year("Causality.pdf", {1: "no years here"}, pdf_date="D:20130226111311Z", now_year=NOW)
        self.assertEqual(g.year, 2013)
        self.assertEqual(g.confidence, "low")
        self.assertIn("PDF file date", g.source)

    def test_no_signals_means_undated_never_the_upload_year(self):
        g = detect_year("notes.pdf", {1: "Some text with no dates at all."}, now_year=NOW)
        self.assertIsNone(g.year)
        self.assertEqual(g.label, "Undated")
        self.assertEqual(g.confidence, "none")

    def test_empty_inputs_never_raise(self):
        self.assertIsNone(detect_year("", {}, now_year=NOW).year)
        self.assertIsNone(detect_year(None, {1: None}, pdf_date=None, now_year=NOW).year)

    def test_impossible_years_are_ignored(self):
        self.assertIsNone(detect_year("x.pdf", {1: "\u00a9 2099 Someone"}, now_year=NOW).year)
        self.assertIsNone(detect_year("x_1850.pdf", {}, now_year=NOW).year)

    def test_isbns_and_dois_are_not_years(self):
        text = "ISBN 0-521-77362-8 doi 10.5194/egusphere-egu21-8259 ISBN 978-0-521-89560-6"
        self.assertIsNone(detect_year("x.pdf", {1: text}, now_year=NOW).year)

    def test_arxiv_id_in_file_name_is_not_a_year(self):
        self.assertIsNone(detect_year("2010.12345.pdf", {}, now_year=NOW).year)

    def test_pages_far_into_the_document_are_ignored(self):
        self.assertIsNone(detect_year("x.pdf", {40: "\u00a9 2015 Elsevier"}, now_year=NOW).year)


if __name__ == "__main__":
    unittest.main(verbosity=2)
