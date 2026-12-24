"""
Tests for frontend/formatting.py (how an answer is rendered in the chat bubble).

Needs nothing but Python, run from the project root:

    python -m unittest tests.test_answer_format -v
"""
import re
import unittest

from frontend.formatting import format_answer, scan_notice, scan_summary, short_name, trim_partial


def _visible(html: str) -> str:
    """The text a reader sees: tags removed."""
    return re.sub(r"<[^>]+>", "", html)


class AnswerFormatTests(unittest.TestCase):

    def test_italic_asterisks_become_italics(self):
        out = format_answer("Pearl's *Causality* is a treatise.")
        self.assertIn("<i>Causality</i>", out)
        self.assertNotIn("*", out)

    def test_bold_and_italic_together(self):
        out = format_answer("**Scope** and *purpose* of the book")
        self.assertIn("<b>Scope</b>", out)
        self.assertIn("<i>purpose</i>", out)
        self.assertNotIn("*", out)

    def test_star_and_dash_bullets_become_a_list(self):
        for text in ("* one\n* two\n* three", "- one\n- two\n- three"):
            out = format_answer(text)
            self.assertEqual(out.count("<li"), 3, text)
            self.assertEqual(out.count("<ul"), 1)
            self.assertEqual(_visible(out), "onetwothree")

    def test_heading_line_followed_directly_by_bullets(self):
        out = format_answer("**Scope and purpose**  \n- first point [2].\n- second point [3].")
        self.assertIn("<b>Scope and purpose</b>", out)
        self.assertEqual(out.count("<li"), 2)
        self.assertNotIn("- ", _visible(out))

    def test_nested_lists_are_balanced(self):
        out = format_answer("1. **Start** here\n2. Then test\n   * size 0\n   * size 1\n3. Finish")
        self.assertEqual(out.count("<li"), 5)
        self.assertEqual(out.count("<ol"), 1)
        self.assertEqual(out.count("<ul"), 1)
        for tag in ("ul", "ol", "li"):
            self.assertEqual(out.count(f"<{tag}"), out.count(f"</{tag}>"), tag)
        self.assertNotIn("*", out)

    def test_numbered_list_split_by_a_blank_line_keeps_its_numbers(self):
        out = format_answer("1. first\n\n2. second\n\n3. third")
        self.assertIn('start="2"', out)
        self.assertIn('start="3"', out)
        self.assertNotIn('start="1"', out)

    def test_hash_headings(self):
        out = format_answer("## Summary\nText here")
        self.assertNotIn("#", out)
        self.assertIn("Summary", out)

    def test_latex_becomes_readable_text(self):
        out = format_answer(r"A set \(Z\) d-separates \(X\) from \(Y\) when \(i\rightarrow m\leftarrow j\).")
        vis = _visible(out)
        self.assertNotIn("\\", out)
        self.assertIn("i → m ← j", vis)
        self.assertIn("A set Z d-separates X from Y", vis)

    def test_conditional_independence_symbol_and_subscripts(self):
        out = format_answer(r"If \(a \perp\!\!\!\perp b \mid S_{ab}\) then delete the edge.")
        self.assertIn("⫫", out)
        self.assertIn("<sub>ab</sub>", out)
        self.assertNotIn("\\", out)
        self.assertNotIn("perp", out)

    def test_math_keeps_its_own_asterisk_and_underscores(self):
        out = format_answer(r"The optimum \(X^*\) and \(a_i * b_i\) are fine, and *this* is italic.")
        self.assertIn("<sup>*</sup>", out)
        self.assertIn("a<sub>i</sub> * b<sub>i</sub>", out)
        self.assertIn("<i>this</i>", out)

    def test_display_math_and_fractions(self):
        out = format_answer("Result:\n\\[ \\frac{a+b}{2} \\leq \\alpha \\]\ndone")
        self.assertNotIn("\\", out)
        self.assertIn("(a+b)/2 ≤ α", _visible(out))

    def test_html_is_escaped_so_nothing_can_be_injected(self):
        out = format_answer("<script>alert(1)</script> **x** <img src=x onerror=alert(1)>")
        self.assertNotIn("<script", out)
        self.assertNotIn("<img", out)
        self.assertIn("&lt;script&gt;", out)
        self.assertIn("<b>x</b>", out)

    def test_math_cannot_inject_html_either(self):
        out = format_answer(r"\(<b onmouseover=alert(1)>x</b>\)")
        self.assertNotIn("<b onmouseover", out)

    def test_citation_markers_stay_as_superscripts(self):
        out = format_answer("Claim one [1]. Claim two [2, 3]. Both [4][5].")
        self.assertEqual(out.count('<sup style="color:#00D4FF'), 4)
        vis = _visible(out)
        for marker in ("[1]", "[2, 3]", "[4]", "[5]"):
            self.assertIn(marker, vis)

    def test_unmatched_asterisks_are_removed_but_real_ones_stay(self):
        self.assertNotIn("*", format_answer("*Causality is hard"))
        self.assertNotIn("*", format_answer("the term Causality* appears"))
        self.assertIn("2 * 3", format_answer("compute 2 * 3 here"))

    def test_output_is_one_line_with_no_blank_lines(self):
        out = format_answer("Para one.\n\nPara two.\n\n* a\n* b\n\n1. x\n2. y")
        self.assertNotIn("\n", out)

    def test_paragraphs_and_line_breaks(self):
        out = format_answer("line one\nline two\n\nsecond paragraph")
        self.assertIn("line one<br>line two", out)
        self.assertEqual(out.count("<div"), 2)

    def test_empty_and_odd_input_never_raise(self):
        self.assertEqual(format_answer(""), "")
        self.assertEqual(format_answer(None), "")
        for odd in ("*", "**", "* ", "\\(", "\\(\\)", "[", "[1", "`", "1.", "#", "\\[ \\]", "\ue000 0 \ue001"):
            format_answer(odd)

    def test_real_model_answers_have_no_stray_markup(self):
        """Answers saved from the live model (skipped if the sample files are not present)."""
        import glob
        import os
        folder = os.environ.get("ANSWER_SAMPLES", "")
        files = glob.glob(os.path.join(folder, "answer*.md")) if folder else []
        if not files:
            self.skipTest("set ANSWER_SAMPLES to a folder of answer*.md files")
        for path in files:
            with open(path, encoding="utf-8") as f:
                out = format_answer(f.read())
            vis = _visible(out)
            self.assertNotIn("\\(", vis, path)
            self.assertNotIn("\\)", vis, path)
            self.assertNotIn("\\", vis, path)
            self.assertNotRegex(vis, r"(?<!\w)\*|\*(?!\w)", path)
            self.assertNotIn("**", vis, path)
            self.assertNotRegex(out, r"(?m)^\s*[*-] ", path)
            for tag in ("ul", "ol", "li", "div"):
                self.assertEqual(out.count(f"<{tag}"), out.count(f"</{tag}>"), f"{path} {tag}")


class DollarMathTests(unittest.TestCase):
    """Math written as $X^{1}$ (the image model's style) shows like \\(X^{1}\\)."""

    def test_dollar_math_renders_like_backslash_math(self):
        self.assertEqual(format_answer(r"series $X^{1}$ here"), format_answer(r"series \(X^{1}\) here"))

    def test_slide_answer_has_no_raw_dollars(self):
        out = format_answer(r"Variables $X^{1}$, $X^{2}$ at times $t-2$, $t-1$, $t$ with $a_i \perp b$.")
        vis = _visible(out)
        self.assertNotIn("$", vis)
        self.assertNotIn("\\", vis)
        self.assertIn("X<sup>1</sup>", out)
        self.assertIn("a<sub>i</sub>", out)
        self.assertIn("t-2", vis)

    def test_minus_written_as_a_special_hyphen(self):
        """The model writes $t‑2$ with a non-breaking hyphen (U+2011) and sometimes an en dash."""
        for text in ("**$t\u20112$, $t\u20111$, $t$**", "$t\u20132$", "$t\u22122$"):
            self.assertNotIn("$", _visible(format_answer(text)), ascii(text))

    def test_display_dollars(self):
        out = format_answer("Result:\n$$ \\frac{a+b}{2} \\leq \\alpha $$\ndone")
        self.assertNotIn("$", _visible(out))
        self.assertIn("(a+b)/2 ≤ α", _visible(out))

    def test_money_is_left_alone(self):
        for text in ("It costs $5 and $10.", "Between $5-$10 per unit.", "A $1,000 fee or $2,500 total.",
                     "Prices: $5, $10, $15.", "Pay $5 now, then $ 10 later.", "US$5 and US$10."):
            self.assertEqual(_visible(format_answer(text)), text, text)

    def test_words_between_dollars_are_not_math(self):
        text = "The $ sign and the $ symbol."
        self.assertEqual(_visible(format_answer(text)), text)
        self.assertEqual(_visible(format_answer("I have $two dollars$ left")), "I have $two dollars$ left")

    def test_underscores_inside_dollar_math_are_not_italics(self):
        out = format_answer(r"Use $x_1 * y_1$ and *this* word.")
        self.assertIn("x<sub>1</sub> * y<sub>1</sub>", out)
        self.assertIn("<i>this</i>", out)

    def test_dollar_math_cannot_inject_html(self):
        out = format_answer("$<b onmouseover=alert(1)>x^2</b>$")
        self.assertNotIn("<b onmouseover", out)

    def test_odd_dollar_input_never_raises(self):
        for odd in ("$", "$$", "$$$", "$x", "x$", "$$x", "$ $", "$^$", "$\\$"):
            format_answer(odd)
            trim_partial(odd)


class PartialStreamTests(unittest.TestCase):
    """Text that is still being written must never flash raw symbols."""

    def test_unfinished_inline_formula_is_cut(self):
        self.assertEqual(trim_partial("A and B are independent \\(a \\perp"), "A and B are independent ")

    def test_finished_formula_is_kept(self):
        t = "so \\(a \\perp b\\) holds"
        self.assertEqual(trim_partial(t), t)

    def test_unfinished_display_formula_is_cut(self):
        self.assertEqual(trim_partial("result: \\[x = "), "result: ")

    def test_unfinished_citation_marker_is_cut(self):
        self.assertEqual(trim_partial("as shown [2, "), "as shown ")
        self.assertEqual(trim_partial("as shown ["), "as shown ")
        self.assertEqual(trim_partial("as shown [2]"), "as shown [2]")

    def test_trailing_backslash_is_cut(self):
        self.assertEqual(trim_partial("value \\"), "value ")

    def test_unfinished_dollar_formula_is_cut(self):
        self.assertEqual(trim_partial("times $t-2$, $t-"), "times $t-2$, ")
        self.assertEqual(trim_partial("series $X^{1"), "series ")
        self.assertEqual(trim_partial("result:\n$$ \\frac{a"), "result:\n")
        self.assertEqual(trim_partial("so $X^{1}$"), "so $X^{1}$")

    def test_money_while_streaming_is_kept(self):
        self.assertEqual(trim_partial("It costs $5"), "It costs $5")
        self.assertEqual(trim_partial("It costs $5 and $10"), "It costs $5 and $10")

    def test_every_prefix_of_a_dollar_answer_shows_no_raw_formula(self):
        answer = r"Variables $X^{1}$ and $X^{2}$ at $t-2$ [1]."
        for i in range(len(answer) + 1):
            vis = _visible(format_answer(trim_partial(answer[:i])))
            self.assertNotIn("^", vis, answer[:i])
            self.assertNotIn("{", vis, answer[:i])

    def test_plain_text_and_empty_unchanged(self):
        self.assertEqual(trim_partial("Plain text."), "Plain text.")
        self.assertEqual(trim_partial(""), "")

    def test_every_prefix_of_a_real_answer_renders_without_raw_latex(self):
        answer = "Two nodes are d-separated if \\(a \\perp\\!\\!\\!\\perp b \\mid S\\) [1, 2] and *also* **this**."
        for i in range(len(answer) + 1):
            vis = _visible(format_answer(trim_partial(answer[:i])))
            self.assertNotIn("\\(", vis, answer[:i])
            self.assertNotIn("\\[", vis, answer[:i])


class ShortNameTests(unittest.TestCase):
    """File names must fit one sidebar line without breaking mid-word."""

    def test_short_names_are_unchanged(self):
        self.assertEqual(short_name("report.pdf"), "report.pdf")
        self.assertEqual(short_name("a" * 22), "a" * 22)

    def test_long_name_keeps_start_and_extension(self):
        out = short_name("LPCMCI_Causal_Discovery_in_Time_Series_with_Latent.pdf")
        self.assertEqual(out, "LPCMCI_Caus…Latent.pdf")
        self.assertLessEqual(len(out), 22)
        self.assertTrue(out.endswith(".pdf"))

    def test_never_longer_than_the_limit(self):
        for limit in (15, 22, 24, 40):
            for n in (5, 22, 23, 60, 200):
                name = "x" * n + ".pdf"
                out = short_name(name, limit)
                # fits when it already did, otherwise is cut to exactly the limit
                self.assertEqual(len(out), min(len(name), limit), (limit, n))

    def test_empty_and_none(self):
        self.assertEqual(short_name(""), "")
        self.assertEqual(short_name(None), "")


class ScanNoticeTests(unittest.TestCase):
    """A scan that could not finish must never read like "nothing found"."""

    def test_complete_scan_has_no_warning(self):
        s = {"scanned": True, "checks_total": 8, "checks_failed": 0, "reason": ""}
        self.assertEqual(scan_notice(s), "")

    def test_never_scanned_or_empty_status_has_no_warning(self):
        self.assertEqual(scan_notice({}), "")
        self.assertEqual(scan_notice(None), "")
        self.assertEqual(scan_notice({"scanned": False, "checks_failed": 3}), "")

    def test_daily_limit_message(self):
        n = scan_notice({"scanned": True, "checks_total": 8, "checks_failed": 8, "reason": "rate_limit_daily"})
        self.assertIn("8 of 8", n)
        self.assertIn("daily request limit", n)
        self.assertIn("may be missing contradictions", n)
        self.assertIn("kept", n)

    def test_minute_limit_and_error_messages_differ(self):
        busy = scan_notice({"scanned": True, "checks_total": 8, "checks_failed": 2, "reason": "rate_limit"})
        err = scan_notice({"scanned": True, "checks_total": 8, "checks_failed": 2, "reason": "error"})
        self.assertIn("too busy", busy)
        self.assertIn("error", err)
        self.assertNotEqual(busy, err)

    def test_unknown_reason_still_warns(self):
        self.assertIn("could not run", scan_notice({"scanned": True, "checks_total": 4, "checks_failed": 1, "reason": "weird"}))

    def test_summary_line(self):
        s = {"scanned": True, "checks_total": 8, "checks_failed": 3, "scanned_at": "2026-12-21T11:20:05.123"}
        self.assertEqual(scan_summary(s), "Last scan: 5 of 8 passage comparisons completed (2026-12-21 11:20 UTC).")
        self.assertEqual(scan_summary({"scanned": False}), "")
        self.assertEqual(scan_summary({"scanned": True, "checks_total": 4, "checks_failed": 0}),
                         "Last scan: 4 of 4 passage comparisons completed.")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TableTests(unittest.TestCase):
    MD = ("Intro line.\n\n| Aspect | A | B |\n|---|---|---|\n| Focus | fraud [1] | graphs |\n"
          "| Result | F1 0.71 | n/a |\n\nIn short: different.")

    def test_table_is_rendered_not_raw_pipes(self):
        from frontend.formatting import format_answer
        out = format_answer(self.MD)
        self.assertEqual(out.count("<tr>"), 3)          # header + 2 rows, separator dropped
        self.assertIn("<th", out); self.assertIn("<td", out)
        self.assertNotIn("|---", out); self.assertNotIn("| Aspect", out)
        self.assertIn("Intro line.", out); self.assertIn("In short: different.", out)
        self.assertIn("<sup", out)                       # citation inside a cell still works

    def test_table_without_separator_and_uneven_rows(self):
        from frontend.formatting import format_answer
        out = format_answer("| a | b |\n| c |")
        self.assertEqual(out.count("<tr>"), 2); self.assertEqual(out.count("<td"), 4)

    def test_cells_are_escaped(self):
        from frontend.formatting import format_answer
        out = format_answer("| x |\n|---|\n| <script>alert(1)</script> |")
        self.assertNotIn("<script>", out)

    def test_single_pipe_in_prose_is_not_a_table(self):
        from frontend.formatting import format_answer
        self.assertNotIn("<table", format_answer("Use a | b to mean or."))
