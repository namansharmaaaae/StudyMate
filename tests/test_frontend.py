"""Frontend regressions that only show up in the browser.

The admin dashboard survived logout: showAuth hid home/app but not
the admin view, so user emails stayed readable on top of the dark
login background (reported 2026-12-28 with a screenshot).
"""
import re
import unittest
from pathlib import Path

HTML = (Path(__file__).parent.parent / "static" / "index.html").read_text()


def function_body(name):
    match = re.search(
        r"(?:async )?function " + name + r"\([^)]*\)\{(.*?)\n\}",
        HTML, re.S)
    assert match, f"{name} not found"
    return match.group(1)


class TestLogoutClearsAdmin(unittest.TestCase):
    def test_show_auth_hides_and_clears_admin(self):
        body = function_body("showAuth")
        self.assertIn("$('view-admin').hidden = true", body)
        self.assertIn("$('view-shared').hidden = true", body)
        for element in ("admin-totals", "admin-users", "admin-obs"):
            self.assertIn(f"$('{element}').innerHTML = ''", body)

    def test_show_admin_clears_stale_data(self):
        body = function_body("showAdmin")
        self.assertIn("$('view-shared').hidden = true", body)
        # Cleared once before the fetch and again on the error path.
        self.assertGreaterEqual(
            body.count("$('admin-users').innerHTML = ''"), 2)


class TestDrawerAndFooter(unittest.TestCase):
    def test_drawer_lives_outside_the_panel(self):
        # Inside the animated panel, position:fixed is trapped and the
        # drawer renders as a card pushing into the chat (2026-12-28).
        self.assertGreater(HTML.index('id="drawer"'),
                           HTML.index("</main>"))
        self.assertIn(".drawer{visibility:hidden", HTML)
        self.assertIn(".drawer.open{visibility:visible", HTML)

    def test_corner_nav_full_and_composer_never_flickers(self):
        # Hover-minimised nav was reverted at his request; the nav
        # stays full and the composer stack keeps clear of it.
        self.assertNotIn("max-width:76px", HTML)
        self.assertIn("calc(100% - 470px)", HTML)
        # Focus must not scale the fixed composer (it replaced the
        # centring transform and made the box jump/flicker).
        self.assertIn(
            'body[data-page="ask"] .composer:focus-within{\n'
            '      transform:none;padding:10px 14px}', HTML)
        # Streaming bubble swaps in place, never remove + re-add.
        self.assertIn("replaceChild(div, replaceEl)", HTML)

    def test_read_aloud_and_clear_live_with_composer(self):
        actions = HTML.index('class="composer-actions"')
        self.assertGreater(HTML.index('id="speak-toggle"'), actions)
        self.assertGreater(HTML.index('id="clear-btn"'), actions)

    def test_ask_page_has_no_page_footer(self):
        self.assertIn('body[data-page="ask"] footer{display:none}',
                      HTML)


if __name__ == "__main__":
    unittest.main()
