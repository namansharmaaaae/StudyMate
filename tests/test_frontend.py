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


if __name__ == "__main__":
    unittest.main()
