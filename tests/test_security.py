import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import app as appmod
from auth import AuthDB
import tempfile

class TestSecurity(unittest.TestCase):
    def test_rate_limit(self):
        appmod._rate.clear()
        for _ in range(3):
            self.assertFalse(appmod._rate_limited("forgot:x@y.z", 3))
        self.assertTrue(appmod._rate_limited("forgot:x@y.z", 3))

    def test_reset_deletes_sessions(self):
        with tempfile.TemporaryDirectory() as d:
            db = AuthDB(Path(d))
            user = db.register("a@b.c", "Password123!", "A")
            token = db.create_session(user["id"])
            self.assertIsNotNone(db.user_for_token(token))
            code = db.create_otp("a@b.c")
            self.assertTrue(db.reset_with_otp("a@b.c", code, "NewPassword123!"))
            self.assertIsNone(db.user_for_token(token))

    def test_otp_is_six_digits(self):
        with tempfile.TemporaryDirectory() as d:
            db = AuthDB(Path(d))
            db.register("a@b.c", "Password123!", "A")
            code = db.create_otp("a@b.c")
            self.assertRegex(code, r"^\d{6}$")

    def test_verify_otp_and_user_exists(self):
        with tempfile.TemporaryDirectory() as d:
            db = AuthDB(Path(d))
            self.assertFalse(db.user_exists("a@b.c"))
            db.register("a@b.c", "Password123!", "A")
            self.assertTrue(db.user_exists("A@B.C"))
            code = db.create_otp("a@b.c")
            self.assertTrue(db.verify_otp("a@b.c", code))
            # Verifying must not consume the code: reset still works.
            self.assertTrue(db.verify_otp("a@b.c", code))
            self.assertFalse(db.verify_otp("a@b.c", "000000" if code != "000000" else "111111"))
            self.assertTrue(db.reset_with_otp("a@b.c", code, "NewPassword123!"))
            self.assertFalse(db.verify_otp("a@b.c", code))

    def test_weak_password_rejected(self):
        from auth import AuthError, validate_password
        for weak in ["short1!", "alllowercase1!", "ALLUPPERCASE1!",
                     "NoNumberHere!", "NoSpecial123", "ThisPasswordIsWayTooLong1!"]:
            with self.assertRaises(AuthError):
                validate_password(weak)
        validate_password("StrongPass1!")  # must not raise
        with tempfile.TemporaryDirectory() as d:
            db = AuthDB(Path(d))
            with self.assertRaises(AuthError):
                db.register("a@b.c", "weakpassword", "A")

if __name__ == "__main__":
    unittest.main()
