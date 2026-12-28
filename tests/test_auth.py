"""Multi-user auth: register/login/logout, session cookie, 401s, and
per-user document isolation (the shared-library privacy bug)."""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.pop("GOOGLE_CLIENT_ID", None)
os.environ.pop("GOOGLE_CLIENT_SECRET", None)
import app  # noqa: E402

NOTES_A = ("Photosynthesis converts sunlight into chemical energy in "
           "chloroplasts. The Calvin cycle fixes carbon dioxide into "
           "sugars using ATP and NADPH from the light reactions.")
NOTES_B = ("The French Revolution began in 1789 and reshaped France. "
           "The storming of the Bastille became its defining symbol.")


class Client:
    """Tiny cookie-aware HTTP client for the test server."""

    def __init__(self, port):
        self.port = port
        self.cookie = None

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        payload = json.dumps(body) if body is not None else None
        hdrs = {"Content-Type": "application/json"}
        if self.cookie:
            hdrs["Cookie"] = self.cookie
        hdrs.update(headers or {})
        conn.request(method, path, payload, hdrs)
        response = conn.getresponse()
        raw = response.read()
        set_cookie = response.getheader("Set-Cookie")
        if set_cookie:
            pair = set_cookie.split(";")[0]
            self.cookie = pair if not pair.endswith("=") else None
        conn.close()
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            data = {"raw": raw.decode("utf-8", "ignore")}
        return response.status, data, set_cookie


class TestAuthAndIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        app.configure(cls.tmp.name)
        cls.server = app.create_server(0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.tmp.cleanup()

    def client(self):
        return Client(self.port)

    def register(self, client, email, password="Password123!", name=""):
        return client.request("POST", "/auth/register",
                              {"email": email, "password": password,
                               "name": name})

    def test_unauthenticated_api_is_401(self):
        anon = self.client()
        for path in ("/api/stats", "/api/history", "/api/flashcards",
                     "/api/export?kind=summary"):
            status, data, _ = anon.request("GET", path)
            self.assertEqual(status, 401, path)
        status, _, _ = anon.request("POST", "/api/ask",
                                    {"question": "anything?"})
        self.assertEqual(status, 401)
        status, data, _ = anon.request("GET", "/auth/me")
        self.assertEqual(status, 401)
        self.assertIsNone(data["user"])

    def test_google_disabled_without_env(self):
        status, data, _ = self.client().request("GET", "/auth/config")
        self.assertEqual(status, 200)
        self.assertFalse(data["google_enabled"])

    def test_profile_form_roundtrip(self):
        user = self.client()
        status, data, _ = self.register(
            user, "profile@example.com", name="Profile User")
        self.assertEqual(status, 201)
        self.assertFalse(data["user"]["profile_done"])
        status, data, _ = user.request("POST", "/auth/profile", {
            "name": "Profile User", "college": "Amity University",
            "course": "B.Tech CSE", "year": "4"})
        self.assertEqual(status, 200)
        self.assertTrue(data["user"]["profile_done"])
        self.assertEqual(data["user"]["college"], "Amity University")
        status, data, _ = user.request("GET", "/auth/me")
        self.assertEqual(data["user"]["course"], "B.Tech CSE")
        self.assertEqual(data["user"]["year"], "4")
        status, _, _ = user.request("POST", "/auth/profile", {
            "name": "Profile User", "college": "Amity",
            "course": "B.Tech CSE", "year": "9"})
        self.assertEqual(status, 400)
        anon = self.client()
        status, _, _ = anon.request("POST", "/auth/profile", {
            "name": "X", "college": "Y", "course": "Z", "year": "1"})
        self.assertEqual(status, 401)

    def test_email_otp_login(self):
        user = self.client()
        status, _, _ = self.register(user, "otp@example.com", name="Otp")
        self.assertEqual(status, 201)
        code = app.auth_db.create_login_otp("otp@example.com")
        self.assertRegex(code, r"^\d{6}$")
        # A login code must never work as a password-reset code.
        self.assertFalse(app.auth_db.reset_with_otp(
            "otp@example.com", code, "NewPassword123!"))
        fresh = self.client()
        wrong = "000000" if code != "000000" else "111111"
        status, data, _ = fresh.request(
            "POST", "/auth/login-otp/verify",
            {"email": "otp@example.com", "code": wrong})
        self.assertEqual(status, 400)
        status, data, _ = fresh.request(
            "POST", "/auth/login-otp/verify",
            {"email": "otp@example.com", "code": code})
        self.assertEqual(status, 200)
        self.assertEqual(data["user"]["email"], "otp@example.com")
        status, data, _ = fresh.request("GET", "/auth/me")
        self.assertEqual(status, 200)
        # Codes are single-use.
        status, _, _ = self.client().request(
            "POST", "/auth/login-otp/verify",
            {"email": "otp@example.com", "code": code})
        self.assertEqual(status, 400)
        self.assertIsNone(app.auth_db.create_login_otp("nobody@example.com"))

    def test_shared_chat_link_is_public(self):
        token = app.auth_db.create_shared_chat(
            1, "Photosynthesis",
            [{"role": "user", "content": "What is photosynthesis?"},
             {"role": "assistant", "content": "Plants make food."}])
        status, data, _ = self.client().request(
            "GET", f"/api/shared/{token}")
        self.assertEqual(status, 200)
        self.assertEqual(data["title"], "Photosynthesis")
        self.assertEqual(len(data["messages"]), 2)
        status, _, _ = self.client().request(
            "GET", "/api/shared/not-a-real-token")
        self.assertEqual(status, 404)

    def test_turnstile_inert_without_secret(self):
        self.assertTrue(app._verify_turnstile(""))
        status, data, _ = self.client().request("GET", "/auth/config")
        self.assertIn("turnstile_site_key", data)

    def test_register_login_logout_and_cookie_flags(self):
        user = self.client()
        status, data, set_cookie = self.register(
            user, "alice@example.com", name="Alice")
        self.assertEqual(status, 201)
        self.assertEqual(data["user"]["name"], "Alice")
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=Lax", set_cookie)
        self.assertNotIn("Secure", set_cookie)  # plain http locally

        status, data, _ = user.request("GET", "/auth/me")
        self.assertEqual(status, 200)
        self.assertEqual(data["user"]["email"], "alice@example.com")

        # Secure flag appears behind an https proxy.
        secure = self.client()
        _, _, set_cookie = secure.request(
            "POST", "/auth/login",
            {"email": "alice@example.com", "password": "Password123!"},
            headers={"X-Forwarded-Proto": "https"})
        self.assertIn("Secure", set_cookie)

        status, _, _ = user.request("POST", "/auth/logout", {})
        self.assertEqual(status, 200)
        status, _, _ = user.request("GET", "/api/stats")
        self.assertEqual(status, 401)

        # Logging back in restores the same account.
        status, data, _ = user.request(
            "POST", "/auth/login",
            {"email": "alice@example.com", "password": "Password123!"})
        self.assertEqual(status, 200)
        status, _, _ = user.request("GET", "/api/stats")
        self.assertEqual(status, 200)

    def test_duplicate_email_and_wrong_password(self):
        first = self.client()
        self.register(first, "bob@example.com")
        dupe = self.client()
        status, data, _ = self.register(dupe, "BOB@example.com")
        self.assertEqual(status, 409)
        self.assertIn("already exists", data["error"])

        status, data, _ = self.client().request(
            "POST", "/auth/login",
            {"email": "bob@example.com", "password": "wrong-password"})
        self.assertEqual(status, 401)
        self.assertEqual(data["error"], "Invalid email or password.")
        # Unknown email gets the identical generic error.
        status, data, _ = self.client().request(
            "POST", "/auth/login",
            {"email": "nobody@example.com", "password": "Password123!"})
        self.assertEqual(status, 401)
        self.assertEqual(data["error"], "Invalid email or password.")

    def test_validation(self):
        status, _, _ = self.register(self.client(), "not-an-email")
        self.assertEqual(status, 400)
        status, data, _ = self.register(self.client(), "short@example.com",
                                        password="short")
        self.assertEqual(status, 400)
        self.assertIn("8 to 20", data["error"])

    def test_two_user_document_isolation(self):
        alice, bob = self.client(), self.client()
        self.register(alice, "iso-alice@example.com", name="Alice")
        self.register(bob, "iso-bob@example.com", name="Bob")

        status, data, _ = alice.request(
            "POST", "/api/upload",
            {"name": "biology.txt", "text": NOTES_A})
        self.assertEqual(status, 202)  # background processing
        job_id = data["job"]
        for _ in range(50):
            status, data, _ = alice.request(
                "GET", f"/api/job?id={job_id}")
            if data.get("status") == "done":
                break
            import time; time.sleep(0.1)
        self.assertEqual(data.get("status"), "done")
        self.assertEqual(len(data["documents"]), 1)
        alice_doc_id = data["documents"][0]["id"]

        # Bob's library is empty and he cannot see or remove Alice's doc.
        status, data, _ = bob.request("GET", "/api/stats")
        self.assertEqual(data["documents"], [])
        self.assertEqual(data["total_chunks"], 0)
        status, data, _ = bob.request("POST", "/api/remove",
                                      {"id": alice_doc_id})
        self.assertFalse(data["removed"])
        status, data, _ = alice.request("GET", "/api/stats")
        self.assertEqual(len(data["documents"]), 1)

        # Bob uploads his own; each still sees only theirs.
        bob.request("POST", "/api/upload",
                    {"name": "history.txt", "text": NOTES_B})
        _, alice_stats, _ = alice.request("GET", "/api/stats")
        _, bob_stats, _ = bob.request("GET", "/api/stats")
        self.assertEqual([d["name"] for d in alice_stats["documents"]],
                         ["biology.txt"])
        self.assertEqual([d["name"] for d in bob_stats["documents"]],
                         ["history.txt"])

        # Chat history is per-user too.
        alice.request("POST", "/api/ask",
                      {"question": "What does photosynthesis convert?"})
        _, bob_history, _ = bob.request("GET", "/api/history")
        self.assertEqual(bob_history["history"], [])
        _, alice_history, _ = alice.request("GET", "/api/history")
        self.assertEqual(len(alice_history["history"]), 2)

        # Persistence: a fresh login sees the same library.
        alice.request("POST", "/auth/logout", {})
        alice.request("POST", "/auth/login",
                      {"email": "iso-alice@example.com",
                       "password": "Password123!"})
        _, data, _ = alice.request("GET", "/api/stats")
        self.assertEqual([d["name"] for d in data["documents"]],
                         ["biology.txt"])

    def test_admin_user_detail_and_block(self):
        os.environ["ADMIN_EMAILS"] = "admin@example.com"
        try:
            admin, victim = self.client(), self.client()
            status, admin_data, _ = self.register(
                admin, "admin@example.com", name="Admin")
            self.assertEqual(status, 201)
            status, victim_data, _ = self.register(
                victim, "victim@example.com", name="Victim")
            self.assertEqual(status, 201)
            victim_id = victim_data["user"]["id"]
            victim.request("POST", "/api/ask",
                           {"question": "What is photosynthesis?"})

            # A normal user cannot see details or block anyone.
            status, _, _ = victim.request(
                "GET", f"/api/admin/users/{victim_id}")
            self.assertEqual(status, 403)
            status, _, _ = victim.request(
                "POST", f"/api/admin/users/{victim_id}/block",
                {"blocked": True})
            self.assertEqual(status, 403)

            # Admin sees the user's chats and questions.
            status, data, _ = admin.request(
                "GET", f"/api/admin/users/{victim_id}")
            self.assertEqual(status, 200)
            self.assertEqual(data["user"]["email"], "victim@example.com")
            self.assertGreaterEqual(data["user"]["questions"], 1)
            messages = [m for c in data["chats"]
                        for m in c["messages"]]
            self.assertTrue(any(
                m["role"] == "user"
                and "photosynthesis" in m["content"].lower()
                for m in messages))

            # Admin cannot block their own account.
            status, _, _ = admin.request(
                "POST",
                f"/api/admin/users/{admin_data['user']['id']}/block",
                {"blocked": True})
            self.assertEqual(status, 400)

            # Blocking signs the user out everywhere and stops login
            # by password and by email code.
            status, data, _ = admin.request(
                "POST", f"/api/admin/users/{victim_id}/block",
                {"blocked": True})
            self.assertEqual(status, 200)
            self.assertTrue(data["user"]["blocked"])
            status, _, _ = victim.request("GET", "/api/stats")
            self.assertEqual(status, 401)
            status, data, _ = self.client().request(
                "POST", "/auth/login",
                {"email": "victim@example.com",
                 "password": "Password123!"})
            self.assertEqual(status, 403)
            self.assertIn("blocked", data["error"])
            code = app.auth_db.create_login_otp("victim@example.com")
            status, data, _ = self.client().request(
                "POST", "/auth/login-otp/verify",
                {"email": "victim@example.com", "code": code})
            self.assertEqual(status, 403)

            # Unblocking lets them log in again.
            status, data, _ = admin.request(
                "POST", f"/api/admin/users/{victim_id}/block",
                {"blocked": False})
            self.assertEqual(status, 200)
            self.assertFalse(data["user"]["blocked"])
            status, _, _ = self.client().request(
                "POST", "/auth/login",
                {"email": "victim@example.com",
                 "password": "Password123!"})
            self.assertEqual(status, 200)
        finally:
            os.environ.pop("ADMIN_EMAILS", None)


if __name__ == "__main__":
    unittest.main()
