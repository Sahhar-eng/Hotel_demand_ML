"""Live HTTP integration check. Run after training: python -m unittest discover -s tests."""
import json
from pathlib import Path
import socket
import tempfile
from threading import Thread
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4
from unittest.mock import patch

import uvicorn
from booking_app.api import app


class BookingFlowTest(unittest.TestCase):
    def call(self, route, payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        req = Request(self.base + route, data=body, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=15) as response:
            return json.load(response)

    def start(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.base = f"http://127.0.0.1:{sock.getsockname()[1]}"
            self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
            self.thread = Thread(target=self.server.run, kwargs={"sockets":[sock.dup()]}, daemon=True)
            self.thread.start()
            for _ in range(150):
                if not self.thread.is_alive():
                    self.fail("Uvicorn exited before startup")
                try:
                    return self.call("/api/options")
                except URLError:
                    time.sleep(0.2)
        self.fail("Uvicorn startup timed out")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=15)
        self.assertFalse(self.thread.is_alive())

    def test_booking_history(self):
        with tempfile.TemporaryDirectory() as directory, patch("booking_app.api.DB", Path(directory) / "history.sqlite3"):
            try:
                self.start()
                sample = dict(booked_on="2026-12-01", arrival="2026-12-11", departure="2026-12-14",
                              adults=2, children=0, country="PRT", meal="Breakfast", room="A", channel="Direct",
                              market="Direct", deposit="No Deposit", customer="Transient", agent="0",
                              repeated=False, previous_canceled=0, previous_completed=0, request_id=str(uuid4()))
                first = self.call("/api/bookings", sample)
                self.assertEqual(first, self.call("/api/bookings", sample))
                self.assertTrue(0 <= first["predictions"]["cancellation_probability"] <= 1)
                self.assertIsInstance(first["predictions"]["canceled"], bool)
                self.assertIsInstance(first["predictions"]["adr"], (int, float))
                clusters = self.call("/api/analysis")["clusters"]
                self.assertIn(first["predictions"]["cluster"], [c["segment"] for c in clusters])
                for changes, status in [({"departure":sample["arrival"]},422), ({"adults":3},409)]:
                    with self.assertRaises(HTTPError) as error:
                        self.call("/api/bookings", {**sample, **changes})
                    self.assertEqual(error.exception.code, status)
                for _ in range(60):
                    last = self.call("/api/bookings", {**sample, "request_id":str(uuid4())})
                rows = self.call("/api/bookings")
                self.assertEqual(len(rows), 60)
                self.assertEqual(rows[0], last)
                self.assertGreater(rows[-1]["id"], first["id"])
                self.stop()
                self.start()
                self.assertEqual(self.call("/api/bookings"), rows)
            finally:
                self.stop()

