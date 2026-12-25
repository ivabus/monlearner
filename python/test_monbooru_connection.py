import errno
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import URLError

from images import Monbooru, MonbooruError


class TrainingConnectionTest(unittest.TestCase):
    @patch("images.sys.platform", "darwin")
    @patch("images.UPSTREAM.open", side_effect=URLError(OSError(errno.EHOSTUNREACH, "no route")))
    @patch("images.subprocess.run")
    def test_direct_retry_only_for_training(self, run, upstream):
        url = "http://gallery.local:8455"
        with self.assertRaises(MonbooruError):
            Monbooru(url, "secret").open("images/search")
        run.assert_not_called()
        source = Monbooru(url, "secret", training_fallback=True)
        run.return_value = subprocess.CompletedProcess([], 0, b'{"results":[]}200')
        self.assertEqual(source.search("meta:import", sort="id", limit=1), [])
        args = run.call_args.args[0]
        self.assertTrue(args[-1].startswith(url + "/api/v1/images/search?"))
        self.assertNotIn("secret", str(args))
        self.assertEqual(run.call_args.kwargs["input"], b"Authorization: Bearer secret\n")
        run.return_value = subprocess.CompletedProcess([], 0, b"401")
        with self.assertRaises(MonbooruError) as caught:
            source.open("images/search")
        self.assertEqual(caught.exception.status, 401)
        with self.assertRaises(MonbooruError):
            source.open("images", method="POST", data=b"{}")
        self.assertEqual(run.call_count, 2)
