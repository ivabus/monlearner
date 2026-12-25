import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from train import read_ratings


class RatingsTest(unittest.TestCase):
    def test_newest_by_md5_uses_utc_then_csv_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.csv"
            stamps = [
                "2026-01-02T10:00:00+03:00",
                "2026-01-02T08:00:00Z",
                "2026-01-02T07:30:00",
                "",
                "invalid",
            ]
            lines = [f"{i},{'a' * 32},1,2,{stamp}," for i, stamp in enumerate(stamps, 1)]
            path.write_text("image_id,md5,x,y,timestamp,phash\n" + "\n".join(lines) + "\n")
            self.assertEqual(read_ratings(path)[0].image_id, 2)
            with path.open("a") as stream:
                stream.write(f"6,{'a' * 32},1,2,2026-01-02T11:00:00.000999+03:00,\n")
            self.assertEqual(read_ratings(path)[0].image_id, 6)
