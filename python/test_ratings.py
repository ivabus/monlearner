import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

import cli
from images import ImageError, decode_image
from model import DinoEncoder, FusionEncoder, linear_head, load_head
from train import embedding_batches, fit, read_ratings, release_backbones


class RatingsTest(unittest.TestCase):
    def test_equal_timestamp_keeps_last_rows_own_phash(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.csv"
            path.write_text(
                "image_id,md5,x,y,timestamp,phash\n"
                f"1,{'a' * 32},1,2,2026-01-02T08:00:00Z,{'f' * 16}\n"
                f"2,{'a' * 32},3,4,2026-01-02T11:00:00.000999+03:00,{'a' * 16}\n"
            )
            row, = read_ratings(path)
            self.assertEqual((row.image_id, row.phash), (2, "a" * 16))

    def test_train_rejects_csv_alias_before_loading_weights(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.csv"
            path.write_text("original")
            alias = path.with_name("head.pt")
            alias.symlink_to(path)
            with (patch("sys.argv", ["cli.py", "train", "--csv", str(path), "--output", str(alias)]),
                  patch("cli.signal.signal"), patch("cli.make_encoder") as build,
                  redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit)):
                cli.main()
            self.assertIn("разные пути", stderr.getvalue())
            build.assert_not_called()
            with self.assertRaisesRegex(ValueError, "разные пути"):
                fit(SimpleNamespace(csv=path, output=path), None, None, {})
            self.assertEqual(path.read_text(), "original")

    def test_xy_load_rejects_infinite_weights_even_if_output_can_saturate(self):
        encoder = SimpleNamespace(signature="test", device="cpu", backbone="fusion-v03", image_size=384)
        state = linear_head(1792).state_dict()
        state["1.bias"][0] = torch.inf
        with self.assertRaisesRegex(ValueError, "Inf"):
            load_head(dict(encoder="test", blocks=[12], head=state, axes={}), encoder)

    def test_extreme_aspect_ratios_keep_one_centered_pixel_on_both_towers(self):
        encoder = FusionEncoder.__new__(FusionEncoder)
        encoder.dino = DinoEncoder.__new__(DinoEncoder)
        for tower in (encoder, encoder.dino):
            tower.image_size = 384
            tower.padding = (0, 0, 0)
            tower.transform = lambda image: torch.tensor(image.getbbox())
        for size, box in (((1, 1024), [192, 0, 193, 384]), ((1024, 1), [0, 192, 384, 193])):
            with self.subTest(size=size):
                self.assertEqual(encoder.prepare(Image.new("RGB", size, "red")).tolist(), [box, box])

    def test_truncated_png_is_skipped_without_losing_the_next_image(self):
        truncated = b"\x89PNG\r\n\x1a\n\0\0\0\0IHDR"
        with self.assertRaisesRegex(ImageError, "декодировать"):
            decode_image(truncated)
        valid = BytesIO()
        Image.new("RGB", (2, 3)).save(valid, format="PNG")
        rows = [SimpleNamespace(md5=str(i), image_id=i) for i in (1, 2)]
        with redirect_stdout(StringIO()):
            batch, = embedding_batches(rows, None, None, 2, 1, lambda image: image.size,
                                       original=lambda row: truncated if row.image_id == 1 else valid.getvalue())
        self.assertEqual(batch, ([(2, 3)], ["2"], 2))
        with patch("images.MAX_PIXELS", 1), self.assertRaisesRegex(ImageError, "мегапикселей"):
            decode_image(valid.getvalue())

    def test_backbone_release_only_flushes_loaded_mps_weights_once(self):
        encoder = FusionEncoder.__new__(FusionEncoder)
        encoder.dino = DinoEncoder.__new__(DinoEncoder)
        encoder.device = torch.device("mps")
        with patch("torch.mps.empty_cache") as flush:
            release_backbones(encoder)
            flush.assert_not_called()
            encoder.dino.model = encoder.siglip = object()
            release_backbones(encoder)
            self.assertNotIn("model", vars(encoder.dino))
            self.assertNotIn("siglip", vars(encoder))
            release_backbones(encoder)
            encoder.dino.device = torch.device("cpu")
            encoder.dino.model = object()
            release_backbones(encoder.dino)
            self.assertNotIn("model", vars(encoder.dino))
            flush.assert_called_once_with()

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
