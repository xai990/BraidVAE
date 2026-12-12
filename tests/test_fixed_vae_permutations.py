"""Small offline checks for the standalone scripts. No patient records are used."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import fixed_vae_permutations as fixed
import reproduce


class ReleaseTests(unittest.TestCase):
    def test_default_download_and_verification(self):
        src = BytesIO()
        with ZipFile(src, "w") as z:
            z.writestr("inputs/vae_Stage_I.pth", b"test")
        data = src.getvalue()
        args = argparse.Namespace(assets=None, assets_archive=None)
        with TemporaryDirectory() as folder, \
             patch.object(reproduce, "RIDGE_SHA256", hashlib.sha256(data).hexdigest()), \
             patch("urllib.request.urlopen", return_value=BytesIO(data)) as fetch:
            assets = reproduce.ridge_assets(args, Path(folder))
            self.assertEqual(fetch.call_args.args[0].full_url, reproduce.RIDGE_URL)
            self.assertTrue(reproduce.RIDGE_URL.startswith("https://zenodo.org/records/25134210/files/"))
            self.assertEqual((assets / "inputs/vae_Stage_I.pth").read_bytes(), b"test")

    def test_corrupt_archive_never_loads(self):
        with TemporaryDirectory() as folder, patch("urllib.request.urlopen") as fetch:
            archive = Path(folder) / "broken.zip"
            archive.write_bytes(b"incorrect ZIP")
            args = argparse.Namespace(assets=None, assets_archive=archive)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                reproduce.ridge_assets(args, Path(folder))
            self.assertFalse((Path(folder) / "ridge").exists())
            fetch.assert_not_called()

    def test_restricted_draws(self):
        # Two pure donors with one sample in each split, one mixed donor,
        # and a sample outside the exchangeable groups.
        labels = np.array([0, 0, 1, 1, 0, 1, 1, 2])
        splits = np.array(["train", "test", "train", "test", "train", "train", "test", "train"])
        blocks = np.array([0, 0, 1, 1, 2, 2, 2, 3])
        args = (labels, splits, blocks, [0, 1], 3, 32)
        draws = np.stack(list(fixed.restricted_draws(*args)))
        np.testing.assert_array_equal(draws, np.stack(list(fixed.restricted_draws(*args))))
        self.assertTrue((draws[:, 0] == 1).any())
        self.assertTrue((draws[:, 4] == 1).any())
        for draw in draws:
            self.assertEqual(draw[0], draw[1])
            self.assertEqual(draw[2], draw[3])
            np.testing.assert_array_equal(draw[6:], labels[6:])
            for split in ("train", "test"):
                mask = splits == split
                np.testing.assert_array_equal(np.sort(draw[mask]), np.sort(labels[mask]))

    def test_add_one_and_bh(self):
        p, q = fixed.empirical(np.array([0, 1, 1, 9]), 9)
        np.testing.assert_allclose(p, [0.1, 0.2, 0.2, 1.0])
        np.testing.assert_allclose(q, [0.8/3, 0.8/3, 0.8/3, 1.0])


if __name__ == "__main__":
    unittest.main()
