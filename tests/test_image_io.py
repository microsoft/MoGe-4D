import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from moge4d.utils.io import write_image


class WriteImageTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            0, 256, size=(24, 32, 3), dtype=np.uint8
        )

    def test_png_path_is_lossless(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".png", ".PNG"):
                with self.subTest(suffix=suffix):
                    path = Path(directory) / ("frame" + suffix)
                    write_image(path, self.image)
                    with Image.open(path) as decoded:
                        self.assertEqual(decoded.format, "PNG")
                        np.testing.assert_array_equal(np.asarray(decoded), self.image)

    def test_jpeg_path_and_stream_keep_jpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            write_image(path, self.image, quality=81)
            stream = io.BytesIO()
            write_image(stream, self.image, quality=81)
            self.assertEqual(path.read_bytes(), stream.getvalue())
            with Image.open(path) as decoded:
                self.assertEqual(decoded.format, "JPEG")


if __name__ == "__main__":
    unittest.main()
