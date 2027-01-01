import tempfile
import unittest
from pathlib import Path

import numpy as np

from moge4d.utils import io


class MixedResolutionTests(unittest.TestCase):
    def test_video_pads_without_distorting_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            for shapes in (((32, 48), (48, 32)), ((33, 49), (48, 32))):
                with self.subTest(shapes=shapes):
                    path = Path(directory) / "preview.mp4"
                    images = [np.full((*shape, 3), 180, np.uint8) for shape in shapes]
                    io.write_video(path, images, macro_block_size=1)
                    result, _ = io.read_video(path)
                    height = max(shape[0] for shape in shapes)
                    width = max(shape[1] for shape in shapes)
                    height += height % 2
                    width += width % 2
                    self.assertEqual(result.shape, (2, height, width, 3))
                    for frame, (h, w) in zip(result, shapes):
                        self.assertGreater(frame[4:h-4, 4:w-4].mean(), 160)
                        if height - h > 4:
                            self.assertLess(frame[h+3:, :w].mean(), 20)
                        if width - w > 4:
                            self.assertLess(frame[:h, w+3:].mean(), 20)

    def test_depth_colors_preserve_resolution_and_shared_scale(self):
        maps = [np.array([[1., 2., 3.], [4., 5., 6.]]),
                np.array([[2., 6.], [1., 4.], [5., 3.]])]
        colors = io.colorize_depth_maps(maps)
        self.assertEqual([color.shape for color in colors], [(2, 3, 3), (3, 2, 3)])
        expected = io.utils3d.np.colorize_depth_map(np.concatenate([m.ravel() for m in maps]).reshape(1, -1)).reshape(-1, 3)
        np.testing.assert_array_equal(np.concatenate([c.reshape(-1, 3) for c in colors]), expected)

    def test_uniform_depth_maps_keep_existing_output(self):
        maps = [np.array([[1., 2.]]), np.array([[3., 4.]])]
        np.testing.assert_array_equal(
            io.colorize_depth_maps(maps),
            io.utils3d.np.colorize_depth_map(np.stack(maps)),
        )


if __name__ == "__main__":
    unittest.main()
