import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from moge4d.utils.io import read_image_folder, read_video


class ReadVideoSliceTests(unittest.TestCase):
    def test_slice_matches_equivalent_image_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "frames"
            folder.mkdir()
            path = root / "frames.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32)
            )
            if not writer.isOpened():
                self.skipTest("MJPG video writer is unavailable")
            try:
                for index in range(8):
                    image = np.full((32, 32, 3), index * 25, dtype=np.uint8)
                    Image.fromarray(image).save(folder / f"{index:02d}.png")
                    writer.write(image)
            finally:
                writer.release()

            for start, end, step in ((1, 8, 2), (2, 8, 3), (2, 8, 2), (0, 8, 2), (None, None, None)):
                with self.subTest(start=start, end=end, step=step):
                    video_frames, _ = read_video(path, start=start, end=end, skip=step)
                    folder_frames, _ = read_image_folder(folder, start=start, end=end, skip=step)
                    # The video codec can change pixel values slightly; compare frame IDs.
                    ids = lambda frames: [round(float(np.mean(frame)) / 25) for frame in frames]
                    self.assertEqual(ids(video_frames), ids(folder_frames))


if __name__ == "__main__":
    unittest.main()
