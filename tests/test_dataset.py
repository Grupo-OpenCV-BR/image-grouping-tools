import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure missing optional dependencies can be mocked in lightweight test environments
for mod_name in [
    "numpy",
    "torch",
    "torchvision",
    "torchvision.io",
    "torchvision.transforms",
    "torch.utils",
    "torch.utils.data",
    "tqdm",
    "sklearn",
    "sklearn.decomposition",
    "sklearn.cluster",
    "plotly",
    "plotly.graph_objects",
    "plotly.offline",
    "plotly.colors",
    "click",
]:
    if mod_name not in sys.modules:
        try:
            __import__(mod_name)
        except ImportError:
            m = MagicMock()
            m.__path__ = []
            sys.modules[mod_name] = m

class BaseDataset:
    def __init__(self):
        pass

sys.modules["torch"].utils.data.Dataset = BaseDataset
sys.modules["torch.utils.data"].Dataset = BaseDataset
sys.modules["torchvision"].io.ImageReadMode.RGB = 1
sys.modules["torchvision.io"].ImageReadMode.RGB = 1

from image_grouping_tool.dataset import ImageFolderDataset


class TestImageFolderDataset(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.output_txt = os.path.join(self.test_dir, "unreadable_files.txt")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @patch("image_grouping_tool.dataset.read_image")
    def test_all_valid_images(self, mock_read_image):
        # Create dummy image files
        valid_file1 = Path(self.test_dir) / "image1.jpg"
        valid_file2 = Path(self.test_dir) / "image2.png"
        valid_file1.write_text("dummy content 1")
        valid_file2.write_text("dummy content 2")

        dummy_tensor = MagicMock()
        dummy_tensor.float.return_value = dummy_tensor
        dummy_tensor.__mul__.return_value = dummy_tensor
        mock_read_image.return_value = dummy_tensor

        dataset = ImageFolderDataset(
            self.test_dir, unreadable_txt_path=self.output_txt
        )

        self.assertEqual(len(dataset), 2)
        self.assertEqual(len(dataset.unreadable_files), 0)
        self.assertFalse(os.path.exists(self.output_txt))

        # Test __getitem__
        item = dataset[0]
        self.assertIsNotNone(item)

    @patch("image_grouping_tool.dataset.read_image")
    def test_corrupted_images_handling_and_txt_logging(self, mock_read_image):
        valid_file = Path(self.test_dir) / "valid.jpg"
        corrupt_file1 = Path(self.test_dir) / "corrupt1.png"
        corrupt_file2 = Path(self.test_dir) / "corrupt2.jpeg"

        valid_file.write_text("valid")
        corrupt_file1.write_text("corrupt")
        corrupt_file2.write_text("corrupt")

        dummy_tensor = MagicMock()
        dummy_tensor.float.return_value = dummy_tensor
        dummy_tensor.__mul__.return_value = dummy_tensor

        def side_effect(path, mode):
            if "valid" in str(path):
                return dummy_tensor
            raise RuntimeError(f"Cannot decode {path}")

        mock_read_image.side_effect = side_effect

        dataset = ImageFolderDataset(
            self.test_dir, unreadable_txt_path=self.output_txt
        )

        # Dataset should only contain the valid image
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset.image_list[0], valid_file)

        # Unreadable files should contain the 2 corrupted files
        self.assertEqual(len(dataset.unreadable_files), 2)
        self.assertIn(str(corrupt_file1), dataset.unreadable_files)
        self.assertIn(str(corrupt_file2), dataset.unreadable_files)

        # Output txt file must exist and contain the unreadable file paths
        self.assertTrue(os.path.exists(self.output_txt))
        with open(self.output_txt, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]

        self.assertEqual(len(lines), 2)
        self.assertIn(str(corrupt_file1), lines)
        self.assertIn(str(corrupt_file2), lines)

    @patch("image_grouping_tool.dataset.read_image")
    def test_getitem_exception_logging(self, mock_read_image):
        valid_file = Path(self.test_dir) / "image.jpg"
        valid_file.write_text("valid")

        dummy_tensor = MagicMock()
        dummy_tensor.float.return_value = dummy_tensor
        dummy_tensor.__mul__.return_value = dummy_tensor
        mock_read_image.return_value = dummy_tensor

        dataset = ImageFolderDataset(
            self.test_dir, unreadable_txt_path=self.output_txt
        )
        self.assertEqual(len(dataset), 1)

        # Simulate read_image failing subsequently on __getitem__
        mock_read_image.side_effect = RuntimeError("Disk read error")

        with self.assertRaises(RuntimeError):
            _ = dataset[0]

        self.assertTrue(os.path.exists(self.output_txt))
        with open(self.output_txt, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn(str(valid_file), content)

    @patch("image_grouping_tool.dataset.read_image")
    def test_nested_unreadable_txt_dir(self, mock_read_image):
        corrupt_file = Path(self.test_dir) / "corrupt.png"
        corrupt_file.write_text("corrupt")

        mock_read_image.side_effect = RuntimeError("Bad image")

        nested_txt = os.path.join(self.test_dir, "logs", "sub", "unreadable.txt")
        dataset = ImageFolderDataset(self.test_dir, unreadable_txt_path=nested_txt)

        self.assertEqual(len(dataset), 0)
        self.assertTrue(os.path.exists(nested_txt))
        with open(nested_txt, "r", encoding="utf-8") as f:
            content = f.read().strip()
        self.assertEqual(content, str(corrupt_file))


if __name__ == "__main__":
    unittest.main()
