import os
from pathlib import Path
from typing import List, Optional
import warnings

import torch
from torch.utils import data
from torch.utils.data import Dataset
import torchvision
from torchvision.io import read_image


class ImageFolderDataset(Dataset):
    def __init__(
        self,
        path: str,
        transform: Optional[torchvision.transforms.Compose] = None,
        unreadable_txt_path: str = "unreadable_files.txt",
    ) -> None:
        super().__init__()
        data_path = Path(path)
        self.transform = transform
        self.unreadable_txt_path = unreadable_txt_path

        candidates = []
        for ext in ("*.png", "*.PNG", "*.jpeg", "*.JPEG", "*.jpg", "*.JPG"):
            candidates.extend(data_path.glob(f"**/{ext}"))

        # Deduplicate paths (handles case-insensitive filesystems)
        seen = set()
        unique_candidates = []
        for file_path in candidates:
            resolved = file_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                unique_candidates.append(file_path)

        self.image_list: List[Path] = []
        self.unreadable_files: List[str] = []

        for img_path in unique_candidates:
            try:
                read_image(str(img_path), torchvision.io.ImageReadMode.RGB)
                self.image_list.append(img_path)
            except Exception as e:
                self.unreadable_files.append(str(img_path))

        if self.unreadable_files:
            self._write_unreadable_files()
            warnings.warn(
                f"Found {len(self.unreadable_files)} unreadable image(s). "
                f"Paths written to '{self.unreadable_txt_path}'."
            )

    def _write_unreadable_files(self) -> None:
        txt_path = Path(self.unreadable_txt_path)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(txt_path, "w", encoding="utf-8") as f:
            for file_path in self.unreadable_files:
                f.write(f"{file_path}\n")

    def __getitem__(self, idx) -> torch.Tensor:
        try:
            img = read_image(
                str(self.image_list[idx]), torchvision.io.ImageReadMode.RGB
            ).float() * (1.0 / 255.0)

            if self.transform is not None:
                return self.transform(img)
            else:
                return img
        except Exception as e:
            file_path = str(self.image_list[idx])
            if file_path not in self.unreadable_files:
                self.unreadable_files.append(file_path)
                txt_path = Path(self.unreadable_txt_path)
                txt_path.parent.mkdir(parents=True, exist_ok=True)
                with open(txt_path, "a", encoding="utf-8") as f:
                    f.write(f"{file_path}\n")
            raise RuntimeError(
                f"Error reading image '{file_path}': {e}. Logged to '{self.unreadable_txt_path}'."
            ) from e

    def __len__(self) -> int:
        return len(self.image_list)


if __name__ == "__main__":
    dataset = ImageFolderDataset("/data/ssd1/Datasets/Plantas/")
    print(dataset.image_list, len(dataset))
    if len(dataset) > 0:
        image = dataset[0]
        print(image.size())
