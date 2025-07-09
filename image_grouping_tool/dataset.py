from typing import Optional
import torch
from torch.utils import data
from torch.utils.data import Dataset

from pathlib import Path
import torchvision
from torchvision.io import read_image
import os
import cv2


class ImageFolderDataset(Dataset):
    def __init__(
        self, path: str, transform: Optional[torchvision.transforms.Compose] = None
    ) -> None:
        super().__init__()
        data_path = Path(path)
        self.image_list = []
        self.image_list.extend(data_path.glob("**/*.png"))
        self.image_list.extend(data_path.glob("**/*.jpeg"))
        self.image_list.extend(data_path.glob("**/*.jpg"))
        self.image_list.extend(data_path.glob("**/*.JPG"))
        self.image_list.extend(data_path.glob("**/*.JPEG"))
        self.transform = transform

    def __getitem__(self, idx) -> torch.Tensor:

        img = cv2.imread(str(self.image_list[idx]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img)
        img = img.permute(2, 0, 1)
        img = img.float() * (1.0 / 255.0)

        if self.transform is not None:
            return self.transform(img)
        else:
            return img

    def __len__(self) -> int:
        return len(self.image_list)


if __name__ == "__main__":
    dataset = ImageFolderDataset("/data/disk1/datasets/ppe-dataset/images")
    # print(dataset.image_list, len(dataset))
    image = dataset[0]
    print(image.size())
    print(dataset.image_list[0])
