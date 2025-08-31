import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

import cv2

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import time

from PIL import Image


# 1. Create a custom Dataset

class FingerDataset(Dataset):
    def __init__(self, file_list, transform=None):
        """
        file_list: list of tuples (image_path, mask_path)
        transform: optional transformations that operate on both image and mask.
        """
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        image_path, mask_path = self.file_list[idx]

        # Load image using Pillow. Pillow loads RGB images by default.
        image = Image.open(image_path).convert("RGB")
        # For mask, load as grayscale.
        mask = Image.open(mask_path).convert("L")

        # Resize both image and mask to 1024x1024.
        # For the image, use bilinear interpolation.
        image = image.resize((1024, 1024), Image.BILINEAR)
        # For the mask, use nearest neighbor to avoid interpolation artifacts.
        mask = mask.resize((1024, 1024), Image.NEAREST)

        # Convert images to numpy arrays.
        image = np.array(image).astype(np.float32) / 255.0
        mask = np.array(mask).astype(np.float32) / 255.0

        # For the mask, add a channel dimension if needed.
        if mask.ndim == 2:
            mask = np.expand_dims(mask, axis=0)

        # For the image, transpose to (C, H, W)
        image = np.transpose(image, (2, 0, 1))

        # Apply additional transforms if provided.
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return torch.tensor(image), torch.tensor(mask)


class DoubleConv(nn.Module):
    """Two consecutive convolutional layers with BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(UNet, self).__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        # Decoder path with skip connections
        x = self.up1(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.conv1(x)
        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.conv2(x)
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv3(x)
        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv4(x)
        logits = self.outc(x)
        return logits


# # Example usage:
# input_masks = 142
# inputbasepath = "PrivateDatabase/ValidDataset/finger-"
#
# # Create the dataset list as specified
# dataset_list = []
# for i in range(1, 1 + input_masks):
#     dataset_list.append(
#         [cv2.imread(inputbasepath + str(i) + ".jpeg"),
#          cv2.imread(inputbasepath + str(i) + "-mask.png", cv2.IMREAD_GRAYSCALE)])


input_masks = 142
inputbasepath = "PrivateDatabase/ValidDataset/finger-"
file_list = []
for i in range(1, input_masks + 1):
    image_path = str(inputbasepath + f"{i}.jpeg")
    mask_path = str(inputbasepath + f"{i}-mask.png")
    file_list.append((image_path, mask_path))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(n_channels=3, n_classes=1).to(device)

dataset = FingerDataset(file_list)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

input("Enter to proceed -1 ")
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 5. Training loop
input("Ready for training? Enter to proceed")

num_epochs = 50
for epoch in range(num_epochs):
    print("Epoch Started :", epoch)
    model.train()
    epoch_loss = 0.0
    epoch_start_time = time.time()
    c = 0
    for images, masks in dataloader:
        images = images.to(device)  # shape: (B, 3, H, W)
        masks = masks.to(device)  # shape: (B, 1, H, W)

        optimizer.zero_grad()
        outputs = model(images)  # outputs shape: (B, 1, H, W)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        print(f"{c}/142 done. Time >", time.time() - epoch_start_time)
        c += 1
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    print("Epoch Loss", epoch_loss)
    print("Time taken", time.time() - epoch_start_time)
    print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}")
    # print("Accuracy")  # Placeholder: compute and print your metric here

    if epoch != 0 and epoch % 10 == 0:
        torch.save(model.state_dict(), f'unet_model{epoch}.pth')
        print("Model saved as", f'unet_model{epoch}.pth')

# After finishing training, save the model's state_dict
torch.save(model.state_dict(), 'unet_model.pth')
print("Model saved as unet_model_new.pth")
