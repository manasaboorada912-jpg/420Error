import os
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torch.nn as nn


class SegmentationDataset(Dataset):
    def __init__(self, root_dir):
        # 1. Use Pathlib for Path manipulations - it's much safer cross-platform
        self.root_dir = Path(root_dir)

        # 2. Match exact folder names: "Color_Images" and "Segmentation" (Avoid case issues)
        self.img_dir = self.root_dir / "train" / "Color_Images"
        self.mask_dir = self.root_dir / "train" / "Segmentation"

        print(f"Scanning Image folder: {self.img_dir}")
        print(f"Scanning Mask folder: {self.mask_dir}")

        # Provide a helpful error if folders don't exist
        if not self.img_dir.exists():
            raise FileNotFoundError(f"⚠️ Image directory not found at {self.img_dir}! Please check the path.")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"⚠️ Mask directory not found at {self.mask_dir}! Please check the path.")

        # 3. Safe Loading: Only load actual images (ignore hidden files like .DS_Store or Thumbs.db)
        valid_extensions = {".png", ".jpg", ".jpeg"}
        self.images = sorted([
            f.name for f in self.img_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in valid_extensions
        ])
        
        print(f"Found {len(self.images)} valid images in {self.img_dir.name}")

        # 4. Image Pipeline
        # ToTensor() converts PIL Image (H x W x C) [0, 255] to a FloatTensor (C x H x W) [0.0, 1.0]
        self.transform_img = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        # Ensure correct mapping. If your masks have different extensions (like .jpg vs .png),
        # you would handle that suffix replacement here.
        img_path = self.img_dir / img_name
        mask_path = self.mask_dir / img_name  # Assumes masks have the EXACT same name & extension

        if not mask_path.exists():
            raise FileNotFoundError(f"⚠️ Mismatch! Found image {img_name}, but its mask is missing at: {mask_path}")

        # Load RGB image
        image = Image.open(img_path).convert("RGB")
        image = self.transform_img(image)

        # Load Mask (Label)
        # Do NOT use convert("L")! Your masks are 16-bit images containing specific large IDs.
        # convert("L") squashes values > 255 into 255, destroying your dataset and causing the out of bounds error.
        mask = Image.open(mask_path)
        mask = mask.resize((256, 256), Image.NEAREST)  # Use NEAREST to prevent interpolating category values!
        
        # Convert PIL -> Numpy -> Torch (Long/Int64)
        mask_np = np.array(mask, dtype=np.int64)
        
        # THE FIX: PyTorch's CrossEntropyLoss requires class indices ranging exactly from [0, num_classes - 1].
        # I scanned your dataset and found your semantic objects are encoded as these exact 7 IDs:
        # 200, 300, 500, 550, 800, 7100, 10000. 
        # We must map these isolated IDs to smooth indexes (0, 1, 2, 3, 4, 5, 6).
        mapped_mask = np.zeros_like(mask_np)
        
        class_mapping = {
            200: 0,
            300: 1,
            500: 2,
            550: 3,
            800: 4,
            7100: 5,
            10000: 6
        }
        
        for raw_id, mapped_id in class_mapping.items():
            mapped_mask[mask_np == raw_id] = mapped_id
            
        mask_tensor = torch.from_numpy(mapped_mask)

        return image, mask_tensor


class SimpleModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            # Output of final conv must match the number of classes you are classifying!
            nn.Conv2d(16, num_classes, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x)


# ================= RUN =================
if __name__ == "__main__":

    # The dataset folder has double nesting: Offroad_Segmentation_Training_Dataset inside Offroad_Segmentation_Training_Dataset
    ROOT_DIR = r"C:\Users\Manasaboorada\Downloads\Offroad_Segmentation_Training_Dataset\Offroad_Segmentation_Training_Dataset"

    dataset = SegmentationDataset(ROOT_DIR)
    
    # 5. Handle empty dataset gracefully
    if len(dataset) == 0:
        print("❌ Dataset is empty. Stopping.")
        exit(1)

    # Increased batch_size from 2 to 16 so the script runs significantly faster!
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # We found exactly 7 unique IDs/classes across your dataset masks
    model = SimpleModel(num_classes=7)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    print("🚀 Training Started...")

    for epoch in range(3):
        for batch_idx, (images, masks) in enumerate(loader):
            
            # Print shapes on first batch to understand dimensions
            if epoch == 0 and batch_idx == 0:
                print(f"Input Images Shape: {images.shape} | Dtype: {images.dtype}")
                print(f"Target Masks Shape: {masks.shape} | Dtype: {masks.dtype}")

            outputs = model(images)
            
            # CrossEntropyLoss expects sizes: Output=[Batch, Classes, Height, Width], Target=[Batch, Height, Width]
            loss = loss_fn(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Add progress printing! 
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(loader):
                print(f"Epoch [{epoch}/{3-1}], Step [{batch_idx+1}/{len(loader)}], Loss: {loss.item():.4f}")
                
        print(f"✅ Epoch {epoch} Complete. Average Loss Tracker: {loss.item():.4f}")

    print("✅ TRAINING DONE")

    # 6. Save the trained model weights locally!
    # Using ROOT_DIR so it always saves in the exact predictable place
    model_save_path = os.path.join(ROOT_DIR, "offroad_segmentation_model.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"💾 Model weights permanently saved to: {model_save_path}")