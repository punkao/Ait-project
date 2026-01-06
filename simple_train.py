import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# เรียกใช้โมเดลจากไฟล์ fastflow.py ที่คุณมีอยู่แล้ว
from fastflow import FastFlow 

# =================ตั้งค่า (Config) ตรงนี้ที่เดียวจบ=================
DATA_ROOT = r"D:\Ai project 1\test data"  # โฟลเดอร์หลัก
CATEGORY = "Crop_image"                             # ชื่อโฟลเดอร์งานของคุณ
CHECKPOINT_DIR = "my_checkpoints"                   # ที่เก็บไฟล์โมเดลใหม่
EPOCHS = 50                                         # จำนวนรอบเทรน (เอาแค่นี้ก่อนเดี๋ยวรอนาน)
BATCH_SIZE = 32
LR = 1e-3
INPUT_SIZE = 256                                    # ขนาดภาพ (ResNet18 ปกติใช้ 256)
# ===============================================================

# 1. สร้าง Dataset แบบง่าย (รองรับ .jpg และ .png)
class SimpleDataset(Dataset):
    def __init__(self, root, category, is_train=True, input_size=256):
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        if is_train:
            # หาไฟล์ทั้ง .jpg และ .png ใน train/good
            path = os.path.join(root, category, "train", "good", "*")
            self.image_files = glob.glob(path + ".jpg") + glob.glob(path + ".png")
        else:
            # หาไฟล์ทั้ง .jpg และ .png ใน test/...
            path = os.path.join(root, category, "test", "*", "*")
            self.image_files = glob.glob(path + ".jpg") + glob.glob(path + ".png")

        if len(self.image_files) == 0:
            print(f"Error: ไม่เจอรูปเลยใน {path}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_file = self.image_files[index]
        image = Image.open(image_file).convert("RGB")
        image = self.transform(image)
        return image # ส่งกลับแค่รูป (เพราะตอนเทรน FastFlow ใช้แค่รูป)

# 2. ฟังก์ชันเทรน
def train():
    print(f"🚀 เริ่มเทรนงาน: {CATEGORY}")
    
    # เตรียมข้อมูล
    train_dataset = SimpleDataset(DATA_ROOT, CATEGORY, is_train=True, input_size=INPUT_SIZE)
    if len(train_dataset) == 0: return # ถ้าไม่เจอรูปให้จบโปรแกรม
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"📸 เจอรูปสำหรับเทรนทั้งหมด: {len(train_dataset)} รูป")

    # สร้างโมเดล
    model = FastFlow(
        backbone_name="resnet18",
        flow_steps=8,
        input_size=INPUT_SIZE,
        conv3x3_only=False,
        hidden_ratio=1.0,
    )
    model.cuda() # ย้ายไปการ์ดจอ
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=LR)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ลูปการเทรน
    for epoch in range(EPOCHS):
        total_loss = 0
        for step, data in enumerate(train_loader):
            data = data.cuda()
            
            # คำนวณ
            output = model(data)
            loss = output["loss"]
            
            # อัปเดตค่า
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()

        # ปริิ้นผลทุก Epoch
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

        # เซฟโมเดลทุก 10 รอบ
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch+1}.pt")
            torch.save({"model_state_dict": model.state_dict()}, save_path)
            print(f"💾 เซฟโมเดลไว้ที่: {save_path}")

    print("✅ เทรนเสร็จเรียบร้อย!")

if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"\n❌ เกิดข้อผิดพลาด: {e}")