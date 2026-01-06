import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
from fastflow import FastFlow
import os

# ================= โซนแก้ไขค่า (Edit Here) =================
# 1. ที่อยู่ไฟล์โมเดล (เลือก Epoch สุดท้ายที่เทรนเสร็จ)
CHECKPOINT_PATH = "my_checkpoints/model_epoch_50.pt"

# 2. ที่อยู่รูปที่จะเทส (เลือกรูปเสียจากโฟลเดอร์ Test ของคุณมาลอง)
# เปลี่ยนชื่อไฟล์ตรงนี้ได้เลยครับ (รองรับ .jpg และ .png)
IMAGE_PATH = r"D:\Ai project 1\Test data\Crop_image\test\top_dent\000140.jpg"

# 3. การตั้งค่าโมเดล (ต้องตรงกับตอนเทรน simple_train.py เป๊ะๆ)
INPUT_SIZE = 256
BACKBONE = "resnet18"
FLOW_STEPS = 8
# =========================================================

def test_one_image():
    print(f"🖼️ กำลังตรวจสอบรูป: {IMAGE_PATH}")

    # 1. สร้างโมเดลและโหลดน้ำหนัก (Weights)
    model = FastFlow(
        backbone_name=BACKBONE,
        flow_steps=FLOW_STEPS,
        input_size=INPUT_SIZE,
        conv3x3_only=False,
        hidden_ratio=1.0,
    )
    
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ Error: หาไฟล์โมเดลไม่เจอที่ {CHECKPOINT_PATH}")
        return

    print("⏳ Loading model...")
    checkpoint = torch.load(CHECKPOINT_PATH)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.cuda()
    model.eval()

    # 2. เตรียมรูปภาพ
    # 2. เตรียมรูปภาพ (แก้ตรงนี้)
    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE + 100, INPUT_SIZE + 100)), # ขยายใหญ่ก่อน
        transforms.CenterCrop(INPUT_SIZE),                       # ตัดเอาแค่ตรงกลาง 256x256 (ซูมเข้า)
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Error: หาไฟล์รูปไม่เจอที่ {IMAGE_PATH}")
        return

    original_image = Image.open(IMAGE_PATH).convert("RGB")
    image_tensor = transform(original_image).unsqueeze(0).cuda()

    # 3. ให้ AI ทำนาย (Inference)
    with torch.no_grad():
        ret = model(image_tensor)
    
    # ดึงค่า Heatmap ออกมา
    anomaly_map = ret["anomaly_map"].cpu().numpy()[0, 0]

    # 4. วาดรูปโชว์
    print("✨ แสดงผลลัพธ์...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # รูปที่ 1: ต้นฉบับ
    axes[0].imshow(original_image.resize((INPUT_SIZE, INPUT_SIZE)))
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    # รูปที่ 2: Heatmap (แผนที่ความร้อน)
    im = axes[1].imshow(anomaly_map, cmap='jet') 
    axes[1].set_title("AI Heatmap (Red = Defect)")
    axes[1].axis('off')
    
    # รูปที่ 3: Overlay (เอา Heatmap แปะทับรูปจริง)
    axes[2].imshow(original_image.resize((INPUT_SIZE, INPUT_SIZE)))
    axes[2].imshow(anomaly_map, cmap='jet', alpha=0.5) # alpha คือความโปร่งใส
    axes[2].set_title("Overlay Check")
    axes[2].axis('off')

    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.show()

if __name__ == "__main__":
    test_one_image()