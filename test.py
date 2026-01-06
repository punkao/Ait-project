import torch
import yaml
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms
import fastflow
import os

# ================= โซนแก้ไขค่า (Edit Here) =================
# 1. Path หลักของ Dataset
DATA_ROOT = 'D:\\Ai project 1\\archive\\bottle'

# 2. ไฟล์ Config และ Model (ใช้ตัวเดิม)
CONFIG_PATH = 'D:\\Ai project 1\\FastFlow\\configs\\resnet18.yaml'
CHECKPOINT_PATH = 'D:\\Ai project 1\\FastFlow\\_fastflow_experiment_checkpoints\\exp8\\109.pt' 

# 3. รายชื่อรูปที่ต้องการนำมาเปรียบเทียบ (เลือกมาหลายๆ แบบ)
# ** ใส่ Path ต่อจาก DATA_ROOT **
TEST_IMAGES = [
    'test/good/000.png',           # รูปดี
    'test/broken_large/005.png',   # แตกใหญ่
    'test/broken_small/015.png',   # แตกเล็ก
    'test/contamination/012.png'   # มีสิ่งปนเปื้อน
]
# =========================================================

def load_model_and_transform():
    # โหลด Config
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    input_size = config["input_size"]

    # สร้างและโหลดโมเดล
    model = fastflow.FastFlow(
        backbone_name=config["backbone_name"],
        flow_steps=config["flow_step"],
        input_size=config["input_size"],
        conv3x3_only=config["conv3x3_only"],
        hidden_ratio=config["hidden_ratio"],
    )
    print(f"Loading model from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.cuda()
    model.eval()

    # Transform
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, transform, input_size

def get_image_and_mask(rel_path, input_size, transform):
    # 1. โหลดรูปต้นฉบับ
    img_full_path = os.path.join(DATA_ROOT, rel_path)
    if not os.path.exists(img_full_path):
        print(f"Error: ไม่พบไฟล์ {img_full_path}")
        return None, None, None
        
    original_image = Image.open(img_full_path).convert("RGB")
    image_tensor = transform(original_image).unsqueeze(0).cuda()
    original_resized = original_image.resize((input_size, input_size))

    # 2. หาไฟล์เฉลย (Ground Truth Mask)
    # เปลี่ยน path จาก test -> ground_truth และ .png -> _mask.png
    mask_rel_path = rel_path.replace('test', 'ground_truth').replace('.png', '_mask.png')
    mask_full_path = os.path.join(DATA_ROOT, mask_rel_path)

    if os.path.exists(mask_full_path) and 'good' not in rel_path:
        # ถ้ามีไฟล์ mask และไม่ใช่ของดี ให้โหลดมา
        mask_image = Image.open(mask_full_path).convert("L") # ขาวดำ
        mask_image = mask_image.resize((input_size, input_size))
    else:
        # ถ้าหาไม่เจอ หรือเป็นของดี ให้สร้างภาพสีดำล้วน (ไม่มีตำหนิ)
        mask_image = Image.new('L', (input_size, input_size), color=0)

    return original_resized, mask_image, image_tensor

def visualize_comparison():
    model, transform, input_size = load_model_and_transform()
    num_images = len(TEST_IMAGES)
    
    # สร้างตาราง 3 แถว, N คอลัมน์
    fig, axes = plt.subplots(3, num_images, figsize=(3 * num_images, 8))
    
    # กรณีมีรูปเดียว axes จะไม่เป็น array 2 มิติ ต้องแปลงก่อน
    if num_images == 1: axes = axes.reshape(3, 1)

    # ตั้งชื่อแถว
    rows_titles = ['Original', 'Ground Truth', 'AI Prediction']
    for i in range(3): axes[i, 0].set_ylabel(rows_titles[i], fontsize=12, fontweight='bold')

    print("Processing images...")
    for i, img_path in enumerate(TEST_IMAGES):
        # ดึงข้อมูลภาพและ Mask
        orig_img, mask_img, img_tensor = get_image_and_mask(img_path, input_size, transform)
        if orig_img is None: continue

        # ให้ AI ทำนาย
        with torch.no_grad():
            ret = model(img_tensor)
        anomaly_map = ret["anomaly_map"].cpu().numpy()[0, 0]

        # --- วาดลงตาราง ---
        # แถวที่ 1: รูปต้นฉบับ
        axes[0, i].imshow(orig_img)
        axes[0, i].set_title(img_path.split('/')[-2], fontsize=9) # ชื่อโฟลเดอร์ (ประเภทตำหนิ)
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])

        # แถวที่ 2: เฉลย (Mask)
        axes[1, i].imshow(mask_img, cmap='gray', vmin=0, vmax=255)
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])

        # แถวที่ 3: ผลทำนาย AI (Heatmap)
        im = axes[2, i].imshow(anomaly_map, cmap='jet')
        axes[2, i].set_xticks([])
        axes[2, i].set_yticks([])

    plt.tight_layout()
    print("Done! Displaying comparison.")
    plt.show()

if __name__ == "__main__":
    visualize_comparison()