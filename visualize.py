import torch
import yaml
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import fastflow  # เรียกใช้ไฟล์ fastflow.py ที่มีอยู่แล้ว
import os

# ================= โซนแก้ไขค่า (Edit Here) =================
# 1. ไฟล์ Config (ใช้ตัวเดิมกับที่เทรน)
CONFIG_PATH = 'D:\\Ai project 1\\FastFlow\\configs\\resnet18.yaml'

# 2. ไฟล์โมเดลที่เทรนเสร็จแล้ว (แก้เลข exp และชื่อไฟล์ให้ตรงกับของคุณ)
CHECKPOINT_PATH = 'D:\\Ai project 1\\FastFlow\\_fastflow_experiment_checkpoints\\exp8\\109.pt' 

# 3. รูปที่จะเอามาเทส (เลือกรูปขวดแตกมาลองดู)
# ลองเปลี่ยนเลข 000.png เป็น 001.png, 002.png ได้
IMAGE_PATH = 'D:\\Ai project 1\\archive\\bottle\\test\\broken_large\\000.png' 
# =========================================================

def visualize():
    # 1. โหลดการตั้งค่า
    print(f"Loading config from {CONFIG_PATH}...")
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)

    # 2. สร้างโมเดลเปล่าๆ
    model = fastflow.FastFlow(
        backbone_name=config["backbone_name"],
        flow_steps=config["flow_step"],
        input_size=config["input_size"],
        conv3x3_only=config["conv3x3_only"],
        hidden_ratio=config["hidden_ratio"],
    )
    
    # 3. โหลดสมอง (Weights) ใส่เข้าไป
    print(f"Loading model from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.cuda() # ย้ายไป GPU
    model.eval() # ปิดโหมดเทรน

    # 4. เตรียมรูปภาพ
    input_size = config["input_size"]
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if not os.path.exists(IMAGE_PATH):
        print(f"Error: หาไฟล์รูปไม่เจอที่ {IMAGE_PATH}")
        return

    original_image = Image.open(IMAGE_PATH).convert("RGB")
    image_tensor = transform(original_image).unsqueeze(0).cuda()

    # 5. ให้ AI ทำนายผล (Inference)
    print("Processing image...")
    with torch.no_grad():
        ret = model(image_tensor)
    
    # ดึงแผนที่ความร้อน (Anomaly Map) ออกมา
    anomaly_map = ret["anomaly_map"].cpu().numpy()[0, 0]

    # 6. วาดรูปโชว์
    print("Displaying result...")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # รูปซ้าย: ต้นฉบับ
    axes[0].imshow(original_image.resize((input_size, input_size)))
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    # รูปขวา: Heatmap (สีแดง = รอยแตก)
    im = axes[1].imshow(anomaly_map, cmap='jet') 
    axes[1].set_title("Anomaly Heatmap")
    axes[1].axis('off')
    
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.show()

if __name__ == "__main__":
    visualize()