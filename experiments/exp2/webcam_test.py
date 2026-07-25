import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'ASL2_model.pth')
CLASS_NAMES_PATH = os.path.join(BASE_DIR, 'class_names.json')

NUM_CLASSES = 29
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as handle:
    class_mapping = json.load(handle)
idx_to_class = {int(key): value for key, value in class_mapping.items()}

print(f'Using device: {DEVICE}')
print('Loading model...')

model = models.resnet50(weights=None)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(inplace=True),
    nn.Dropout(0.4),
    nn.Linear(512, NUM_CLASSES),
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print('Model ready')

target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('Unable to access the webcam.')

use_grad_cam = False
skip_frames = 5
frame_counter = 0
current_prediction = 'Waiting...'
current_heatmap = None

print("\nControls:")
print("- Press 'g' to toggle Grad-CAM")
print("- Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = cv2.flip(frame, 1)
    height, width, _ = display_frame.shape
    roi_size = 300
    x1 = (width // 2) - (roi_size // 2)
    y1 = (height // 2) - (roi_size // 2)
    x2 = x1 + roi_size
    y2 = y1 + roi_size

    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    roi_mirrored = display_frame[y1:y2, x1:x2]
    roi_for_model = cv2.flip(roi_mirrored, 1)
    roi_rgb = cv2.cvtColor(roi_for_model, cv2.COLOR_BGR2RGB)

    if frame_counter % skip_frames == 0:
        input_tensor = preprocess(roi_rgb).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            outputs = model(input_tensor)
            _, predicted_idx = torch.max(outputs, 1)
            current_prediction = idx_to_class[predicted_idx.item()]

        if use_grad_cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
            rgb_image = cv2.resize(roi_rgb, (224, 224)).astype(np.float32) / 255.0
            cam_image = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)
            current_heatmap = cv2.flip(cam_image, 1)
            current_heatmap = cv2.resize(current_heatmap, (roi_size, roi_size))
            current_heatmap = cv2.cvtColor(current_heatmap, cv2.COLOR_RGB2BGR)

    cv2.putText(display_frame, f'Sign: {current_prediction}', (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if use_grad_cam and current_heatmap is not None:
        display_frame[y1:y2, x1:x2] = current_heatmap
        cv2.putText(display_frame, 'Grad-CAM: ON', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(display_frame, 'Grad-CAM: OFF', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow('ASL Research - Real Time Test', display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('g'):
        use_grad_cam = not use_grad_cam

    frame_counter += 1

cap.release()
cv2.destroyAllWindows()