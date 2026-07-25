import json
import os

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.models.feature_extraction import create_feature_extractor

matplotlib.use('Agg')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, 'E1.jpeg')
MODEL_PATH = os.path.join(BASE_DIR, 'ASL2_model.pth')
CLASS_NAMES_PATH = os.path.join(BASE_DIR, 'class_names.json')
OUTPUT_PATH = os.path.join(BASE_DIR, 'feature_extraction_visual.png')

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

return_nodes = {
    'layer1': 'layer1',
    'layer2': 'layer2',
    'layer3': 'layer3',
    'layer4': 'layer4',
}

extractor = create_feature_extractor(model, return_nodes=return_nodes)

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f'Could not find {IMAGE_PATH}. Add a test image to this folder first.')

original_img = Image.open(IMAGE_PATH).convert('RGB')
input_tensor = preprocess(original_img).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    features = extractor(input_tensor)
    logits = model(input_tensor)
    probabilities = torch.softmax(logits, dim=1)
    pred_idx = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][pred_idx].item() * 100

predicted_label = idx_to_class[pred_idx]
print(f'Prediction: {predicted_label} ({confidence:.2f}%)')

fig, axes = plt.subplots(1, 5, figsize=(20, 5))
axes[0].imshow(original_img)
axes[0].set_title(f'Predicted: {predicted_label} ({confidence:.1f}%)', fontsize=14, color='green', weight='bold')
axes[0].axis('off')

layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
for i, layer_name in enumerate(layer_names):
    layer_tensor = features[layer_name].squeeze(0).cpu()
    heatmap = torch.mean(layer_tensor, dim=0).numpy()
    ax = axes[i + 1]
    ax.imshow(heatmap, cmap='viridis')
    ax.set_title(layer_name.capitalize(), fontsize=14)
    ax.axis('off')

plt.tight_layout()
plt.suptitle('ResNet50 Feature Extraction (ASL Model)', fontsize=18, y=1.05)
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
print(f'Saved visualization to {OUTPUT_PATH}')
