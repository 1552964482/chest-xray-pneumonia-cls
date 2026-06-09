Baseline settings
- model: ResNet18 (pretrained ImageNet)
- task: binary classification (NORMAL vs PNEUMONIA)
- image_size: 224
- loss: weighted cross-entropy (computed from train split)
- optimizer: AdamW (lr=3e-4, weight_decay=1e-4)
- epochs: 12
- batch_size: 32
