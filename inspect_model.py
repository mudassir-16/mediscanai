import torch
checkpoint = torch.load('models/vit_model.pth', map_location='cpu')
for k, v in checkpoint.items():
    if 'classifier' in k:
        print(f"{k}: {v.shape}")
    if 'vit.embeddings.patch_embeddings.projection.weight' in k:
        print(f"{k}: {v.shape}")
    if 'vit.encoder.layer.0.attention.attention.query.weight' in k:
        print(f"{k}: {v.shape}")
