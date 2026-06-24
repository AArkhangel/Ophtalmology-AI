import torch
import numpy as np

def dice_score(pred, target, smooth=1e-6):
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

def iou_score(pred, target, smooth=1e-6):
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def compute_metrics(model, dataloader, device='cpu'):
    model.eval()
    dice_total = 0
    iou_total = 0
    
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            outputs = (outputs > 0.5).float()
            
            dice_total += dice_score(outputs, masks).item()
            iou_total += iou_score(outputs, masks).item()
    
    return dice_total / len(dataloader), iou_total / len(dataloader)
