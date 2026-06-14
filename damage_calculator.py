# pyrefly: ignore [missing-import]
import torch
import torch.nn as nn
from dilated_one_to_many_unet import DilatedOneToManyUNet

# =====================================================================
# Approach 1: Segmentation-Based Damage Percentage (Recommended)
# =====================================================================
def calculate_damage_percentage_from_mask(mask_prediction, threshold=0.5):
    """
    Calculates the percentage of damaged pixels in a predicted segmentation mask.
    
    Args:
        mask_prediction (torch.Tensor or numpy.ndarray): Raw logits or sigmoid probabilities.
        threshold (float): Threshold to binarize predictions.
        
    Returns:
        float: Damage percentage (0.0 to 100.0).
    """
    if isinstance(mask_prediction, torch.Tensor):
        # Convert logits to probability if needed
        if mask_prediction.max() > 1.0 or mask_prediction.min() < 0.0:
            probs = torch.sigmoid(mask_prediction)
        else:
            probs = mask_prediction
            
        binary_mask = (probs >= threshold).float()
        damaged_pixels = torch.sum(binary_mask).item()
        total_pixels = binary_mask.numel()
    else:
        # Assuming numpy array
        import numpy as np
        if mask_prediction.max() > 1.0 or mask_prediction.min() < 0.0:
            # Simple sigmoid approximation
            probs = 1 / (1 + np.exp(-mask_prediction))
        else:
            probs = mask_prediction
            
        binary_mask = (probs >= threshold).astype(float)
        damaged_pixels = np.sum(binary_mask)
        total_pixels = binary_mask.size
        
    damage_percentage = (damaged_pixels / total_pixels) * 100.0
    return damage_percentage


# =====================================================================
# Approach 2: Direct Damage Percentage Regression
# =====================================================================
class DilatedOneToManyUNetRegression(nn.Module):
    """
    Modified Dilated One-to-Many U-Net for direct scalar regression.
    Instead of outputting a pixel-level segmentation mask, this model
    applies Global Average Pooling and a Fully Connected head to output
    a single scalar representing the damage percentage (0.0 to 100.0).
    """
    def __init__(self, in_channels=1, base_channels=64):
        super().__init__()
        # Use the base Dilated One-to-Many UNet backbone to extract features.
        # We output a feature map with base_channels * 4 channels (256 channels)
        # from the dilation network output before the final 1x1 convolution.
        self.unet_backbone = DilatedOneToManyUNet(
            in_channels=in_channels, 
            num_classes=base_channels * 4, 
            base_channels=base_channels
        )
        
        # Global Pooling to collapse spatial dimensions (H x W) to (1 x 1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Regression Head
        self.regression_head = nn.Sequential(
            nn.Linear(base_channels * 4, 128),
            nn.LeakyReLU(negative_slope=0.3),
            nn.Dropout(0.2),
            nn.Linear(128, 32),
            nn.LeakyReLU(negative_slope=0.3),
            nn.Linear(32, 1),
            nn.Sigmoid() # Outputs a value between 0.0 and 1.0 (multiply by 100 for percentage)
        )

    def forward(self, x):
        # 1. Extract multi-scale feature maps from UNet backbone
        features = self.unet_backbone(x)
        
        # 2. Collapse spatial dimensions (Batch, Channels, 1, 1)
        pooled = self.global_pool(features)
        
        # 3. Flatten features (Batch, Channels)
        flat = torch.flatten(pooled, 1)
        
        # 4. Predict damage fraction (0.0 to 1.0)
        damage_fraction = self.regression_head(flat)
        
        # 5. Convert to percentage (0.0 to 100.0)
        return damage_fraction * 100.0


# =====================================================================
# Demonstration & Usage Example
# =====================================================================
if __name__ == "__main__":
    print("Testing Damage Calculator Script...\n")
    
    # --- Example 1: Segmentation-Based Damage Percentage ---
    print("--- Example 1: Segmentation-Based ---")
    # Simulate a predicted mask (e.g. 256x256 image with ~25% damage area)
    dummy_logits = torch.randn(1, 1, 256, 256)
    # Artificially set a region to be highly positive (damaged)
    dummy_logits[:, :, 50:150, 50:150] = 5.0 
    
    pct = calculate_damage_percentage_from_mask(dummy_logits, threshold=0.5)
    print(f"Calculated damage percentage from segmentation mask: {pct:.2f}%")
    
    # --- Example 2: Direct Regression Model ---
    print("\n--- Example 2: Direct Regression Model ---")
    reg_model = DilatedOneToManyUNetRegression(in_channels=1, base_channels=64)
    dummy_image = torch.randn(2, 1, 256, 256) # Batch size = 2
    
    predicted_damage = reg_model(dummy_image)
    print(f"Input image shape: {dummy_image.shape}")
    print(f"Predicted damage percentage output:")
    for i, pred in enumerate(predicted_damage):
        print(f"  Image {i+1}: {pred.item():.2f}%")
