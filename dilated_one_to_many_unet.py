import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """
    Standard block containing:
    (Conv2d -> BatchNorm2d -> LeakyReLU) * 2
    Uses LeakyReLU (negative_slope=0.3) as specified in the paper.
    """
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.3, inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class DownsampleBlock(nn.Module):
    """
    Downsamples the feature map using MaxPool2d and applies a DoubleConv block.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.pool(x))

class UpsampleBlock(nn.Module):
    """
    Upsamples the feature map (using ConvTranspose2d) and concatenates skip connection(s),
    followed by a DoubleConv block.
    """
    def __init__(self, in_channels, out_channels, concat_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + concat_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle cases where feature map sizes differ slightly due to odd dimensions
        diff_y = skip.size()[2] - x.size()[2]
        diff_x = skip.size()[3] - x.size()[3]
        x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        
        # Concatenate along the channel dimension
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class DilationNetwork(nn.Module):
    """
    Multi-stream dilation network applied at the final concatenation layer.
    Uses parallel branches with varying dilation rates to capture multi-scale context
    without losing spatial resolution.
    """
    def __init__(self, in_channels, out_channels=64):
        super().__init__()
        # Parallel dilated convolutions with dilation rates: 1, 2, 4, 8
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.3, inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.3, inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.3, inplace=True)
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.3, inplace=True)
        )

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        # Concatenate multi-scale representations
        return torch.cat([b1, b2, b3, b4], dim=1)

class DilatedOneToManyUNet(nn.Module):
    """
    Dilated One-to-Many U-Net Model for Medical Image Segmentation.
    
    Structure:
    - 4 rows of encoder-decoder structures.
    - Symmetrical rows where downstream rows are extensions of upstream row blocks.
    - Row-level connections and skip connections between corresponding blocks.
    - Concatenation of the final decoder outputs of the last three rows.
    - A multi-stream dilation network that enhances features for small targets.
    """
    def __init__(self, in_channels=1, num_classes=1, base_channels=64):
        super().__init__()
        
        # --- ENCODERS ---
        # Row 1 Encoder
        self.enc1_1 = DoubleConv(in_channels, base_channels)
        self.enc1_2 = DownsampleBlock(base_channels, base_channels * 2)
        self.enc1_3 = DownsampleBlock(base_channels * 2, base_channels * 4)

        # Row 2 Encoder (Extended Block 1)
        self.enc2_1 = DoubleConv(base_channels, base_channels)
        self.enc2_2 = DownsampleBlock(base_channels, base_channels * 2)
        self.enc2_3 = DownsampleBlock(base_channels * 2, base_channels * 4)

        # Row 3 Encoder (Extended Block 2)
        self.enc3_2 = DoubleConv(base_channels * 2, base_channels * 2)
        self.enc3_3 = DownsampleBlock(base_channels * 2, base_channels * 4)

        # Row 4 Encoder (Extended Block 3)
        self.enc4_3 = DoubleConv(base_channels * 4, base_channels * 4)

        # --- DECODERS ---
        # Row 1 Decoder
        self.dec1_3 = DoubleConv(base_channels * 4, base_channels * 4)
        self.dec1_2 = UpsampleBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.dec1_1 = UpsampleBlock(base_channels * 2, base_channels, base_channels)

        # Row 2 Decoder
        # dec2_3 takes input from enc2_3 + dec1_3 output
        self.dec2_3 = DoubleConv(base_channels * 8, base_channels * 4)
        self.dec2_2 = UpsampleBlock(base_channels * 4, base_channels * 2, base_channels * 4) # skip: enc2_2 + dec1_2
        self.dec2_1 = UpsampleBlock(base_channels * 2, base_channels, base_channels * 2) # skip: enc2_1 + dec1_1

        # Row 3 Decoder
        self.dec3_3 = DoubleConv(base_channels * 8, base_channels * 4) # skip: enc3_3 + dec2_3
        self.dec3_2 = UpsampleBlock(base_channels * 4, base_channels * 2, base_channels * 4) # skip: enc3_2 + dec2_2
        self.dec3_1 = UpsampleBlock(base_channels * 2, base_channels, base_channels) # skip: dec2_1 only

        # Row 4 Decoder
        self.dec4_3 = DoubleConv(base_channels * 8, base_channels * 4) # skip: enc4_3 + dec3_3
        self.dec4_2 = UpsampleBlock(base_channels * 4, base_channels * 2, base_channels * 2) # skip: dec3_2
        self.dec4_1 = UpsampleBlock(base_channels * 2, base_channels, base_channels) # skip: dec3_1

        # --- FINAL LAYERS ---
        # Concatenates outputs of dec2_1, dec3_1, and dec4_1 (base_channels * 3 = 192 channels)
        self.dilation_net = DilationNetwork(in_channels=base_channels * 3, out_channels=base_channels)
        
        # Dilation net outputs 4 branches * base_channels = 256 channels
        self.final_conv = nn.Conv2d(base_channels * 4, num_classes, kernel_size=1)

    def forward(self, x):
        # --- Encoder Forward Path ---
        # Row 1
        e11 = self.enc1_1(x)
        e12 = self.enc1_2(e11)
        e13 = self.enc1_3(e12)

        # Row 2
        e21 = self.enc2_1(e11)
        e22 = self.enc2_2(e21) + e12
        e23 = self.enc2_3(e22) + e13

        # Row 3
        e32 = self.enc3_2(e22)
        e33 = self.enc3_3(e32) + e23

        # Row 4
        e43 = self.enc4_3(e33)

        # --- Decoder Forward Path ---
        # Row 1
        d13 = self.dec1_3(e13)
        d12 = self.dec1_2(d13, e12)
        d11 = self.dec1_1(d12, e11)

        # Row 2
        d23 = self.dec2_3(torch.cat([e23, d13], dim=1))
        d22 = self.dec2_2(d23, torch.cat([e22, d12], dim=1))
        d21 = self.dec2_1(d22, torch.cat([e21, d11], dim=1))

        # Row 3
        d33 = self.dec3_3(torch.cat([e33, d23], dim=1))
        d32 = self.dec3_2(d33, torch.cat([e32, d22], dim=1))
        d31 = self.dec3_1(d32, d21)

        # Row 4
        d43 = self.dec4_3(torch.cat([e43, d33], dim=1))
        d42 = self.dec4_2(d43, d32)
        d41 = self.dec4_1(d42, d31)

        # --- Aggregation and Dilation Network ---
        # Concatenate decoder outputs from the last three rows
        agg = torch.cat([d21, d31, d41], dim=1)
        
        # Pass through multi-stream dilated convs
        dilated_features = self.dilation_net(agg)
        
        # Predict final segmentation map
        output = self.final_conv(dilated_features)
        return output


# Unit test to verify shape consistency
if __name__ == "__main__":
    # Input size: Batch=2, Channel=1 (e.g. grayscale medical scans), Height=256, Width=256
    model = DilatedOneToManyUNet(in_channels=1, num_classes=1, base_channels=64)
    dummy_input = torch.randn(2, 1, 256, 256)
    output = model(dummy_input)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (2, 1, 256, 256), "Output shape mismatch!"
    print("Success: Model successfully processes input and yields expected output shape.")
