# Dilated One-to-Many U-Net for Medical Image Segmentation

An implementation of the **Dilated One-to-Many U-Net** architecture designed for medical image segmentation and damage quantification. This model addresses challenges in domain/modality generalization and enhances the detection of small targets.

---

## 🚀 Key Architectural Features
1. **Four-Row Encoder-Decoder Design**: Parallel pathways process features at different scales, preventing detail loss compared to standard single-path U-Nets.
2. **One-to-Many Propagation**: Downstream encoder blocks extend early representations via multi-scale skip connections.
3. **Multi-Stream Dilation Network**: Uses parallel convolutions with varying dilation rates ($1, 2, 4, 8$) at the concatenation layer to preserve spatial resolution and contextual boundaries.
4. **LeakyReLU Activations**: Combats dying ReLU problems in deep feature layers.

---

## 📁 Repository Structure
* **[dilated_one_to_many_unet.py](dilated_one_to_many_unet.py)**: Modular PyTorch implementation of the network layers.
* **[damage_calculator.py](damage_calculator.py)**: Tools to predict damage percentages using either segmentation-mask ratios or direct scalar regression.
* **[report_generator.py](report_generator.py)**: Compile clinical PDF reports using ReportLab with high-fidelity formatting, custom page decorations, and side-by-side scan overlays.
* **[server.py](server.py)**: Simple Python web server providing the static clinical dashboard and the `/api/generate_report` API backend.
* **[requirements.txt](requirements.txt)**: List of dependencies (`torch`, `numpy`, `torchvision`, `Pillow`, `reportlab`).
* **[index.html](index.html)**, **[styles.css](styles.css)**, **[app.js](app.js)**: A local browser-based clinical dashboard to visualize segmented scans.
* **[input/medical_scan_mockup.jpg](input/medical_scan_mockup.jpg)**: High-resolution demo MRI scan loaded in the UI.

---

## 🛠️ Setup & Installation

### 1. Install Dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Run the Interactive Dashboard
To launch the interactive clinical web UI locally with the PDF Report Generation API backend:
```bash
python3 server.py
```
Then navigate to **http://localhost:8000** in your browser.

*(Note: You can still run the static dashboard using `python3 -m http.server 8000`, but the interactive PDF report download button requires running `server.py` to compile the PDF on-demand.)*

---

## 💻 Code Usage

### 1. Segment Images via PyTorch
```python
import torch
from dilated_one_to_many_unet import DilatedOneToManyUNet

# Initialize model
model = DilatedOneToManyUNet(in_channels=1, num_classes=1, base_channels=64)

# Dummy medical image tensor (Batch, Channels, Height, Width)
dummy_scan = torch.randn(1, 1, 256, 256)
segmentation_mask = model(dummy_scan)

print("Output Mask Shape:", segmentation_mask.shape)
```

### 2. Predict Damage Percentage
You can calculate damage using two methodologies implemented in `damage_calculator.py`:

#### Option A: Segmentation Mask Ratio (Recommended)
```python
from damage_calculator import calculate_damage_percentage_from_mask

# Pass the output logits from the segmentation model
damage_pct = calculate_damage_percentage_from_mask(segmentation_mask, threshold=0.5)
print(f"Target Damage Area: {damage_pct:.2f}%")
```

#### Option B: Direct Scalar Regression
```python
from damage_calculator import DilatedOneToManyUNetRegression

regression_model = DilatedOneToManyUNetRegression(in_channels=1, base_channels=64)
damage_pct = regression_model(dummy_scan)

print(f"Direct Predicted Damage: {damage_pct.item():.2f}%")
```

---

## 📊 References & Citation
* **Paper Title**: *Performance Analysis of Dilated One-to-Many U-Net Model for Medical Image Segmentation*
* **Journal**: *IEEE Access* (2024)
* **DOI**: [10.1109/ACCESS.2024.3522022](https://doi.org/10.1109/ACCESS.2024.3522022)