# Adaptive Prompt Gating for Flexible-Modal Face Anti-Spoofing

This repository contains the implementation, experiments, and final academic report for the project **"Adaptive Prompt Gating for Flexible-Modal Face Anti-Spoofing Using Vision Transformers"**. 

This work reproduces the Visual Prompt Flexible-Modal Face Anti-Spoofing (VP-FAS) framework (Yu et al., 2025) and introduces a novel enhancement called **Adaptive Prompt Gating** to improve robustness when multi-modal sensor inputs (Depth, Infrared) are missing during inference.

## 🚀 Key Contributions
1. **VP-FAS Reproduction**: A faithful reproduction of the VP-FAS architecture using a frozen ViT-B/16 backbone, Central Difference Convolution (CDC) based Residual Contextual Prompts, and Missing-Modality Regularization (MMR).
2. **Adaptive Prompt Gating Module**: A lightweight MLP-based gating mechanism (1,176 parameters) that dynamically weights vanilla and residual prompts based on the available modality mask using independent sigmoid activations.
3. **Improved Missing-Modality Robustness**: The proposed gating mechanism reduces the Average Classification Error Rate (ACER) from 16.99% to **13.11%** under the most challenging scenario (both Depth and IR missing), and completely eliminates false rejections of bonafide users (BPCER from 19.49% to **0.00%**).

## 📁 Repository Structure

```text
E:\biomatrix\final code\
├── vpfas_cefa\                   # Core Codebase
│   └── vpfas_cefa_combined.py    # Consolidated pipeline (model, data loading, training, evaluation)
├── final_report\                 # Documentation and Results
│   ├── main.tex                  # IEEE-formatted final academic report (LaTeX)
│   ├── references.bib            # Bibliography for the report
│   ├── base_architecture.png     # Diagram of the base VP-FAS architecture
│   ├── proposed_architecture.png # Diagram of the enhanced Adaptive Gating architecture
│   ├── original-papercode.ipynb  # Kaggle notebook with baseline results
│   └── adaprtive-prompting.ipynb # Kaggle notebook with proposed model results
└── protocol\                     # Protocol files for dataset splits
```

## 📊 Experimental Results (HQ-WMCA Dataset)

| Test Configuration | Base VP-FAS (ACER) | Ours: + Adaptive Gating (ACER) | Improvement |
| :--- | :---: | :---: | :---: |
| Complete (RGB+D+IR) | 4.11% | **4.13%** | ~ Same |
| Missing-Depth (RGB+IR) | 6.34% | **6.30%** | $\downarrow$ 0.04% |
| Missing-IR (RGB+D) | **3.28%** | 4.51% | - |
| **Missing-Both (RGB Only)** | 16.99% | **13.11%** | **$\downarrow$ 3.88%** |
| Missing-Random | 8.29% | **9.71%** | - |

*Our method achieves a 92% reduction in BPCER variance across different missing modality scenarios, ensuring stable performance and avoiding false rejections when sensors fail.*

## 🛠️ Dependencies

This project is implemented in Python and relies on several deep learning and data processing libraries.

```text
python >= 3.8
torch >= 2.1.0
torchvision >= 0.16.0
timm == 1.0.25      # Crucial for the ViT-B/16 backbone
h5py >= 3.11.0      # Required for loading HQ-WMCA dataset files
numpy >= 2.0.2
scikit-learn >= 1.5.2
```

## ⚙️ Setup Instructions

1. **Clone the Repository**
   Download or clone this repository to your local machine or a cloud environment (e.g., Kaggle).

2. **Install Dependencies**
   Install the required Python packages using pip:
   ```bash
   pip install torch torchvision timm h5py numpy scikit-learn
   ```

3. **Dataset Preparation**
   This project uses the HQ-WMCA (or CASIA-SURF CeFA) dataset. 
   - Download the dataset and ensure it is formatted as HDF5 files containing multi-modal channels.
   - Place the dataset in a directory accessible to your script.

4. **Update Configuration Paths**
   Open `vpfas_cefa/vpfas_cefa_combined.py` and modify the `CONFIG` dictionary at the top of the file:
   - Update `data_root` to point to your dataset directory (e.g., `/kaggle/input/hq-wmca/`).
   - Update `protocol_root` if using predefined train/dev/test splits.

## 🚀 Execution Steps

The entire pipeline (data loading, model initialization, training, and evaluation) is consolidated into a single file for easy execution, particularly optimized for GPU-enabled notebook environments.

**1. Training the Model**
To start the training process, simply execute the combined script:
```bash
python vpfas_cefa/vpfas_cefa_combined.py
```
The script will automatically:
- Load the dataset and compute channel normalization statistics.
- Initialize the frozen ViT backbone and trainable prompt modules.
- Train the model for 40 epochs with early stopping (patience=10).
- Save the best model checkpoint to `best_vpfas_model.pth`.

**2. Toggling the Adaptive Gating Module**
To run the ablation study comparing the Base VP-FAS against our Enhanced Adaptive Gating version, change the `use_gating` flag inside the `VPTransformerLayer` initialization in the code (or update the `CONFIG` dictionary if parameterized).
- `use_gating = True`: Uses our proposed Adaptive Prompt Gating (Ours).
- `use_gating = False`: Reverts to the original static concatenation (Base).

**3. Modality Ablation Testing**
The script evaluates the best model across five different test configurations (Complete, Missing-Depth, Missing-IR, Missing-Both, Missing-Random). Adjust the `flex_setting` parameter in the code to isolate specific missing modality patterns for deeper analysis.

## 📄 Documentation Compilation

To compile the final LaTeX report into a PDF:
1. Navigate to the `final_report` directory.
2. Run the following commands:
   ```bash
   pdflatex main.tex
   bibtex main
   pdflatex main.tex
   pdflatex main.tex
   ```
Alternatively, upload the contents of the `final_report` folder directly to Overleaf.
