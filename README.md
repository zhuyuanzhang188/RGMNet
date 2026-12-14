# RGMNet

This repository contains the research code for RGMNet, a spatiotemporal EEG modeling framework for epileptic seizure prediction. RGMNet integrates grouped residual convolution, graph attention, and Mamba-based temporal modeling through residual feature fusion.

## Repository Contents

- `models/`: independent PyTorch model implementations.
- `utils/`: EEG preprocessing, data loading, K-of-N post-processing, and evaluation metrics.
- `test.py`: functional testing and model evaluation.
- `count_params.py`: model parameter counting.

## Models

| Model | Description |
| --- | --- |
| RGMNet | Grouped residual convolution + GAT + Mamba |
| CNN | Convolutional neural network |
| ResNet | Residual neural network |
| RDA | Residual network with dual attention |
| CNN-LSTM | CNN + LSTM |
| GAT-TCN | GAT + TCN (Ji et al., 2024) |
| Gatformer | GAT + Transformer (Wang et al., 2023) |

CNN, ResNet, RDA, and CNN-LSTM are reconstructed reference implementations. GAT-TCN and Gatformer are independently implemented and adapted to STFT features using Pearson correlation graphs.

## Environment

**Model environment:**

- Ubuntu (WSL2)
- Python 3.10.20
- PyTorch 2.6.0+cu118
- CUDA 11.8
- cuDNN 9.1.0
- Mamba-SSM 2.3.1
- Causal-Conv1D 1.6.1
- NVIDIA GeForce GTX 1650

**Preprocessing environment:**

- Windows
- Python 3.9.25
- NumPy 1.26.4
- SciPy 1.13.1
- STFT 0.5.2

Package dependencies are listed in `requirements.txt`.

## Model Inputs

The input format is `(B, 1, C, T, F)`. For 15 s EEG windows, the default input shape is `(B, 1, 22, 29, 114)`. Each model outputs one binary classification logit per sample.

RGMNet uses a learnable graph, mid-level Mamba, GroupNorm, and residual feature fusion. Model configurations should match the supplied checkpoint.

## Preprocessing

`utils/preprocessing.py` includes EEG channel selection, segment extraction, window segmentation, STFT, leave-one-seizure-out splitting, and HDF5 storage for CHB-MIT.

The window duration is controlled by `numts`. The preprocessing routines use log-magnitude clipping.

Datasets considered in this study:

- [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)
- [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/1.0.0/)

The included preprocessing implementation is specific to CHB-MIT.

## Testing

Run functional tests:

```bash
python test.py --mode demo
```

Evaluate a test split using a compatible model checkpoint:

```bash
python test.py --mode evaluate --model rgmnet --data_path test.h5 --checkpoint best_model.pt --meta_path test_meta.csv --output results
```

The HDF5 file contains input features `X` and binary labels `y`. Timestamp and seizure metadata are required for event-level evaluation.

The default evaluation settings are:

| Parameter | Value |
| --- | --- |
| Window length | 15 s |
| Probability threshold | 0.40 |
| K-of-N | 8-of-10 |
| SOP | 30 min |
| SPH | 5 min |
| Refractory period | 30 min |

Event evaluation uses window-center timestamps and file-row voting. FPR/h assumes nonoverlapping interictal windows.

## Parameter Counting

```bash
python count_params.py
```

Parameter counts include all registered model parameters.

## References

- Ji et al. Epileptic Seizure Prediction Using Spatiotemporal Feature Fusion on EEG. *International Journal of Neural Systems*, 2024. DOI: 10.1142/S0129065724500412.
- Wang et al. Combining temporal and spatial attention for seizure prediction. *Health Information Science and Systems*, 2023. DOI: 10.1007/s13755-023-00239-6.
- Truong et al. Convolutional neural networks for seizure prediction using intracranial and scalp electroencephalogram. *Neural Networks*, 2018, 105:104–111.

## Citation

If you find this work useful in your research, please cite the associated RGMNet paper.
