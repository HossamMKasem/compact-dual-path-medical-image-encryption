# A Compact Dual-Path Framework for Medical Image Encryption and Reconstruction

[![Paper](https://img.shields.io/badge/Electronics-2026%2C%2015(23)%2C%205575-blue)](https://www.mdpi.com/2079-9292/15/23/5575)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Felectronics15235575-informational)](https://doi.org/10.3390/electronics15235575)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)

The official PyTorch implementation of the article

> M. O. Abdusalaam, H. M. Kasem, O. Muta, and A. Fares, "A Compact Dual-Path Framework for Medical Image Encryption and Reconstruction," *Electronics*, vol. 15, no. 23, p. 5575, 2026. [doi:10.3390/electronics15235575](https://doi.org/10.3390/electronics15235575)

The framework (code name **SIITA**, Smart/Intelligent Adaptive medical image encryption) protects a grayscale medical image for transmission and recovers it at the receiver. It has three parts:

1. **Content-adaptive compressed sensing.** A hybrid CNN–transformer preprocessor estimates local saliency and global context. These guide a bounded, budget-preserving allocation of measurements across 16 × 16 blocks, and a shared learnable sensing matrix Φ takes the measurements.
2. **Dual-path protection.** The measurements and a key-fused latent feature map are encrypted along separate paths. Each path adds a key stream by cyclic (modular) addition. The key streams are derived from a shared secret and a per-packet nonce by keyed hashing (HMAC-SHA256 and SHAKE-256, salted with a 4-D hyperchaotic trajectory). The complete packet is authenticated with Encrypt-then-MAC (HMAC-SHA256) before anything is decrypted.
3. **Feature-guided reconstruction.** An unrolled reconstruction network (RecNet) combines measurement-consistency gradient steps with channel-focused attention (CATNet-style CFSA/CFFN blocks). The decoded feature guidance is added to its output, and a small residual PostNet refines the result.

The whole model has **1,112,084 trainable parameters** (about 1.11 M). One set of weights serves every sensing ratio ρ ∈ [0.10, 0.75].

> **Security note.** Confidentiality and integrity rest on standard primitives (HMAC-SHA256, SHAKE-256, Encrypt-then-MAC). The neural network contributes reconstruction quality, not cryptographic strength. See Section 3.4 of the paper for the security argument and its assumptions.

---

## System overview

<p align="center">
  <img src="figures/fig1_sender.png" width="92%" alt="Sender-side encryption pipeline"/>
</p>
<p align="center"><em><b>Figure 1.</b> Sender-side encryption pipeline. White blocks and solid arrows are data processing; red blocks and dashed arrows are key generation and authentication. The measurements, the fused feature and the side information S are whitened with separate key streams derived from the user secret and a fresh nonce, and the tag T authenticates the header, nonce and complete ciphertext payload (Encrypt-then-MAC).</em></p>

<p align="center">
  <img src="figures/fig2_receiver.png" width="92%" alt="Receiver-side decryption and reconstruction pipeline"/>
</p>
<p align="center"><em><b>Figure 2.</b> Receiver-side decryption and reconstruction. The tag is verified over the complete packet before any decryption, and a failed check rejects the packet. After verification the key streams are regenerated, the ciphertexts are decrypted, the decoded feature guidance G is added (weight 0.20) to the RecNet output, and PostNet refines the result.</em></p>

### How the pieces map to the code

| Stage | What it does | Code |
|---|---|---|
| Smart Preprocessor | CNN saliency + 2-layer patch transformer → block importance *I* | `siita/sensing.py` → `SmartPreprocessor` |
| Adaptive CS | Bounded, budget-preserving block ratios; learnable Φ; measurements *Y*, counts *m*, ratio map *R*, back-projection *X*<sub>init</sub> | `siita/sensing.py` → `AdaptiveSensing` |
| Feature encoder / decoder | 256 × 256 → 64 × 64 × 64 latent with CATBlocks, and back to a guidance image *G* | `siita/network.py` → `FeatureEncoder`, `FeatureDecoder` |
| Keyed fusion | *F*<sub>fused</sub> = α ⊙ *F* + (1 − α) ⊙ *K*′<sub>f</sub>, with α protected as EP | `siita/blocks.py` → `KeyedFeatureFusion` |
| Key derivation | HMAC-SHA256 → 4-D hyperchaotic salt → SHAKE-256 key streams | `siita/crypto.py` → `derive_keys`, `_hyperchaotic_salt` |
| Cyclic whitening | 24-bit modular addition of key streams; inverse at the receiver | `siita/crypto.py` → `cyclic_add`, `cyclic_remove` |
| Packet + tag | Header ‖ nonce ‖ ciphertext, HMAC-SHA256 tag verified before decryption | `siita/packet_v2.py` → `seal`, `open_packet` |
| RecNet | Unrolled measurement-consistency phases with CATBlocks | `siita/sensing.py` → `RecNet` |
| PostNet | Residual refinement of clip(*X*<sup>(4)</sup> + 0.20 *G*) | `siita/blocks.py` → `PostNet` |

<table>
<tr>
<td width="50%" align="center"><img src="figures/Fig%203%20Saliency%20and%20sensing-ratio%20maps.png" width="95%" alt="Saliency and sensing-ratio maps"/></td>
<td width="50%" align="center"><img src="figures/Fig%204%20Feature%20encoder%20and%20decoder.png" width="80%" alt="Feature encoder and decoder"/></td>
</tr>
<tr>
<td align="center"><em><b>Figure 3.</b> Input image, pixel-level saliency map and resulting sensing-ratio map at ρ = 0.25 for brain MRI, chest X-ray and CT. Brighter blocks receive more measurements.</em></td>
<td align="center"><em><b>Figure 4.</b> Feature encoder and decoder. The encoder maps the initial estimate to a 64-channel latent at a quarter of the input resolution; the decoder mirrors it to produce the guidance image.</em></td>
</tr>
</table>

---

## Repository layout

```
main.py                 Command-line entry point: smoke | train | eval | keygen | encrypt | decrypt
requirements.txt        Python dependencies (modal is only needed for the authors' cloud scripts)
siita/
  config.py             ModelConfig: image/block size, channels, heads, RecNet phases, ρ bounds
  sensing.py            SmartPreprocessor (CNN saliency + patch transformer), AdaptiveSensing
                        (budget-preserving block ratio allocation, learnable Φ), RecNet (unrolled phases)
  blocks.py             ResBlock, CATBlock (CFSA + CFFN), KeyedFeatureFusion, PostNet
  network.py            FeatureEncoder, FeatureDecoder, SIITASystem (end-to-end sender + receiver)
  crypto.py             Key derivation (HMAC-SHA256 → hyperchaotic salt → SHAKE-256), 24-bit cyclic
                        addition / removal, authenticated metadata sidecar
  packet_v2.py          Serialized packet: per-row quantization, fresh 128-bit nonce, byte-wise cyclic
                        encryption, HMAC-SHA256 tag over header ‖ nonce ‖ ciphertext (Encrypt-then-MAC)
  losses.py             Composite training loss (reconstruction + preliminary + guidance + cipher statistics)
  metrics.py            PSNR, SSIM, MAE, entropy, adjacent correlation, NPCR, UACI
  data.py               Image-folder dataset and 90/10 loaders
  engine.py             Training, evaluation, file encryption/decryption, key generation
  train_v2.py           Seeded training with a duplicate-aware split, ρ sampled per batch,
                        8-bit quantization-aware training, and ablation configurations
  io.py                 Image and checkpoint I/O
figures/                Figures 1–7 from the paper (system model, architecture and results)
```

---

## Setup

Python 3.10 or later. A CUDA GPU is recommended for training. Inference also runs on the CPU.

```bash
git clone https://github.com/HossamMKasem/compact-dual-path-medical-image-encryption.git
cd compact-dual-path-medical-image-encryption
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the final runs. The paper's experiments used Python 3.10 and PyTorch 2.5.1. `modal` is only needed for the authors' cloud training scripts and can be removed from the file.

## Quick start

```bash
# 1. Smoke test: builds a tiny model, runs encrypt → decrypt → loss → backward
python main.py smoke

# 2. Train (images are read recursively from --data_dir and resized to 256 × 256)
python main.py train --data_dir data/ --output_dir checkpoints/ --epochs 60 --batch_size 2 --ratio 0.25

# 3. Evaluate reconstruction quality and ciphertext statistics at four sensing ratios
python main.py eval --data_dir data/test/ --ckpt checkpoints/best.pth --profiles 0.10,0.25,0.50,0.75 --output_dir evaluation/

# 4. Protect and recover a single image with a 256-bit key
python main.py keygen  --output siita.key
python main.py encrypt --input image.png --ckpt checkpoints/best.pth --key_file siita.key --ratio 0.50 --output packet.siita
python main.py decrypt --input packet.siita --ckpt checkpoints/best.pth --key_file siita.key --output recovered.png
```

* `train` and `eval` derive the key streams from four integer user keys (`--key1 … --key4`). Keep the same values for training and evaluation.
* `encrypt` and `decrypt` use the packet format in `siita/packet_v2.py`, which needs a 256-bit key file from `keygen`. A wrong key or any modified byte makes `decrypt` stop with `Packet authentication failed` before any decryption takes place.
* `eval` writes `evaluation_per_image.csv` and `evaluation_summary.csv` with PSNR, SSIM, MAE, entropy, correlation, NPCR, UACI and the wrong-key rejection rate.

### Seeded training with a duplicate-aware split (`siita/train_v2.py`)

```python
import torch
from siita.train_v2 import TrainConfig, build_split, save_split, train_v2

records, summary = build_split("data/", seed=42)          # groups near-duplicates (pHash) before splitting
save_split(records, summary, "splits/split_seed42.csv")
train_v2(TrainConfig("main_seed0", seed=0), "data/", "splits/split_seed42.csv",
         "runs/main_seed0", torch.device("cuda"))
```

`build_split` takes the modality from the file-name prefix (for example `brain_…`, `chest_xray_…`, `ct_…`) and stratifies the train, validation and test split by it. `ROUND` in the same file lists the ablation configurations: uniform allocation, statistical loss, no importance normalization, and ρ = 0.25 only.

---

## Method (default configuration)

| Setting | Value |
|---|---|
| Input | Grayscale, resized to 256 × 256, scaled to [−1, 1] |
| Blocks | b = 16 → L = 256 blocks of n = 256 pixels |
| Sensing ratio | Block ratios bounded to [0.10, 0.75]; global budget preserved exactly |
| Sensing matrix | Shared learnable Φ (256 × 256, orthogonal initialization), ordered rows |
| Preprocessor | CNN saliency branch + 2-layer patch transformer (4 heads, 64 channels) |
| Feature path | Encoder 256 → 64 × 64 × 64 (two stride-2 stages with CATBlocks); keyed fusion; decoder back to the image |
| Reconstruction | RecNet with 4 unrolled phases (gradient step η = σ(·), initialized at 0.5) + 0.20 × feature guidance + PostNet |
| Encryption | 24-bit cyclic addition per element; key streams from HMAC-SHA256 → 4-D hyperchaotic salt → SHAKE-256 |
| Authentication | HMAC-SHA256, Encrypt-then-MAC, verified before decryption |
| Training | AdamW, lr 1e-4, batch 2, 60 epochs, gradient clipping at 1.0, trained at ρ = 0.25 |
| Hardware | NVIDIA GeForce RTX 3080 Laptop GPU |

## Datasets

1422 grayscale images from three modalities, with a 90/10 split (1280 train / 142 evaluation):

| Modality | Images | Source |
|---|---|---|
| Brain MRI | 500 | [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Nickparvar, 2021) |
| Chest X-ray | 500 | Kermany et al., *Cell* 172 (2018) 1122–1131 |
| CT | 422 | SARS-CoV-2 CT-scan dataset (Soares et al., medRxiv 2020) |
| Chest X-ray, external test | 138 | Montgomery County set (Jaeger et al., *QIMS* 4 (2014) 475), not used in training or model selection |

The datasets are not redistributed here. Download them from their sources and place the images under `data/`.

---

## Results

### Model size

| Component | Parameters | Share (%) |
|---|---:|---:|
| Smart preprocessor | 121,058 | 10.89 |
| Adaptive sensing matrix | 65,536 | 5.89 |
| Feature encoder | 299,522 | 26.93 |
| Keyed feature fusion | 230,464 | 20.72 |
| Feature decoder | 209,987 | 18.88 |
| RecNet reconstruction | 129,420 | 11.64 |
| PostNet refinement | 56,097 | 5.04 |
| **Total** | **1,112,084** | **100** |

### Reconstruction quality (evaluation set, single set of weights)

| ρ | PSNR (dB) | SSIM | MAE |
|---:|---:|---:|---:|
| 0.10 | 27.04 | 0.6598 | 0.0619 |
| 0.25 | 39.73 | 0.9765 | 0.0146 |
| **0.50** | **40.69** | **0.9798** | **0.0140** |
| 0.75 | 35.64 | 0.9323 | 0.0255 |

<p align="center">
  <img src="figures/Fig%205%20%20Ciphertexts%20and%20reconstructions.png" width="100%" alt="Ciphertexts and reconstructions"/>
</p>
<p align="center"><em><b>Figure 5.</b> For each modality: the plaintext image, the measurement and feature ciphertexts at ρ = 0.10, and the reconstructions at ρ = 0.10, 0.25, 0.50 and 0.75 with their PSNR / SSIM. One set of weights serves all four ratios.</em></p>

### External test: Montgomery chest X-ray set (ρ = 0.50, no fine-tuning)

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| Reference method [7] (as reported) | 31.65 | 0.9402 |
| **Proposed** | **38.16** | **0.9867** |

### Security

| Test | Result |
|---|---|
| Ciphertext entropy | ≈ 7.9955 bits (C<sub>m</sub>) and 7.9976 bits (C<sub>f</sub>), equal to the uniform-ciphertext reference |
| Adjacent-element correlation | \|r\| ≤ 0.0004 for both ciphertexts |
| NPCR / UACI | 99.605–99.609 % / 33.32–33.34 % (quantized references 99.6086 % / 33.3336 %) |
| Wrong-key packets | 100 % rejected by the HMAC check at every ρ |
| Forced decryption with a wrong key | SSIM ≈ 0.008–0.011, indistinguishable from zero or random ciphertext |
| Tamper detection | Single-bit flips in header, nonce, payload or tag over 28,400 trials, all detected |

<table>
<tr>
<td width="48%" align="center"><img src="figures/Fig%206%20Ciphertext%20histograms.png" width="100%" alt="Ciphertext histograms"/></td>
<td width="52%" align="center"><img src="figures/Fig%207%20Adjacent-pixel%20correlation.png" width="100%" alt="Adjacent-pixel correlation"/></td>
</tr>
<tr>
<td align="center"><em><b>Figure 6.</b> A brain MRI image, its measurement and feature ciphertexts at ρ = 0.10, and their histograms over the 8-bit levels. Both ciphertext histograms are flat.</em></td>
<td align="center"><em><b>Figure 7.</b> Adjacent-pixel correlation (horizontal, vertical, diagonal). The plaintext has r ≈ 0.93–0.97; both ciphertexts have |r| < 0.01.</em></td>
</tr>
</table>

Encryption and decryption of one 256 × 256 image take about 53 ms at ρ = 0.25 on the laptop GPU. The serialized packet has a fixed size (about 2.03 MB for the full dual-path format). The framework is therefore a secure reconstruction pipeline and not a bandwidth-saving codec. Section 3.2 of the paper discusses the transmission cost.

---

## Citation

If you use this code, please cite:

```bibtex
@article{abdusalaam2026compact,
  title   = {A Compact Dual-Path Framework for Medical Image Encryption and Reconstruction},
  author  = {Abdusalaam, Maryam Oluwadamilola and Kasem, Hossam M. and Muta, Osamu and Fares, Ahmed},
  journal = {Electronics},
  volume  = {15},
  number  = {23},
  pages   = {5575},
  year    = {2026},
  doi     = {10.3390/electronics15235575},
  url     = {https://www.mdpi.com/2079-9292/15/23/5575}
}
```

## License

The code is released under the [MIT License](LICENSE). The article and its figures (reproduced in `figures/`) are published open access by MDPI under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license; please cite the article when reusing them.

## Contact

* Maryam Oluwadamilola Abdusalaam (corresponding author): maryam.abdusalaam@ejust.edu.eg
* Hossam M. Kasem: hossam.kasem@ejust.edu.eg

Department of Computer Science and Engineering, Egypt-Japan University of Science and Technology (E-JUST), Alexandria, Egypt.
