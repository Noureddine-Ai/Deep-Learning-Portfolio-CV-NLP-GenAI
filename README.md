# End-to-End Deep Learning Portfolio: Computer Vision, NLP & Generative AI

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.x-orange.svg)
![Domains](https://img.shields.io/badge/Domains-CV%20%7C%20NLP%20%7C%20GenAI-purple.svg)
![Environment](https://img.shields.io/badge/Executed%20on-Kaggle%20GPU-20BEFF.svg)

A comprehensive portfolio of **10 end-to-end Deep Learning projects** implemented in Python (TensorFlow/Keras), spanning **Convolutional Neural Networks (CNNs)**, **Recurrent Neural Networks (RNN, LSTM, GRU)**, and **Deep Generative Models ($\beta$-VAE, DCGAN, and StyleGAN2 Transfer Learning)**.

---

## Repository Structure

```text
Deep-Learning-Portfolio-CV-NLP-GenAI/
├── 01_Computer_Vision_CNN/          # Projects 01–05 (MNIST, Fashion-MNIST, CIFAR-10/100, Cats vs. Dogs)
├── 02_NLP_Recurrent_Networks/       # Project 06 (IMDb Sentiment Analysis: SimpleRNN vs. LSTM vs. GRU)
├── 03_Generative_AI_VAE_GAN/        # Projects 07–10 (MNIST & Anime Faces synthesis with VAE, DCGAN, StyleGAN2)
├── assets/                          # Experimental charts, confusion matrices, and visual comparisons
├── requirements.txt
└── README.md
```

---

## Quantitative Experimental Results

### Part I — Computer Vision & Transfer Learning (`01_Computer_Vision_CNN/`)
* **Baseline vs. Deep CNNs (Projects 01–05):** Benchmarked dense Multi-Layer Perceptrons (MLP) against deep Convolutional Neural Networks across **MNIST**, **Fashion-MNIST**, **CIFAR-10**, **CIFAR-100** (100 fine classes / 20 superclasses), and **Kaggle Dogs vs. Cats** (25,000 RGB images).
* On **CIFAR-100**, a pure MLP baseline plateaued at **~30.1% validation accuracy** (~42.5% train accuracy over 48 epochs), demonstrating the necessity of spatial inductive bias (`Conv2D`, Batch Normalization, Data Augmentation) and **Transfer Learning** for high-variance multi-class visual recognition.

| Baseline MLP Learning Curves (CIFAR-100) |
| :---: |
| ![CNN Performance](assets/cnn_cifar100_catsdogs_acc.png) |

---

### Part II — NLP Sentiment Analysis (`02_NLP_Recurrent_Networks/`)
Benchmarked three recurrent architectures on **50,000 IMDb movie reviews** (80% Train / 10% Validation / 10% Test, `VOCAB_SIZE = 20,000`, `MAX_LEN = 250`, `EMBEDDING_DIM = 128`):

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC | Total Parameters | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SimpleRNN (Baseline)** | 50.19% | 50.63% | 30.45% | 38.03% | 0.5083 | 2,574,465 | 43.67 s |
| **LSTM** | 59.95% | 75.53% | 29.89% | 42.83% | 0.7986 | 2,611,521 | 31.36 s |
| **GRU (Best Model)** | **89.72%** | **90.80%** | **88.47%** | **89.62%** | **0.9600** | 2,599,361 | **31.96 s** |

* **Key Finding:** **GRU** outperformed both SimpleRNN and LSTM under identical early-stopping constraints, achieving **89.72% test accuracy** and **0.9600 ROC-AUC** in just **31.96 seconds** (2,247 True Negatives and 2,202 True Positives on the 5,000-review test split).

| F1-Score vs. Training Time | Confusion Matrices (SimpleRNN, LSTM, GRU) |
| :---: | :---: |
| ![NLP F1 vs Time](assets/nlp_imdb_rnn_lstm_gru_3.png) | ![NLP Confusion Matrices](assets/nlp_imdb_rnn_lstm_gru_2.png) |

---

### Part III — Generative Models: VAE vs. GAN (`03_Generative_AI_VAE_GAN/`)

#### 1. MNIST Handwritten Digits (28×28 Grayscale — Projects 07 & 09)
Direct benchmark on 5,000 generated samples evaluated against the MNIST test set:

| Model | Fréchet Distance ($\downarrow$) | MNIST-IS ($\uparrow$ max 10) | Classifier Confidence (%) | Training Time (s) | Native Reconstruction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Convolutional VAE (Project 09)** | 30.07 | **6.4340** | **84.64%** | **96.8 s** | Yes (Encoder + Decoder) |
| **DCGAN (Project 07)** | **13.40** | 6.3215 | 84.59% | 133.2 s | No (Generator only) |

#### 2. Anime Characters Faces (64×64 RGB — Projects 08 & 10)
Direct comparison between our 64-dimensional **Convolutional $\beta$-VAE ($\beta = 0.5$)** and **DCGAN / StyleGAN2 Transfer Learning**:

| Model | Fréchet Distance ($\downarrow$) | RGB Chromatic Shift $\Delta$RGB ($\downarrow$) | Training Time (s) | Training Stability | Native Reconstruction & Morphing |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$\beta$-VAE (Project 10)** | **0.0010** | 0.0860 | **520.3 s** | Very High (Monotonic ELBO) | Yes (Encoder + Decoder) |
| **DCGAN (Project 08)** | 0.0014 | **0.0411** | 598.4 s | Moderate (Adversarial G/D) | No (Generator only) |

#### Visual Synthesis & Latent Space Interpolation
* **Side-by-Side Comparison (Real Anime Faces vs. $\beta$-VAE vs. DCGAN):**
![Anime VAE vs GAN](assets/anime_vae_vs_gan.jpg)

* **Continuous Latent Space Morphing ($\alpha = 0.0 \rightarrow 1.0$ via Reparameterization Trick):**
![Anime Morphing](assets/anime_morphing.png)

---

## Key Engineering Takeaways
1. **Generative Trade-Off (VAE vs. GAN):** Across both MNIST and Anime Faces, **VAEs** deliver superior training stability (monotonic ELBO convergence), faster training (**96.8s vs. 133.2s** on MNIST; **520.3s vs. 598.4s** on Anime Faces), full mode coverage, and continuous latent spaces enabling smooth character morphing. **GANs (DCGAN & StyleGAN2)** yield sharper local edges and closer RGB color statistics ($\Delta\text{RGB} = 0.0411$ vs. $0.0860$) through adversarial supervision.
2. **Sequence Modeling Efficiency:** **GRU** gates capture long-range sentiment dependencies on IMDb reviews with fewer parameters and faster convergence than LSTM while avoiding SimpleRNN's vanishing gradient bottleneck.
3. **Transfer Learning Impact:** Reusing pre-trained convolutional representations significantly accelerates convergence across both discriminative vision tasks (CIFAR-100, Cats vs. Dogs) and generative synthesis (DCGAN $\rightarrow$ StyleGAN2 fine-tuning).

---

## Quick Start
```bash
git clone [https://github.com/YOUR_USERNAME/Deep-Learning-Portfolio-CV-NLP-GenAI.git](https://github.com/YOUR_USERNAME/Deep-Learning-Portfolio-CV-NLP-GenAI.git)
cd Deep-Learning-Portfolio-CV-NLP-GenAI
pip install -r requirements.txt
```
All 10 notebooks in `01_Computer_Vision_CNN/`, `02_NLP_Recurrent_Networks/`, and `03_Generative_AI_VAE_GAN/` include detailed step-by-step Markdown documentation and are ready to execute on **Kaggle** (GPU T4/P100) or **Google Colab**.
