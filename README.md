<div align="center">

# 🎙️ LyricGPT: Conditioned NanoGPT Architecture

**A PyTorch-Native Generative Transformer with Two-Stage Curriculum Learning & Multi-Attribute Lyrical Conditioning**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tiktoken](https://img.shields.io/badge/Tiktoken-GPT--2%20BPE-000000?style=for-the-badge&logo=openai&logoColor=white)](https://github.com/openai/tiktoken)
[![Architecture](https://img.shields.io/badge/Architecture-Causal%20Transformer-blueviolet?style=for-the-badge)](model/model.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

[**Key Features**](#-key-features) • [**Architecture**](#-system-architecture) • [**Curriculum Learning**](#-two-stage-curriculum-learning) • [**Ablation Studies**](#-architectural-ablation-benchmarks) • [**CLI Demo**](#-quickstart--cli-inference) • [**Stress Testing**](#-qualitative-evaluation--stress-testing)

</div>

---

## ⚡ Executive Summary / Project Overview

**LyricGPT** is an end-to-end Generative Pre-trained Transformer (GPT) engineered from scratch in **PyTorch** designed for **controllable, multi-attribute rap lyric generation**. 

Rather than fine-tuning opaque off-the-shelf LLMs, this project implements the complete transformer mechanism from mathematical first principles—including **causal multi-head self-attention**, **scaled dot-product attention (FlashAttention / SDPA)**, **pre-layer normalization**, **weight-tying**, and **scaled residual weight initialization**.

### 🌟 Highlights for Recruiters & ML Engineers:
- 🧠 **Built From Scratch in PyTorch**: 0% wrapper libraries; fully transparent transformer layers, feed-forward networks, and multi-sampling decoding algorithms.
- 🎯 **Multi-Attribute Conditioning Engine**: Steers lyrical generation across 4 orthogonal dimensions: `[Genre]`, `[Mood]`, `[Rhyme Scheme]`, and `[Cadence]`.
- 📚 **Two-Stage Curriculum Pre-Training**: Pre-trained on **20,600+ classic poems** to acquire rhythm, syntax, and verse structure, then fine-tuned on **LLM-annotated multi-artist rap corpora**.
- 🔬 **Systematic Architectural Ablation Suite**: 5 distinct architectural configurations benchmarked across parameter count (1.66M to 33.50M), layer depths, attention heads, memory footprint, and loss convergence.
- 🛠️ **Full-Stack Data Engineering**: Automated Genius lyrics ingestion pipeline paired with Google Gemini / Gemma structured classification using strict Pydantic schemas.
- 🚀 **Production-Grade CLI & Zero-Lag Tokenizer**: Memory-mapped binary token caching (`np.uint16`) with `tiktoken` BPE and an interactive CLI with temperature, nucleus (Top-P), Top-K, and repetition penalties.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline["1. Data Pipeline & Automated Annotation"]
        A["Genius API Scraping<br/>(Nas, Kendrick, DOOM, etc.)"] --> B["LLM Tagging (Gemini / Gemma)<br/>Pydantic Structured Schema"]
        B --> C["Conditioning Formatter<br/>[Genre][Mood][Rhyme][Cadence]"]
        C --> D["Tiktoken GPT-2 BPE Tokenizer<br/>uint16 Binary Serialization"]
    end

    subgraph Training_Curriculum["2. Two-Stage Curriculum Learning"]
        E["Stage 1: Foundational Pre-Training<br/>20,600+ Classic Poems (Poetry Corpus)"] --> F["Stage 2: Conditional Fine-Tuning<br/>Annotated Multi-Artist Rap Dataset"]
    end

    subgraph Transformer_Model["3. PyTorch Causal GPT Architecture"]
        G["Token + Learned Positional Embeddings<br/>(Block Size: 256, Vocab: 50,257)"]
        H["Causal Multi-Head Self-Attention<br/>F.scaled_dot_product_attention (FlashAttn)"]
        I["MLP Block: Linear(d, 4d) -> GELU -> Linear(4d, d)"]
        J["Pre-LN Residual Connections & Dropout"]
        K["Tied LM Projection Head (wte.weight = lm_head.weight)"]
        G --> H --> I --> J --> K
    end

    subgraph Inference_Engine["4. Controllable Decoding Engine"]
        L["CLI Inference (sample.py)"]
        M["Sampling Strategies:<br/>Greedy | Temp | Top-K | Nucleus Top-P | Repetition Penalty"]
        K --> L --> M
    end

    Data_Pipeline --> Training_Curriculum --> Transformer_Model
```

### Key Architectural Decisions:
1. **Scaled Dot-Product Attention (SDPA)**: Leverages PyTorch's native `F.scaled_dot_product_attention` for fused kernel computation (FlashAttention / Memory-Efficient Attention), achieving substantial memory and throughput gains.
2. **Weight Tying (`wte.weight = lm_head.weight`)**: Reuses the input embedding matrix in the final language model head, reducing total parameters by ~19M while aligning token representations.
3. **GPT-2 Scaled Residual Initialization**: Weights of residual projections (`c_proj.weight`) are initialized with std $\sigma = \frac{0.02}{\sqrt{2 \times N_{\text{layer}}}}$ to stabilize forward and backward passes in deep configurations.

---

## 📚 Two-Stage Curriculum Learning

Generating coherent, rhythmically dense rap lyrics with strict stylistic adherence requires both foundational poetic syntax and genre-specific domain vocabulary. LyricGPT utilizes a **two-stage curriculum**:

```
┌────────────────────────────────────────────────────────┐
│ Stage 1: Foundational Rhythm & Syntax Pre-Training     │
│ Dataset: 20,657 Classic Poems (~11.2M tokens)          │
│ Objective: Learn meter, verse breaks, syntax, rhyming  │
└───────────────────────────┬────────────────────────────┘
                            │ (Weights Transferred)
                            ▼
┌────────────────────────────────────────────────────────┐
│ Stage 2: Multi-Attribute Conditional Fine-Tuning       │
│ Dataset: Annotated Multi-Artist Rap Corpus (~4.5M tok) │
│ Objective: Style-steerable lyrical generation          │
└────────────────────────────────────────────────────────┘
```

### Multi-Attribute Conditioning Header
Lyrical samples are prepended with structured conditioning tokens:
```text
[Genre: <genre>] [Mood: <mood>] [Rhyme: <rhyme_scheme>] [Cadence: <cadence>]
<Lyrics content...>
```

#### Taxonomy of Conditioning Attributes:
| Attribute | Supported Classes |
| :--- | :--- |
| **Genre** | `trap`, `boom_bap`, `drill`, `grime`, `conscious_rap`, `melodic_rap`, `experimental`, `underground`, `mainstream` |
| **Mood** | `aggressive`, `confident`, `melancholic`, `introspective`, `motivational`, `hype`, `dark`, `romantic`, `vulnerable`, `storytelling` |
| **Rhyme Scheme** | `monorhyme`, `couplet`, `alternate_rhyme`, `internal_rhyme`, `multisyllabic`, `dense_internal`, `freeform` |
| **Cadence** | `slow`, `midtempo`, `fast`, `switching`, `staccato`, `rolling`, `bouncy` |

---

## 🔬 Architectural Ablation Benchmarks

To quantify the impact of layer depth, attention head parallelism, embedding dimensions, and feed-forward scale, **5 distinct model variants** were trained and evaluated under identical curriculum protocols (2,000 steps per stage, AdamW optimizer, lr=$1\times10^{-3}$):

| Model Variant | Layers ($L$) | Heads ($H$) | Embed Dim ($d$) | Non-Emb Params | Total Params | Stage 1 Val Loss (Poems) | Stage 2 Val Loss (Raps) | GPU/MPS VRAM | Step Speed (200 iters) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FFN-Reduced (Mini)** | 4 | 4 | 32 | 0.05M | **1.66M** | 5.5715 | 4.9470 | 1,677 MB | **4.6s** |
| **4-Head Baseline** | 4 | 4 | 128 | 0.80M | **7.23M** | 5.0827 | 4.4663 | 1,699 MB | 6.4s |
| **1-Head Ablation** | 8 | 1 | 128 | 1.59M | **8.02M** | 5.1184 | 4.4043 | 1,712 MB | 7.1s |
| **8-Head Scaled** | 8 | 8 | 384 | 14.21M | **33.50M** | 5.0492 | 4.3658 | 4,387 MB | 23.6s |
| **12-Head Flagship** | 8 | 12 | 384 | 14.21M | **33.50M** | **5.0400** | **4.3520** | **1,980 MB** | 18.0s |

### Benchmark Insights:
1. **Multi-Head Expressivity vs Single Head**: While the 1-Head (8.02M) and 4-Head (7.23M) models share similar compute footprints, the 4-head model demonstrated superior syntactic cohesion due to subspace diversity across attention projections.
2. **Flagship Scaling**: The 12-Head model achieved the lowest validation perplexity ($e^{4.35} \approx 77.48$), demonstrating strong capacity for multi-syllabic internal rhymes and long-range structural coherence.
3. **Memory Optimization**: Through `F.scaled_dot_product_attention`, the 12-head configuration utilized under 2.0 GB VRAM on Apple Silicon (MPS) during evaluation.

---

## 🧪 Qualitative Evaluation & Stress Testing

### 1. Controlled Generation Showcase
**Prompt**:
```text
[Genre: melodic_rap] [Mood: vulnerable] [Rhyme: internal_rhyme] [Cadence: midtempo]
Yeah, look, it's 3 AM in Toronto
```
**Model Output (Nucleus Sampling, $p=0.85, T=0.7$, Repetition Penalty $=1.2$)**:
```text
Yeah, look, it's 3 AM in Toronto
You see me and you know I'm a star of shit
You see me when ya come to the moon on this bitch
Might need to send you a check on my style and bring me back
You can show your body like my name is...
```

---

### 2. Generalization vs Memorization Stress Test (Eminem Lyric Test)
To verify that LyricGPT does not merely regurgitate memorized training corpus sequences, the model was tested with iconic historical lyrics:

**Adversarial Prompt**:
```text
[Genre: boom_bap] [Mood: aggressive] [Rhyme: dense_internal] [Cadence: fast]
Look, his palms are sweaty, knees weak, arms are heavy
```
**Model Output**:
```text
Look, his palms are sweaty, knees weak, arms are heavy
Some battle, blackements is heavy, the part of rocks and off
You're so you wanna be mad at me, can't be too
I don't be damned if I'ma with no more than livin'
And I ain't like a zombie, 'em, but it's just as no
No matter how many times this means makes my squad go...
```
> **Finding**: The model diverges immediately after the prompt prefix, successfully demonstrating generative synthesis rather than verbatim memorization.

---

### 3. Sampling Method Comparison

| Decoding Strategy | Configuration | Output Characteristics |
| :--- | :--- | :--- |
| **Greedy Search** | `top_k=1, temp=1.0` | High confidence but prone to degenerate repetition loops without penalties. |
| **Temperature Sampling** | `temp=0.7` | Balanced creativity and lyrical coherence. |
| **Top-K Filtering** | `top_k=15, temp=0.7` | Eliminates tail logits, producing punchy and rhyming lines. |
| **Nucleus (Top-P) Sampling** | `top_p=0.85, temp=0.7` | Dynamic vocabulary cutoff adaptively scaling with distribution entropy. |
| **Repetition Penalty** | `penalty=1.2` | Scales down repeated token logits, preventing phrase stagnation. |

---

## 🚀 Quickstart & CLI Inference

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/SILETRO/LyricGPT.git
cd LyricGPT

# Create and activate virtual environment
python3 -m venv gptenv
source gptenv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Inference CLI
Generate conditioned rap lyrics with custom attributes:
```bash
python sample.py \
  --checkpoint training/nanogpt_checkpoint_12.pt \
  --genre "boom_bap" \
  --mood "aggressive" \
  --rhyme "dense_internal" \
  --cadence "fast" \
  --prompt "Mic check, one two, when I step in the room" \
  --temperature 0.75 \
  --top_p 0.85 \
  --repetition_penalty 1.2
```

### 3. Interactive Shell Mode
Launch an interactive lyrical generation console:
```bash
python sample.py --interactive
```

---

## 📁 Repository Structure

```text
LyricGPT/
├── data/
│   ├── lyrics.py                 # Genius API automated lyrics scraper
│   ├── tagging.py                # Gemini/Gemma LLM-assisted multi-tag annotator
│   ├── poems/                    # Pre-training poetry dataset (20,600+ poems)
│   └── raps/
│       └── cleaned_combined.json # Annotated multi-attribute rap corpus
├── evaluation/
│   ├── eval_1.ipynb              # 1-Head ablation evaluation notebook
│   ├── eval_4.ipynb              # 4-Head baseline evaluation notebook
│   ├── eval_8.ipynb              # 8-Head scaled evaluation notebook
│   ├── eval_12.ipynb             # 12-Head flagship evaluation notebook
│   └── eval_ffn_reduced.ipynb    # Mini FFN-reduced evaluation notebook
├── model/
│   └── model.py                  # PyTorch Causal GPT Transformer from scratch
├── tokenization/
│   └── prepare_datasets.py       # Tiktoken BPE binary stream encoder
├── training/
│   ├── training_pipeline_1.ipynb # Stage 1 & 2 pipeline for 1-Head model
│   ├── training_pipeline_4.ipynb # Stage 1 & 2 pipeline for 4-Head model
│   ├── training_pipeline_8.ipynb # Stage 1 & 2 pipeline for 8-Head model
│   ├── training_pipeline_12.ipynb# Stage 1 & 2 pipeline for 12-Head flagship
│   └── training_pipeline_ffn_reduced.ipynb # Pipeline for Mini model
├── sample.py                     # High-performance CLI inference & interactive tool
├── requirements.txt              # Core project dependencies
├── .env.example                  # Environment variable template
├── .gitignore                    # Production-grade git filters
└── README.md                     # Comprehensive documentation & benchmarks
```

---

## 💻 Tech Stack & Tooling

- **Language & Frameworks**: Python 3.10+, PyTorch (Native `nn.Module`, `torch.nn.functional`), NumPy
- **Tokenization**: OpenAI TikToken (GPT-2 BPE Tokenizer with 50,257 vocabulary)
- **Data Pipelines & Ingestion**: LyricsGenius, Requests, Pydantic Schema Validation
- **LLM Infrastructure**: Google AI Studio / Gemini API (for zero-shot structured labeling)
- **Hardware Acceleration**: CUDA (NVIDIA GPUs) & Apple MPS (Metal Performance Shaders)

---

## 📄 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

<div align="center">
<b>Crafted with ❤️ by <a href="https://github.com/SILETRO">SILETRO</a></b>
<br/>
<i>Interested in discussing LLM architectures or ML engineering opportunities? Let's connect!</i>
</div>
