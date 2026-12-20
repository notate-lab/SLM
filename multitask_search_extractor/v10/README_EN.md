# Open-Vocabulary Search Query Extractor v10.0

Technical documentation for `multitask_search_v10_0`, a natural-language search-query structuring and semantic-vector extraction model based on a **Compositional Character-Context Model**.

Rather than relying on dictionary lookup or memorization of a fixed subword vocabulary, the model combines **local character structure (five-character window hashing), character-type features, and contextual self-attention** to estimate role-bearing spans and semantic representations, including those containing out-of-vocabulary (OOV) words and compounds.

---

## 1. Design Principles and Problem Definition

Conventional search-query analyzers based on word or subword segmentation face two major challenges:

- **Fragility with OOV words and new terms:** When proper nouns, internal terminology, or compounds fall outside the vocabulary and become `<unk>`, boundary detection and role classification can break down.
- **Excessive dependence on training-data volume:** Generalization through vocabulary memorization requires large amounts of labeled training data.

The primary goal of v10.0 is not simply to increase the number of training examples. Its design principle is to achieve **compositional generalization** through improvements to input representations and training methods.

---

## 2. Model Architecture and Theoretical Foundations

The model is a lightweight multitask Transformer encoder with approximately **6.34 million parameters**. It jointly learns three task heads.

### 2.1 Compositional Character-Context Representation

At each character position $i$, the input representation $\mathbf{x}_{i}$ is formed by adding three embedding vectors, each with dimension $d = 256$:

$$
\mathbf{x}_{i} = \mathbf{e}_{\text{char}}(c_{i}) + \mathbf{e}_{\text{type}}(t_{i}) + \mathbf{e}_{\text{ngram}}(h_{i})
$$

1. **Character ID embedding**

$$
\mathbf{e}_{\text{char}}(c_i)
$$
   - Embeddings for the base character vocabulary, covering JIS kanji, hiragana, katakana, alphanumeric characters, and symbols. Unknown characters are mapped to `<unk>`.

2. **Character-type embedding**

$$
\mathbf{e}_{\text{type}}(t_i)
$$
   - Each character is assigned to one of six character types: `0`: PAD, `1`: kanji, `2`: hiragana, `3`: katakana and prolonged-sound mark, `4`: alphanumeric, and `5`: whitespace and symbols.
   - This provides strong morphological-boundary cues even for unknown characters—for example, a run of katakana or a transition from kanji to hiragana particles.

3. **Deterministic five-character-window hash embedding**

$$
\mathbf{e}_{\text{ngram}}(h_i)
$$
   - The UTF-8 byte sequence of a five-character window containing the target character $c_{i}$ and its two neighbors on each side is represented as follows:

$$
[c_{i-2}, c_{i-1}, c_{i}, c_{i+1}, c_{i+2}]
$$

     The window's UTF-8 byte sequence is processed with **FNV-1a** and mapped to $B = 4096$ buckets. At the beginning and end of a sequence, padding uses `<BOS>` and `<EOS>`.

$$
h_{i} = \text{FNV1a}\Big(\text{UTF8}(c_{i-2} \parallel c_{i-1} \parallel c_{i} \parallel c_{i+1} \parallel c_{i+2})\Big) \bmod 4096
$$

**Theoretical significance:** Unlike the single-character hashing approach used in v9.0, this representation directly encodes co-occurrence patterns with neighboring characters, including prefixes, suffixes, okurigana, and connections to particles. Even when the center character is mapped to `<unk>`, the model can infer its contextual role from the local structure of the surrounding string.

---

### 2.2 Transformer Backbone (Modern LLM Components)

To capture long-range dependencies across an entire sentence that cannot be handled by a local five-character window alone—for example, constructions equivalent to “other than ...” or “created by ...”—the model uses six Transformer encoder blocks.

- **RMSNorm (Root Mean Square Layer Normalization):** Omits mean subtraction, improving computational efficiency and gradient stability.
- **GQA (Grouped-Query Attention):** Shares two Key/Value heads across eight Query heads (`heads=8, kv_heads=2`), reducing memory-bandwidth requirements and inference cost.
- **RoPE (Rotary Position Embedding):** Incorporates relative positional information into Query and Key through rotations, allowing attention to reflect relative distances between characters.
- **SwiGLU FFN:** Uses a gated linear unit for nonlinear transformation, with `hidden=688`.

---

### 2.3 Biaffine Span Head (Joint Boundary and Role Prediction)

Instead of token-level BIO tagging, the model uses a **biaffine network** to directly score every pair of start and end positions $(i, j)$, where $i \le j$.

The encoder output vector **h**<sub>i</sub> (256-dimensional) is projected into lower-dimensional spaces for start and end representations, with **d**<sub>span</sub> = 128:

$$
\mathbf{s}_{i} = \text{GELU}(\mathbf{W}_{s} \mathbf{h}_{i} + \mathbf{b}_{s}), \quad
\mathbf{e}_{j} = \text{GELU}(\mathbf{W}_{e} \mathbf{h}_{j} + \mathbf{b}_{e})
$$

For each role class $c \in \{0:\text{NONE}, 1:\text{MUST}, 2:\text{NOT}, 3:\text{AUTHOR}, 4:\text{TIME}, 5:\text{AMOUNT}\}$, the score is the sum of a bilinear term and a linear term:

$$
\text{Score}(c, i, j) = \mathbf{s}_{i}^{\top} \mathbf{U}_{c} \mathbf{e}_{j} + \mathbf{W}_{c} [\mathbf{s}_{i};\mathbf{e}_{j}] + b_{c}
$$

- **Theoretical significance:** The model directly represents the interaction between start and end positions without depending on word length. This allows long, previously unseen compounds to be extracted as a single span.
- **Sampled Span Cross-Entropy:** A sequence of length $T$ has $T(T+1)/2$ possible spans, most of which are negative examples labeled `NONE`. For each positive span, up to eight negative spans are randomly sampled for cross-entropy training, helping prevent training stagnation caused by class imbalance.

---

### 2.4 Self-Supervised Representation Learning with VICReg

**VICReg (Variance-Invariance-Covariance Regularization)** is used to prevent representation collapse in the 256-dimensional semantic embedding of an entire query and to build a vector space that is robust to input perturbations.

Given a query $q$ and a perturbed view $q'$, in which 12% of the characters are randomly replaced with `<mask>`, the model obtains projected vectors $\mathbf{z}, \mathbf{z}' \in \mathbb{R}^{256}$. It minimizes the following three-part loss:

$$
\mathcal{L}_{\text{VICReg}} = \lambda_{\text{inv}} \|\mathbf{z} - \mathbf{z}'\|_2^2 + \lambda_{\text{std}} \sum_{k=1}^{D} \max(0, 1 - \sqrt{\mathrm{Var}(z_k) + \epsilon}) + \lambda_{\text{cov}} \frac{1}{D} \sum_{u \ne v} C_{u,v}^{2}
$$

1. **Invariance:** Even when some characters are missing or masked, representations of the same query are encouraged to remain close.
2. **Variance:** Each dimension is encouraged to maintain a standard deviation of at least 1.0 across the batch, preventing all inputs from collapsing to the same vector.
3. **Covariance:** Correlations between different dimensions (the off-diagonal elements $C_{u,v}$) are pushed toward zero, encouraging the 256 dimensions to encode less-redundant information.

---

### 2.5 Leakage Prevention and Regularization for Synthetic Data

- **Random pseudo-word replacement in slots (`MASK_SLOT_P = 0.88`):** In 88% of the training data, target slots (`{A}`, `{B}`) are replaced with randomly generated katakana strings, JIS kanji strings, or alphanumeric strings rather than real words. This blocks shortcut learning based on memorizing specific words and forces the model to infer span boundaries from surrounding particles, verbs, and syntactic frames—for example, constructions equivalent to “search for ...”, “other than ...”, and “created by ...”.
- **Strict holdout isolation:** Evaluation families (such as “chashu,” “chashu-men,” and “miso chashu-men”) are explicitly excluded not only from the seed vocabulary used for training but also from the output of the random generator, preventing data leakage.

---

## 3. Input and Output Specification (ONNX Runtime Web)

The model is designed for local inference in the browser using ONNX Runtime Web (WASM).

### Input tensors

Type: `int64`; shape: `[batch, seq_len]`; maximum sequence length: `seq_len <= 128`.

| Input name | Description |
|---|---|
| `input_ids` | Character vocabulary IDs (`0:<pad>`, `1:<unk>`, `2:<mask>`, `3:▁`) |
| `char_types` | Character-type IDs (`1`: kanji, `2`: hiragana, `3`: katakana, `4`: alphanumeric, `5`: other) |
| `char_context_ids` | FNV-1a hash IDs (0–4095) for five-character windows including the two characters on either side |

### Output tensors

| Output name | Shape | Description |
|---|---|---|
| `span_logits` | `[batch, 6, seq_len, seq_len]` | Role logits for each span $(i, j)$; thresholding and NMS are applied after softmax |
| `embedding` | `[batch, 256]` | L2-normalized 256-dimensional semantic vector |
| `tag_logits` | `[batch, 8]` | Multi-label logits for retrieval destinations and file-type tags (sigmoid ≥ 0.5) |

---

## 4. Directory Structure and Files

```text
.
├── multitask_search_v10_0_fp32.onnx   # FP32 inference model
├── multitask_search_v10_0_int8.onnx   # Dynamically quantized INT8 inference model (recommended for browsers)
├── vocab.json                         # Character vocabulary (character-to-ID mapping)
├── config.json                        # Hyperparameters, role definitions, and tag metadata
└── index.html                         # Local inference demo UI based on ONNX Runtime Web
```

---

## 5. Known Limitations and Future Work

1. **Hash collisions:** Mapping five-character windows into 4096 buckets means that different character patterns may occasionally share the same bucket ID.
2. **Semantic proximity across orthographic variants (kanji vs. katakana):** Since VICReg positive pairs are currently generated only by randomly masking characters in the same sentence, it may not bring representations of substantially different spellings (for example, “men” written as katakana versus the kanji for noodles) close together. Adding contrastive learning with synonym pairs and cross-context pairs may help.
3. **Scope of validation with synthetic data:** The model is trained on synthetic data generated from syntactic templates. Applying it to natural-language queries in production requires further training on real-world data and calibration of decision thresholds.
