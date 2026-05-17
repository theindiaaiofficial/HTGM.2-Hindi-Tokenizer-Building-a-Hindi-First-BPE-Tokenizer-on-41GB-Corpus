# HTGM.2 Hindi Tokenizer 🇮🇳🧠

> A research-grade Hindi-first BPE tokenizer trained on ~41GB corpus using a streaming architecture designed for low-memory systems and large-scale Hindi language modeling.

This tokenizer is part of the **HTGM.2 Hindi LLM** project and was built with one goal:

👉 create a scalable, production-usable Hindi tokenizer optimized for Devanagari understanding instead of generic multilingual compression.

If you care about:

* Hindi AI
* LLM infrastructure
* tokenizer engineering
* efficient large-scale preprocessing
* research-grade NLP systems

then this repository is worth exploring.

---

# Why This Tokenizer Matters

Most open-source tokenizers are heavily optimized for English.

This tokenizer was built differently.

Instead of prioritizing:

* English compression
* URL efficiency
* multilingual balancing

this tokenizer focuses on:

* Hindi morphology
* Devanagari robustness
* streaming scalability
* efficient Hindi token compression
* large-vocabulary Hindi representation

The result is a tokenizer where many Hindi phrases tokenize nearly word-to-token while maintaining scalable runtime performance. 

---

# Core Specifications

| Component       | Value                             |
| --------------- | --------------------------------- |
| Tokenizer Type  | HuggingFace BPE                   |
| Vocabulary Size | 100,000                           |
| Merge Count     | 95,690                            |
| Training Method | Streaming `train_from_iterator()` |
| Normalization   | NFC                               |
| Pre-tokenizer   | Whitespace                        |
| Corpus Scale    | ~41GB                             |
| Special Tokens  | `<pad>`, `<unk>`, `<s>`, `</s>`   |

Verified from:

* tokenizer forensic analysis PDF
* tokenizer.json structure
* original tokenizer training script  

---

# The Main Engineering Decision

## Streaming Training

The tokenizer was trained using a streaming generator instead of loading the full dataset into RAM.

This is the key reason training remained stable on limited Kaggle hardware.

```python
def stream_data():
    for file in files:
        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    yield line.strip()
```

This design allowed:

* low-memory training
* large-scale corpus processing
* stable tokenizer generation
* scalable experimentation

without crashing the runtime.

---

# Training Script

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers

tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))

tokenizer.normalizer = normalizers.NFC()
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

trainer = trainers.BpeTrainer(
    vocab_size=100000,
    min_frequency=2,
    special_tokens=["<pad>", "<unk>", "<s>", "</s>"]
)

tokenizer.train_from_iterator(
    stream_data(),
    trainer=trainer
)

tokenizer.save("tokenizer.json")
```

---

# Corpus Scale

The tokenizer was trained on approximately:

* ~41GB Hindi corpus
* 7,843,770 lines
* 17.47B characters
* 3.41B words

The corpus structure behaves more like:

* long-form documents
* articles
* paragraph-heavy text

instead of short chat prompts. 

This strongly influences:

* merge learning
* subword quality
* Hindi phrase compression
* token stability

---

# Hindi-First Optimization

One of the most important observations from the benchmark analysis:

Many common Hindi phrases tokenize almost one word → one token.

Meanwhile:

* URLs
* English compounds
* technical English phrases

fragment more aggressively.

This is expected behavior for a Hindi-first tokenizer architecture. 

---

# Example Behavior

## Hindi Compression

```text
भारत एक विशाल देश है
→ near 1:1 word-token behavior
```

## English Technical Fragmentation

```text
Hyperparameterization
→ Hy + per + par + am + eter + ization
```

## URL Fragmentation

```text
https://openai.com
→ fragmented into multiple subwords
```

This tokenizer intentionally prioritizes Hindi linguistic efficiency over universal multilingual compression. 

---

# Runtime Performance

Benchmark throughput:

| Metric          | Value               |
| --------------- | ------------------- |
| Benchmark Input | 60,000 tokens       |
| Measured Time   | 0.2159 sec          |
| Throughput      | ~277,915 tokens/sec |

This indicates strong runtime efficiency for a research-grade BPE tokenizer. 

---

# Tokenizer Architecture

Verified tokenizer configuration:

```json
{
  "type": "BPE",
  "unk_token": "<unk>",
  "byte_fallback": false,
  "dropout": null,
  "pre_tokenizer": "Whitespace",
  "normalizer": "NFC"
}
```

Verified directly from:

* tokenizer.json
* forensic tokenizer report  

---

# Special Tokens

```text
<pad>
<unk>
<s>
</s>
```

These are reserved core control tokens used during training and inference. 

---

# Engineering Strengths

## ✅ Streaming Architecture

Efficient large-scale training on low-memory hardware.

## ✅ Hindi Morphology Support

Strong Devanagari subword preservation.

## ✅ Large Vocabulary

100k vocabulary improves Hindi coverage.

## ✅ Runtime Speed

Efficient tokenizer throughput.

## ✅ Production-Usable

Verified encode/decode functionality. 

---

# Current Limitations

This tokenizer is NOT intended to be:

* universal multilingual tokenizer
* English-first tokenizer
* URL-optimized tokenizer

Known limitations include:

* English fragmentation
* no byte fallback
* decoder/post-processor not explicitly configured
* unknown exact package versions from original training run 

---

# Repository Files

| File                          | Description                                      |
| ----------------------------- | ------------------------------------------------ |
| `README.md`                   | Technical overview and engineering documentation |
| `HTGM.2_Tokenizer_A_to_Z.pdf` | Full tokenizer forensic and benchmark report     |
| `tokenizer.json`              | Complete trained tokenizer                       |
| `train_tokenizer.py`          | Original streaming tokenizer training script     |

---

# Intended Usage

This tokenizer is suitable for:

* Hindi GPT pretraining
* Hindi instruction tuning
* Hindi SFT pipelines
* tokenizer research
* Devanagari NLP experiments
* custom Hindi LLM infrastructure

---

# Important Reality Check

This is a research tokenizer optimized primarily for Hindi.

It should not be presented as:

* universal tokenizer
* multilingual SOTA tokenizer
* GPT-4 equivalent tokenizer

The design decisions clearly favor:

* Hindi robustness
* scalability
* streaming efficiency
* Devanagari compression quality 

---

# Final Thought

Building Hindi AI infrastructure requires more than just training models.

It requires:

* datasets
* tokenizers
* pipelines
* preprocessing systems
* scalable engineering

This tokenizer is one small step toward building better open Hindi AI systems.

And this is only the beginning.

---

# Contact

📩 [theindiaaiofficial@gmail.com](mailto:theindiaaiofficial@gmail.com)

— Mahesh Editor
