# =========================================
# STREAMING TOKENIZER TRAINING (NO CRASH)
# =========================================

!pip install tokenizers tqdm

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from tqdm import tqdm
from pathlib import Path

# ========================
# FILES
# ========================
files = [
    "/kaggle/input/data.7z/chunk_1.txt",
    "/kaggle/input/data.7z/chunk_2.txt",
    "/kaggle/input/data.7z/chunk_3.txt"
]

# ========================
# TOKENIZER
# ========================
tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.normalizer = normalizers.NFC()
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

trainer = trainers.BpeTrainer(
    vocab_size=100000,
    min_frequency=2,
    special_tokens=["<pad>", "<unk>", "<s>", "</s>"]
)

# ========================
# STREAM GENERATOR
# ========================
def stream_data():
    total_lines = 0
    
    for file in files:
        print(f"\n📂 Reading: {file}")
        
        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    total_lines += 1
                    
                    # progress print every 1M lines
                    if total_lines % 1_000_000 == 0:
                        print(f"⚡ Processed: {total_lines:,} lines")
                    
                    yield line.strip()

# ========================
# TRAIN
# ========================
print("🚀 Training started...\n")

tokenizer.train_from_iterator(
    stream_data(),
    trainer=trainer
)

# ========================
# SAVE
# ========================
tokenizer.save("/kaggle/working/tokenizer.json")

print("\n✅ DONE — tokenizer trained safely")
