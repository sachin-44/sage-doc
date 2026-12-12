"""QLoRA fine-tuning of the Qwen2.5-VL-3B verifier (rank 16, 4-bit NF4). Fits a 16 GB T4/P100.

    python training/train_qlora_verifier.py --data data/verifier_train/train.jsonl --out runs/verifier_lora

Then load it with QwenVerifier(cfg, adapter="runs/verifier_lora").
The loss is only on the single answer token ("Yes"/"No"), so the model learns exactly the
quantity we read at inference: P(Yes).

Written for transformers>=4.49, peft>=0.11. Not yet run on a GPU in this repo: try it on
Kaggle with --max_steps 20 first.
"""

import argparse
import json

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import Dataset
from transformers import (AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration, Trainer,
                          TrainingArguments)


class YesNoData(Dataset):
    def __init__(self, path):
        self.rows = [json.loads(l) for l in open(path)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collate(proc):
    def collate(batch):
        texts, images = [], []
        for r in batch:
            msgs = [{"role": "system", "content": "You are a strict evidence checker."},
                    {"role": "user", "content": [{"type": "text", "text": "Evidence:"}, {"type": "image"},
                                                 {"type": "text", "text": r["prompt"]}]},
                    {"role": "assistant", "content": r["label"]}]
            texts.append(proc.apply_chat_template(msgs, tokenize=False))
            images.append(Image.open(r["image"]).convert("RGB"))
        enc = proc(text=texts, images=images, return_tensors="pt", padding=True)
        labels = torch.full_like(enc.input_ids, -100)
        yes = proc.tokenizer.encode("Yes", add_special_tokens=False)[0]
        no = proc.tokenizer.encode("No", add_special_tokens=False)[0]
        for b in range(enc.input_ids.shape[0]):
            ids = enc.input_ids[b]
            pos = ((ids == yes) | (ids == no)).nonzero()
            if len(pos):
                p = pos[-1].item()  # the assistant's answer token
                labels[b, p] = ids[p]
        enc["labels"] = labels
        return enc
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", default="runs/verifier_lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--rank", type=int, default=16)
    a = ap.parse_args()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)
    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=8,
                             learning_rate=1e-4, num_train_epochs=a.epochs, max_steps=a.max_steps, fp16=True,
                             logging_steps=10, save_strategy="epoch", report_to="none",
                             remove_unused_columns=False, gradient_checkpointing=True)
    Trainer(model=model, args=args, train_dataset=YesNoData(a.data), data_collator=make_collate(proc)).train()
    model.save_pretrained(a.out)
    print("saved adapter to", a.out)


if __name__ == "__main__":
    main()
