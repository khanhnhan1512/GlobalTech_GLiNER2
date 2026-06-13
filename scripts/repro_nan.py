"""Local NaN repro — mirrors finetune_qwen's model+collator+SFTConfig exactly,
but with logging_nan_inf_filter=False so we see the REAL per-step loss/grad_norm,
and a tiny step budget. Goal: reproduce grad_norm=nan at batch=2 (server config).

Usage:  python scripts/repro_nan.py --batch 2 --lr 1e-4 --seq 1536 --n 120 --steps 30
"""
import os, sys, json, argparse, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          TrainerCallback)
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

from qwen_prompt import build_user_message, load_label_descriptions_csv
import qwen_train as QT

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seq", type=int, default=1536)
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--descriptions", type=int, default=1)
ap.add_argument("--double-gc", type=int, default=1,
                help="1=mirror current code (gc in prepare AND SFTConfig); 0=only SFTConfig")
ap.add_argument("--attn", default="auto",
                help="attn_implementation: auto(=transformers default, picks flash if installed) | sdpa | eager | flash_attention_2")
args = ap.parse_args()
print(f">>> CONFIG {vars(args)}", flush=True)
import importlib.util as _u
print(f">>> flash_attn installed: {_u.find_spec('flash_attn') is not None}", flush=True)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "train", "train_final_85.jsonl")
CSV = os.path.join(os.path.dirname(__file__), "..", "data", "train", "labels_dictionary_1k.csv")

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

descriptions = load_label_descriptions_csv(CSV) if args.descriptions else None

# Build a small dataset via the project's OWN loader (retriever=None -> random
# distractors, but prompt SHAPE/length is identical to training).
# Write a tiny subset file first.
sub = os.path.join(os.path.dirname(__file__), "..", "data", "train", "_repro_sub.jsonl")
with open(DATA, encoding="utf-8") as f, open(sub, "w", encoding="utf-8") as o:
    for i, line in enumerate(f):
        if i >= args.n:
            break
        o.write(line)

ds = QT._load_jsonl_as_chat_dataset(
    sub, entity_types=[], tokenizer=tok, max_seq_length=args.seq,
    return_tokenized=False, retriever=None, n_candidates=20, seed=42,
    split_name="train", descriptions=descriptions, use_descriptions=bool(args.descriptions),
)
print(f">>> dataset size {len(ds)}; sample text len chars={len(ds[0]['text'])}", flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
_load_kw = dict(quantization_config=bnb, device_map="auto", trust_remote_code=True)
if args.attn != "auto":
    _load_kw["attn_implementation"] = args.attn
model = AutoModelForCausalLM.from_pretrained(MODEL, **_load_kw)
print(f">>> attn_implementation = {model.config._attn_implementation}", flush=True)
model.config.use_cache = False
model.config.pretraining_tp = 1

if args.double_gc:
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    print(">>> prepare_model_for_kbit_training(use_gradient_checkpointing=True)  [DOUBLE GC]", flush=True)
else:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    print(">>> prepare_model_for_kbit_training(use_gradient_checkpointing=False) [single GC]", flush=True)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                  task_type=TaskType.CAUSAL_LM,
                  target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])

sft = SFTConfig(
    output_dir="/tmp/repro_out", max_steps=args.steps,
    per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
    learning_rate=args.lr, bf16=True, fp16=False, max_grad_norm=1.0,
    warmup_ratio=0.1, lr_scheduler_type="cosine", logging_steps=1,
    report_to="none", gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    dataset_text_field="text", max_length=args.seq, packing=False,
    logging_nan_inf_filter=False,   # <-- SHOW the real loss (server hid nan as 0)
    save_strategy="no", dataloader_num_workers=0,
)

# response template ids (same as code)
resp_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
try:
    from trl import DataCollatorForCompletionOnlyLM
except Exception:
    DataCollatorForCompletionOnlyLM = QT.__dict__.get("DataCollatorForCompletionOnlyLM")
# replicate the inline fallback (trl 1.0.0 has no export)
class Collator:
    def __init__(self, tmpl, tokenizer):
        self._tmpl = tmpl; self._pad = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        ii, am, lb = [], [], []
        for f in features:
            ids = list(f["input_ids"]); pad = max_len - len(ids)
            ii.append(ids + [self._pad]*pad); am.append([1]*len(ids)+[0]*pad)
            L = len(self._tmpl)
            start = next((j+L for j in range(len(ids)-L,-1,-1) if ids[j:j+L]==self._tmpl), -1)
            lab = ([-100]*start + ids[start:]) if start>=0 else [-100]*len(ids)
            lb.append(lab + [-100]*pad)
        return {"input_ids": torch.tensor(ii), "attention_mask": torch.tensor(am),
                "labels": torch.tensor(lb)}
collator = Collator(resp_ids, tok)

class Watch(TrainerCallback):
    def on_log(self, a, s, c, logs=None, **k):
        if logs and "loss" in logs:
            print(f"    step {s.global_step:>3}  loss={logs.get('loss')}  "
                  f"grad_norm={logs.get('grad_norm')}  lr={logs.get('learning_rate')}", flush=True)

import inspect as _i
p = set(_i.signature(SFTTrainer.__init__).parameters)
kw = dict(model=model, args=sft, train_dataset=ds, data_collator=collator, callbacks=[Watch()])
if "tokenizer" in p:
    kw["tokenizer"] = tok
elif "processing_class" in p:
    kw["processing_class"] = tok
if "peft_config" in p:
    kw["peft_config"] = lora
else:
    from peft import get_peft_model
    kw["model"] = get_peft_model(model, lora)

GuardedSFT = QT._make_grad_guarded_trainer(SFTTrainer)
tk = GuardedSFT(**kw)

print(">>> START TRAIN (with non-finite-gradient guard)", flush=True)
tk.train()

bad = sum(1 for n,pp in tk.model.named_parameters() if pp.requires_grad and not torch.isfinite(pp).all())
print(f">>> DONE. non-finite adapter tensors = {bad}  |  grad-guard skips = {getattr(tk,'_gg_total_skips',0)}", flush=True)
