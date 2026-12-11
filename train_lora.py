#!/usr/bin/env python3
"""CPU LoRA SFT for Qwen3-0.6B; select the best trained epoch by dev NLL."""
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import transformers
import peft
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model


def read_examples(path, expected):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != expected:
        raise ValueError(f'{path}: expected {expected} examples, found {len(rows)}')
    codes = set()
    for row in rows:
        m = row['messages']
        if len(m) != 2 or [x['role'] for x in m] != ['user', 'assistant'] or not all(isinstance(x['content'], str) and x['content'].strip() for x in m):
            raise ValueError(f'{path}: invalid user/assistant example')
        code = re.search(r'\(código ([^)]+)\)', m[0]['content'])
        if not code or code[1] in codes:
            raise ValueError(f'{path}: missing or duplicate product code')
        codes.add(code[1])
    return rows, codes


def encode(row, tokenizer, max_length):
    prompt = tokenizer.apply_chat_template(row['messages'][:-1], tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False)
    answer = tokenizer.encode(row['messages'][-1]['content'], add_special_tokens=False)
    answer += [tokenizer.eos_token_id]
    ids = prompt + answer
    if len(ids) > max_length:
        raise ValueError(f'Example has {len(ids)} tokens; increase --max-length (currently {max_length})')
    return {'input_ids': torch.tensor([ids], dtype=torch.long),
            'attention_mask': torch.ones((1, len(ids)), dtype=torch.long),
            'labels': torch.tensor([[-100]*len(prompt) + answer], dtype=torch.long)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def dev_loss(model, rows):
    model.eval()
    nll, tokens = 0.0, 0
    for batch in rows:
        n = int((batch['labels'][:, 1:] != -100).sum().item())
        loss = model(**batch).loss.item()
        if not math.isfinite(loss):
            raise RuntimeError('Non-finite development loss')
        nll += loss*n
        tokens += n
    return nll/tokens


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/qwen3-0.6b')
    p.add_argument('--output', default='models/qwen3-food-lora')
    p.add_argument('--results', default='results/training_history.json')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--alpha', type=int, default=16)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--max-length', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.epochs, a.rank, a.alpha, a.threads, a.max_length) < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error('Training settings must be positive and finite')
    output, results = Path(a.output), Path(a.results)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        p.error(f'{output} already exists and is not empty; choose a new --output')
    if results.exists():
        p.error(f'{results} already exists; choose a new --results')
    train_raw, train_codes = read_examples('train.jsonl', 40)
    dev_raw, dev_codes = read_examples('dev.jsonl', 5)
    if train_codes & dev_codes:
        raise ValueError('Product overlap between train and dev')
    # Deliberately never read test.jsonl during training.
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    if tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer has no EOS token')
    train = [encode(x, tokenizer, a.max_length) for x in train_raw]
    dev = [encode(x, tokenizer, a.max_length) for x in dev_raw]
    print('Loading base model on CPU (FP32)...', flush=True)
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    base.config.use_cache = False
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=a.rank, lora_alpha=a.alpha,
                     lora_dropout=0.05, target_modules=['q_proj', 'v_proj'], bias='none')
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    params = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    output.mkdir(parents=True, exist_ok=True)
    results.parent.mkdir(parents=True, exist_ok=True)
    initial = dev_loss(model, dev)
    history = {'config': vars(a), 'base_model_source': a.model,
               'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__},
               'data_sha256': {f: sha256(f) for f in ['train.jsonl', 'dev.jsonl']},
               'train_examples': len(train), 'dev_examples': len(dev),
               'trainable_parameters': sum(x.numel() for x in params),
               'total_parameters': sum(x.numel() for x in model.parameters()),
               'initial_dev_loss': initial, 'epochs': [], 'best_epoch': None,
               'best_dev_loss': None, 'completed': False}
    write_json(results, history)
    print(f'Initial dev loss: {initial:.6f}', flush=True)
    best = float('inf')
    step = 0
    for epoch in range(1, a.epochs+1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        nll, tokens = 0.0, 0
        ep_start = time.perf_counter()
        for idx in order:
            batch = train[idx]
            t = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            n = int((batch['labels'][:, 1:] != -100).sum().item())
            nll += loss.item()*n
            tokens += n
            step += 1
            print(f'Epoch {epoch}/{a.epochs} | Step {step}/{a.epochs*len(train)} | Loss={loss.item():.4f} | {time.perf_counter()-t:.2f}s', flush=True)
        val = dev_loss(model, dev)
        improved = val < best
        if improved:
            best = val
            model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)
            history['best_epoch'] = epoch
            history['best_dev_loss'] = val
        history['epochs'].append({'epoch': epoch, 'train_loss': nll/tokens, 'dev_loss': val,
                                  'seconds': time.perf_counter()-ep_start, 'saved_best': improved})
        history['elapsed_seconds'] = time.perf_counter()-start
        write_json(results, history)
        print(f'Epoch {epoch}: train_loss={nll/tokens:.6f} dev_loss={val:.6f} best={improved}', flush=True)
    history['completed'] = True
    history['elapsed_seconds'] = time.perf_counter()-start
    write_json(results, history)
    print(f'Best trained epoch: {history["best_epoch"]}; dev loss: {best:.6f} (base: {initial:.6f})')
    print(f'Adapter: {output} | History: {results}')
    if best >= initial:
        print('WARNING: no trained epoch improved initial development loss.')


if __name__ == '__main__':
    main()
