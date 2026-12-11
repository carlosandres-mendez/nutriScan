#!/usr/bin/env python3
"""Compare Qwen3 baseline and LoRA with identical greedy decoding and no food context."""
import argparse
from contextlib import nullcontext
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

# Metrics can be tested without loading ML dependencies or the model.
LABELS = {'energy': ('energia', 'kcal'), 'protein': ('proteinas', 'g'), 'sugar': ('azucar', 'g')}
NUMBER = r'[+-]?\d+(?:[.,]\d+)?'
EXPECTED_COUNTS = {'train': 40, 'dev': 5, 'test': 20, 'seen': 40}


def normalize(s):
    return ' '.join(''.join(c for c in unicodedata.normalize('NFKD', s.casefold()) if not unicodedata.combining(c)).split())


def parse_nutrients(text):
    """Only recognize labeled values with correct units; ambiguous repeated labels are invalid."""
    text = normalize(text)
    out = {}
    for name, (label, unit) in LABELS.items():
        # Avoid interpreting thousands separators or trailing digits as a unit.
        pattern = rf'\b{label}\s*:\s*({NUMBER})\s*{unit}\b'
        found = re.findall(pattern, text)
        if len(found) == 1:
            out[name] = Decimal(found[0].replace(',', '.'))
    return out


def format_ok(text):
    pattern = rf'energia\s*:\s*{NUMBER}\s*kcal\s*;\s*proteinas\s*:\s*{NUMBER}\s*g\s*;\s*azucar\s*:\s*{NUMBER}\s*g\s*\.?'
    return bool(re.fullmatch(pattern, normalize(text)))


def score(expected, predicted, tolerance=Decimal('0.01')):
    ref, pred = parse_nutrients(expected), parse_nutrients(predicted)
    if set(ref) != set(LABELS):
        raise ValueError(f'Invalid reference response: {expected}')
    checks = {}
    for key in LABELS:
        error = abs(pred[key]-ref[key]) if key in pred else None
        checks[key] = {'expected': float(ref[key]), 'predicted': float(pred[key]) if key in pred else None,
                       'absolute_error': float(error) if error is not None else None,
                       'correct': error is not None and error <= tolerance}
    return {'exact_match': ' '.join(expected.lower().split()) == ' '.join(predicted.lower().split()),
            'format_correct': format_ok(predicted), 'all_nutrients_correct': all(x['correct'] for x in checks.values()),
            'nutrients': checks}


def summarize(rows):
    n = len(rows)
    if not n:
        raise ValueError('Empty evaluation dataset')
    result = {'examples': n}
    for metric in ['exact_match', 'format_correct', 'all_nutrients_correct']:
        count = sum(r['scores'][metric] for r in rows)
        result[metric] = {'correct': count, 'total': n, 'accuracy_pct': 100*count/n}
    hits = 0
    result['per_nutrient'] = {}
    for key in LABELS:
        values = [r['scores']['nutrients'][key] for r in rows]
        correct = sum(v['correct'] for v in values)
        errors = [v['absolute_error'] for v in values if v['absolute_error'] is not None]
        hits += correct
        result['per_nutrient'][key] = {'correct': correct, 'total': n, 'accuracy_pct': 100*correct/n,
                                      'parsed': len(errors), 'missing_or_invalid': n-len(errors),
                                      'mae_parsed_only': sum(errors)/len(errors) if errors else None}
    result['nutrient_accuracy'] = {'correct': hits, 'total': 3*n, 'accuracy_pct': 100*hits/(3*n)}
    result['mean_seconds'] = sum(r['seconds'] for r in rows)/n
    return result


def load_split(split):
    path = Path('train.jsonl' if split == 'seen' else f'{split}.jsonl')
    data = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(data) != EXPECTED_COUNTS[split]:
        raise ValueError(f'{path}: expected {EXPECTED_COUNTS[split]}, found {len(data)}')
    out, codes = [], set()
    for row in data:
        m = row['messages']
        if len(m) != 2 or [x['role'] for x in m] != ['user', 'assistant']:
            raise ValueError(f'{path}: invalid example')
        question, answer = m[0]['content'], m[1]['content']
        match = re.search(r'\(código ([^)]+)\)', question)
        if not match or match[1] in codes:
            raise ValueError(f'{path}: missing or duplicate product code')
        codes.add(match[1])
        if set(parse_nutrients(answer)) != set(LABELS):
            raise ValueError(f'{path}: invalid expected values')
        if split == 'seen':
            prefix = '¿Cuáles son los valores de energía, proteínas y azúcar del producto '
            suffix = ' por 100 g o 100 ml?'
            if not question.startswith(prefix) or not question.endswith(suffix):
                raise ValueError('Cannot reformulate unexpected question format')
            product = question[len(prefix):-len(suffix)]
            question = f'Indica la información nutricional de {product} por cada 100 g o 100 ml: energía, proteínas y azúcar.'
        out.append((question, answer))
    return out, hashlib.sha256(path.read_bytes()).hexdigest(), codes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/qwen3-0.6b')
    p.add_argument('--adapter', default='models/qwen3-food-lora')
    p.add_argument('--mode', choices=['base', 'compare'], required=True)
    p.add_argument('--splits', nargs='+', choices=EXPECTED_COUNTS, required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--max-new-tokens', type=int, default=96)
    p.add_argument('--tolerance', type=Decimal, default=Decimal('0.01'))
    a = p.parse_args()
    if not a.tolerance.is_finite() or a.tolerance < 0 or min(a.threads, a.max_new_tokens) < 1:
        p.error('Invalid tolerance or resource settings')
    if len(set(a.splits)) != len(a.splits):
        p.error('Duplicate split')
    output = Path(a.output)
    if output.exists():
        p.error(f'{output} already exists; choose another output path')
    datasets = {split: load_split(split) for split in a.splits}
    unique = [split for split in a.splits if split != 'seen']
    for i, first in enumerate(unique):
        for second in unique[i+1:]:
            if datasets[first][2] & datasets[second][2]:
                raise ValueError(f'Product overlap: {first} and {second}')
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    eos = base.generation_config.eos_token_id
    gen = GenerationConfig(do_sample=False, max_new_tokens=a.max_new_tokens,
                           eos_token_id=eos if eos is not None else tokenizer.eos_token_id,
                           pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                           use_cache=True)
    if a.mode == 'compare':
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, a.adapter, is_trainable=False)
    else:
        model = base
    model.eval()

    @torch.inference_mode()
    def generate(question):
        prompt = tokenizer.apply_chat_template([{'role':'user','content':question}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt')
        t = time.perf_counter()
        ids = model.generate(**inputs, generation_config=gen)
        elapsed = time.perf_counter()-t
        answer = tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        return answer, elapsed

    report = {'mode': a.mode, 'model': a.model, 'adapter': a.adapter if a.mode == 'compare' else None,
              'torch': torch.__version__, 'transformers': transformers.__version__, 'dtype': 'float32',
              'device': 'cpu', 'decoding': 'greedy', 'thinking': False, 'threads': a.threads,
              'max_new_tokens': a.max_new_tokens, 'numeric_absolute_tolerance': str(a.tolerance),
              'splits': {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    for split, (data, checksum, _) in datasets.items():
        print(f'\n=== {split.upper()} ({len(data)}) ===', flush=True)
        split_result = {'data_sha256': checksum, 'models': {}}
        for variant in (['base', 'lora'] if a.mode == 'compare' else ['base']):
            rows = []
            cm = model.disable_adapter() if a.mode == 'compare' and variant == 'base' else nullcontext()
            with cm:
                for i, (question, expected) in enumerate(data, 1):
                    predicted, seconds = generate(question)
                    scores = score(expected, predicted, a.tolerance)
                    rows.append({'question':question, 'expected':expected, 'predicted':predicted,
                                 'seconds':seconds, 'scores':scores})
                    print(f'{variant} {i}/{len(data)} | {seconds:.2f}s | all_correct={scores["all_nutrients_correct"]}\n  Expected: {expected}\n  Predicted: {predicted}', flush=True)
            summary = summarize(rows)
            split_result['models'][variant] = {'summary': summary, 'examples': rows}
            print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        report['splits'][split] = split_result
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print(f'\nResults: {output}', flush=True)


if __name__ == '__main__':
    main()
