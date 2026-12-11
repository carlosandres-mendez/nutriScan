#!/usr/bin/env python3
"""Generate 65 distinct product QA examples: 40 train, 5 dev, 20 test."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import unicodedata

COUNTS = {'train': 40, 'dev': 5, 'test': 20}
RANGES = {'energy-kcal': (0, 900), 'proteins': (0, 100), 'sugars': (0, 100)}
COLUMNS = ['code', 'product_name', 'brands', 'nutriments', 'obsolete', 'no_nutrition_data']


def normalize_name(name):
    name = unicodedata.normalize('NFKD', name.casefold())
    name = ''.join(c for c in name if not unicodedata.combining(c))
    return ' '.join(re.sub(r'[\W_]+', ' ', name).split())


def select_product(row, rg, codes, names, stats):
    code = (row.get('code') or '').strip()
    if not code or not re.fullmatch(r'[0-9]+', code):
        stats['invalid_code'] += 1
        return None
    if row.get('obsolete') or row.get('no_nutrition_data'):
        stats['obsolete_or_no_nutrition'] += 1
        return None
    translations = {n.get('lang'): ' '.join(n['text'].split())
                    for n in row.get('product_name') or [] if n and n.get('text') and n['text'].strip()}
    name = (translations.get('es') or translations.get('en') or translations.get('main')
            or next(iter(translations.values()), None))
    if not name or len(name) > 160 or not normalize_name(name):
        stats['invalid_name'] += 1
        return None
    key = normalize_name(name)
    if code in codes or key in names:
        stats['duplicates'] += 1
        return None
    nutrients = {}
    for n in row.get('nutriments') or []:
        if not n or n.get('name') not in RANGES:
            continue
        k, v = n['name'], n.get('100g')
        if v is None or not math.isfinite(v):
            continue
        lo, hi = RANGES[k]
        if not lo <= v <= hi:
            stats['implausible_values'] += 1
            return None
        if k in nutrients and not math.isclose(nutrients[k], v, abs_tol=0.0001):
            stats['conflicting_values'] += 1
            return None
        nutrients[k] = float(v)
    if set(nutrients) != set(RANGES):
        stats['missing_nutrients'] += 1
        return None
    return {'codigo': code, 'nombre': name, 'marca': row.get('brands'),
            'nutrientes': {k: round(v, 2) for k, v in nutrients.items()}, 'row_group': rg}


def example(p):
    n = p['nutrientes']
    question = ('¿Cuáles son los valores de energía, proteínas y azúcar del producto '
                f'{p["nombre"]} (código {p["codigo"]}) por 100 g o 100 ml?')
    answer = (f'Energía: {n["energy-kcal"]:g} kcal; '
              f'proteínas: {n["proteins"]:g} g; azúcar: {n["sugars"]:g} g.')
    return {'messages': [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='food.parquet')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-row-groups', type=int, default=200)
    args = parser.parse_args()
    if args.max_row_groups < 65:
        parser.error('--max-row-groups must be at least 65')
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(args.input)
    missing = set(COLUMNS) - set(pf.schema_arrow.names)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    print(f'Registros originales: {pf.metadata.num_rows:,}\nRow groups: {pf.num_row_groups}')
    rng = random.Random(args.seed)
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    products, codes, names = [], set(), set()
    stats = Counter()
    for rg in groups[:args.max_row_groups]:
        stats['row_groups_examined'] += 1
        selected = False
        for batch in pf.iter_batches(batch_size=1024, columns=COLUMNS, row_groups=[rg]):
            rows = batch.to_pylist()
            rng.shuffle(rows)
            for row in rows:
                stats['examined'] += 1
                product = select_product(row, rg, codes, names, stats)
                if product is None:
                    continue
                products.append(product)
                codes.add(product['codigo'])
                names.add(normalize_name(product['nombre']))
                selected = True
                break
            if selected:
                break
        if len(products) == sum(COUNTS.values()):
            break
    if len(products) != sum(COUNTS.values()):
        raise SystemExit(f'Only {len(products)} valid products; increase --max-row-groups. No outputs written.')
    assert len(codes) == len(names) == 65
    random.Random(args.seed).shuffle(products)
    start = 0
    outputs = {}
    for split, count in COUNTS.items():
        rows = products[start:start+count]
        start += count
        for row in rows:
            row['split'] = split
        outputs[f'{split}.jsonl'] = ''.join(json.dumps(example(p), ensure_ascii=False, allow_nan=False)+'\n' for p in rows)
    outputs['food_sample_lora.json'] = json.dumps(products, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    for path, data in outputs.items():
        Path(path).write_text(data, encoding='utf-8')
    for split, count in COUNTS.items():
        print(f'{split}.jsonl: {count} ejemplos')
    print(f'Productos seleccionados: {len(products)}\nCódigos distintos: {len(codes)}\nNombres normalizados distintos: {len(names)}')
    print(f'Semilla: {args.seed}\nEstadísticas: {dict(stats)}')
    print('Dataset generado correctamente.')


if __name__ == '__main__':
    main()
