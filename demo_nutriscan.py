#!/usr/bin/env python3
"""NutriScan: interactive nutritional QA using local JSON retrieval and Qwen3 + LoRA."""
import argparse
import json
from pathlib import Path
import re
import time
import unicodedata
from contextlib import nullcontext


def normalize(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(re.sub(r'[^\w]+', ' ', text).split())


def find_products(question, products):
    q = normalize(question)
    matches = []
    for p in products:
        code = str(p['codigo'])
        name = normalize(p['nombre'])
        code_found = re.search(r'(?<!\d)' + re.escape(code) + r'(?!\d)', q)
        name_found = name and re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', q)
        if code_found or name_found:
            matches.append(p)
    return matches


def build_context(matches):
    records = []
    for p in matches:
        n = p['nutrientes']
        records.append({
            'producto': p['nombre'], 'codigo': p['codigo'],
            'energia_kcal': n.get('energy-kcal'),
            'proteinas_g': n.get('proteins'),
            'azucar_g': n.get('sugars'),
            'base': '100 g o 100 ml (según el producto)'
        })
    return json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true', help='Compare base/LoRA with and without retrieved data')
    parser.add_argument('--dataset', type=Path, default=root / 'food_sample_lora.json')
    parser.add_argument('--model', default=str(root / 'models/qwen3-0.6b'))
    parser.add_argument('--adapter', default=str(root / 'models/qwen3-food-lora'))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--show-context', action='store_true', help='Show retrieved JSON in normal mode')
    args = parser.parse_args()
    if args.threads < 1 or args.max_new_tokens < 1:
        parser.error('threads and max-new-tokens must be positive')
    products = json.loads(args.dataset.read_text(encoding='utf-8'))
    if not isinstance(products, list) or not products:
        parser.error('Expected a nonempty JSON list of products')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import PeftModel

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    print('Cargando Qwen3-0.6B en CPU...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        local_files_only=True)
    eos = base.generation_config.eos_token_id
    config = GenerationConfig(
        do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=True,
        eos_token_id=eos if eos is not None else tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.eval()

    @torch.inference_mode()
    def generate(question, use_adapter=True):
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False)
        start = time.perf_counter()
        with (nullcontext() if use_adapter else model.disable_adapter()):
            output = model.generate(**inputs, generation_config=config)
        answer = tokenizer.decode(output[0, inputs['input_ids'].shape[1]:],
                                  skip_special_tokens=True).strip()
        return answer, time.perf_counter() - start

    def show(title, prompt, use_adapter=True):
        print(f'\n=== {title} ===', flush=True)
        answer, elapsed = generate(prompt, use_adapter)
        print(answer or '(Respuesta vacía)')
        print(f'Tiempo de inferencia: {elapsed:.2f} s', flush=True)

    print(f'\nNutriScan listo | Base de conocimiento: {len(products)} productos')
    print('Escribe una pregunta con el nombre completo o código de uno o más productos.')
    print('Comandos: list (productos disponibles), exit (salir).')
    while True:
        try:
            question = input('\nTú: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nFin.')
            break
        if question.casefold() in ('exit', 'salir'):
            break
        if not question:
            continue
        if question.casefold() in ('list', 'lista'):
            for p in products:
                print(p['codigo'], p['nombre'], f"[{p.get('split', '?')}]")
            continue
        matches = find_products(question, products)
        if not matches:
            print('NutriScan: No encontré el producto. Escribe su nombre completo o código. Usa list para ver los productos.')
            continue
        if len(matches) > 5:
            print('Se encontraron demasiadas coincidencias. Especifica los códigos de hasta cinco productos.')
            continue
        context = build_context(matches)
        prompt = f'''Eres NutriScan, un asistente nutricional.
Responde en español, de forma breve y precisa, a la pregunta del usuario.
Usa exclusivamente los valores de las fichas. No inventes ni modifiques valores.
Si un dato o producto solicitado no está disponible, indícalo.
Si se pide comparar productos, usa sus valores registrados.
No interpretes un dato ausente como cero. Conserva las unidades y la base nutricional.

FICHAS NUTRICIONALES:
{context}

PREGUNTA DEL USUARIO:
{question}

RESPUESTA:'''
        # Display the source values so the presenter can verify model outputs.
        print('\n=== Fuente: food_sample_lora.json (valores de referencia) ===')
        for p in matches:
            n = p['nutrientes']
            print(f"{p['nombre']} ({p['codigo']}) [{p.get('split', '?')}]: "
                  f"Energía: {n.get('energy-kcal')} kcal; proteínas: {n.get('proteins')} g; "
                  f"azúcar: {n.get('sugars')} g (por 100 g o 100 ml, según producto).")
        if args.compare or args.show_context:
            print('\n=== Contexto recuperado ===\n' + context)
        if args.compare:
            show('A. Qwen3 base sin contexto', question, False)
            show('B. Qwen3 + LoRA sin contexto', question)
            show('C. Qwen3 base + contexto', prompt, False)
        show('D. NutriScan: Qwen3 + LoRA + contexto', prompt)


if __name__ == '__main__':
    main()
