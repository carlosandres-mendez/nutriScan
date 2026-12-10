import json
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

from peft import PeftModel

MODEL_PATH = "models/qwen3-0.6b"
ADAPTER_PATH = "models/qwen3-food-lora"

torch.set_num_threads(6)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

base = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model = PeftModel.from_pretrained(
    base,
    ADAPTER_PATH
)

model.eval()


@torch.inference_mode()
def consultar(pregunta):

    mensajes = [
        {
            "role": "user",
            "content": pregunta
        }
    ]

    prompt = tokenizer.apply_chat_template(
        mensajes,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt"
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    generados = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    return tokenizer.decode(
        generados,
        skip_special_tokens=True
    ).strip()


def normalizar(texto):
    return " ".join(
        texto.lower().strip().split()
    )


for archivo in [
    "train.jsonl",
    "test_seen.jsonl",
    "test_unseen.jsonl"
]:

    with open(archivo, encoding="utf-8") as f:
        ejemplos = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    aciertos_base = 0
    aciertos_lora = 0

    print("\n" + "=" * 60)
    print("DATASET:", archivo)
    print("=" * 60)

    for ejemplo in ejemplos:

        pregunta = ejemplo["messages"][0]["content"]
        esperada = ejemplo["messages"][1]["content"]

        with model.disable_adapter():
            respuesta_base = consultar(pregunta)

        respuesta_lora = consultar(pregunta)

        aciertos_base += (
            normalizar(respuesta_base)
            == normalizar(esperada)
        )

        aciertos_lora += (
            normalizar(respuesta_lora)
            == normalizar(esperada)
        )

        print("\nPregunta:", pregunta)
        print("Esperada:", esperada)
        print("Modelo base:", respuesta_base)
        print("Modelo LoRA:", respuesta_lora)

    total = len(ejemplos)

    print("\n=== RESULTADOS ===")
    print(
        f"Base: {aciertos_base}/{total} "
        f"({100*aciertos_base/total:.2f}%)"
    )
    print(
        f"LoRA: {aciertos_lora}/{total} "
        f"({100*aciertos_lora/total:.2f}%)"
    )
