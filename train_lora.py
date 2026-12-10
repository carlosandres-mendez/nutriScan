import json
import random
import time
import os

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

MODEL_PATH = "models/qwen3-0.6b"
OUTPUT_PATH = "models/qwen3-food-lora"

EPOCHS = int(os.getenv("EPOCHS", "3"))
LEARNING_RATE = 2e-4
MAX_LENGTH = 256

torch.manual_seed(42)
random.seed(42)
torch.set_num_threads(6)

print("Cargando tokenizador...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

print("Cargando modelo original...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.config.use_cache = False

print("Configurando LoRA...")

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "v_proj"
    ],
    bias="none"
)

model = get_peft_model(model, config)

model.print_trainable_parameters()

with open("train.jsonl", encoding="utf-8") as f:
    dataset = [
        json.loads(line)
        for line in f
        if line.strip()
    ]


def tokenizar(ejemplo):

    mensajes = ejemplo["messages"]

    prompt = tokenizer.apply_chat_template(
        mensajes[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    respuesta = (
        mensajes[-1]["content"]
        + tokenizer.eos_token
    )

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    respuesta_ids = tokenizer.encode(
        respuesta,
        add_special_tokens=False
    )

    input_ids = prompt_ids + respuesta_ids

    # -100 evita calcular pérdida sobre el prompt.
    labels = (
        [-100] * len(prompt_ids)
        + respuesta_ids
    )

    if len(input_ids) > MAX_LENGTH:
        raise ValueError(
            "Ejemplo excede MAX_LENGTH"
        )

    return {
        "input_ids": torch.tensor(
            [input_ids],
            dtype=torch.long
        ),
        "attention_mask": torch.ones(
            (1, len(input_ids)),
            dtype=torch.long
        ),
        "labels": torch.tensor(
            [labels],
            dtype=torch.long
        )
    }


dataset = [
    tokenizar(ejemplo)
    for ejemplo in dataset
]

optimizer = torch.optim.AdamW(
    [
        p for p in model.parameters()
        if p.requires_grad
    ],
    lr=LEARNING_RATE
)

model.train()

total_steps = EPOCHS * len(dataset)
global_step = 0
inicio = time.perf_counter()

print("\n=== INICIO DEL ENTRENAMIENTO ===")
print("Ejemplos:", len(dataset))
print("Epocas:", EPOCHS)
print("Pasos totales:", total_steps)

for epoch in range(EPOCHS):

    random.shuffle(dataset)

    epoch_loss = 0.0

    for batch in dataset:

        step_inicio = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)
        loss = outputs.loss

        if not torch.isfinite(loss):
            raise RuntimeError("Loss no finita")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        global_step += 1
        epoch_loss += loss.item()

        step_time = (
            time.perf_counter() - step_inicio
        )

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Step {global_step}/{total_steps} | "
            f"Loss={loss.item():.4f} | "
            f"Time={step_time:.2f}s",
            flush=True
        )

    print(
        f"Epoch {epoch+1} "
        f"Mean loss={epoch_loss/len(dataset):.4f}"
    )

    model.save_pretrained(OUTPUT_PATH)
    tokenizer.save_pretrained(OUTPUT_PATH)

print("\n=== ENTRENAMIENTO FINALIZADO ===")
print("Adaptador:", OUTPUT_PATH)
print(
    "Tiempo total:",
    round(time.perf_counter() - inicio, 2),
    "segundos"
)
