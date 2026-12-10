import json
import math
import random
import pyarrow.parquet as pq

NUM_PRODUCTOS = 10
MAX_ROW_GROUPS = 50

pf = pq.ParquetFile("food.parquet")

nutrientes = {
    "proteins": ("proteínas", "g"),
    "sugars": ("azúcar", "g"),
    "energy-kcal": ("energía", "kcal")
}

productos = []
codigos = set()
examinados = 0

for batch in pf.iter_batches(
    batch_size=1024,
    columns=[
        "code",
        "product_name",
        "brands",
        "nutriments",
        "obsolete"
    ],
    row_groups=range(
        min(MAX_ROW_GROUPS, pf.num_row_groups)
    )
):
    for row in batch.to_pylist():
        examinados += 1

        codigo = row["code"]

        if not codigo or codigo in codigos:
            continue

        if row["obsolete"]:
            continue

        nombres = {
            n["lang"]: n["text"]
            for n in row["product_name"] or []
            if n and n.get("text")
        }

        nombre = (
            nombres.get("es")
            or nombres.get("en")
            or nombres.get("main")
            or next(iter(nombres.values()), None)
        )

        if not nombre or len(nombre) > 160:
            continue

        valores = {}

        for n in row["nutriments"] or []:
            if not n:
                continue

            clave = n.get("name")
            valor = n.get("100g")

            if (
                clave in nutrientes
                and valor is not None
                and math.isfinite(valor)
                and valor >= 0
            ):
                valores[clave] = round(valor, 2)

        if not all(k in valores for k in nutrientes):
            continue

        productos.append({
            "codigo": codigo,
            "nombre": nombre,
            "marca": row["brands"],
            "nutrientes": valores
        })

        codigos.add(codigo)

        if len(productos) >= NUM_PRODUCTOS:
            break

    if len(productos) >= NUM_PRODUCTOS:
        break

if len(productos) < NUM_PRODUCTOS:
    raise SystemExit(
        "No se encontraron suficientes productos."
    )

random.Random(42).shuffle(productos)

with open("food_sample_lora.json", "w", encoding="utf-8") as f:
    json.dump(
        productos, f,
        ensure_ascii=False,
        indent=2
    )


def generar_ejemplos(productos, variante=False):
    ejemplos = []

    for p in productos:
        producto = (
            f'{p["nombre"]} '
            f'(código {p["codigo"]})'
        )

        for clave, valor in p["nutrientes"].items():

            nutriente, unidad = nutrientes[clave]

            if variante:
                pregunta = (
                    f"Indica el contenido de {nutriente} "
                    f"de {producto} por 100 g o 100 ml. "
                    "Responde únicamente con valor y unidad."
                )
            else:
                pregunta = (
                    f"¿Cuál es el contenido de {nutriente} "
                    f"del producto {producto} "
                    "por 100 g o 100 ml? "
                    "Responde únicamente con valor y unidad."
                )

            respuesta = f"{valor:g} {unidad}"

            ejemplos.append({
                "messages": [
                    {
                        "role": "user",
                        "content": pregunta
                    },
                    {
                        "role": "assistant",
                        "content": respuesta
                    }
                ]
            })

    return ejemplos


def guardar_jsonl(archivo, ejemplos):
    with open(archivo, "w", encoding="utf-8") as f:
        for ejemplo in ejemplos:
            f.write(
                json.dumps(
                    ejemplo,
                    ensure_ascii=False
                ) + "\n"
            )

    print(f"{archivo}: {len(ejemplos)} ejemplos")


train = productos[:8]
test = productos[8:]

guardar_jsonl(
    "train.jsonl",
    generar_ejemplos(train)
)

guardar_jsonl(
    "test_seen.jsonl",
    generar_ejemplos(train[:2], variante=True)
)

guardar_jsonl(
    "test_unseen.jsonl",
    generar_ejemplos(test, variante=True)
)

print("Registros examinados:", examinados)
print("Productos seleccionados:", len(productos))
