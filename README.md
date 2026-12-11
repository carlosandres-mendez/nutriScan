<p align="center"><img src="docs/logo.png" alt="NutriScan logo" width="180"></p>

# Food Nutrition QA with Qwen3-0.6B and LoRA

A small-scale, reproducible experiment in parameter-efficient fine-tuning for food nutrition question answering on limited computational resources.

**Project status:** In development — 65-product dataset, baseline, LoRA training (3 epochs, best epoch 2) and development comparison completed; hybrid LoRA + structured RAG demo available (`demo_nutriscan.py`); final test of the four configurations completed (base, LoRA, RAG, LoRA + RAG); Hugging Face publication pending.

## 1. Project description

Nutrition databases contain detailed information about millions of food products. This project investigates whether a small language model can acquire product-specific nutritional information through supervised fine-tuning (SFT) with Low-Rank Adaptation (LoRA), without retrieving records at inference time.

### Research question

**Can LoRA fine-tuning improve the accuracy of Qwen3-0.6B when answering nutritional questions about food products, using only 40 training examples and limited computational resources?**

We distinguish recall of trained product facts, robustness to paraphrased questions about those products, and prediction on entirely held-out products. We do not expect fine-tuning to reveal exact values for products whose nutritional information was never provided.

### Objectives

- Create a small, reproducible dataset of 65 distinct food products from a large Parquet file.
- Establish the performance of unmodified Qwen3-0.6B before fine-tuning.
- Train a LoRA adapter locally using CPU-based supervised learning.
- Compare factual accuracy, formatting and computational cost before and after training.
- Publish the dataset subset, scripts, evaluation results and trained adapter for reproducibility.

### Hypothesis

LoRA may improve recall and response formatting for products included in training, including when questions are rephrased. Improvement on unseen products is uncertain because exact nutritional facts cannot generally be inferred from product names or barcodes alone.

## 2. Pitch deck

> **One-slide pitch — proposed content**
>
> **Problem:** Can small language models acquire reliable domain-specific facts under strict resource constraints?
>
> **Approach:** Fine-tune Qwen3-0.6B with LoRA on 40 food-product QA examples using CPU resources. Reserve 5 products for development and 20 for final testing.
>
> **Evaluation:** Compare the unmodified model and the adapted model on identical prompts. Measure numeric accuracy for energy, protein and sugar, and distinguish recall from generalization.
>
> **Expected contribution:** A reproducible educational experiment demonstrating both the potential and limitations of low-cost fine-tuning.

**Pitch slide file:** Pending — export the approved slide as `docs/pitch-slide.png` or `docs/pitch-slide.pdf`, then embed or link it here.

<!-- Once available: ![Project pitch slide](docs/pitch-slide.png) -->

## 3. Team members and project roles

Replace the placeholders with confirmed team members. Multiple roles may be assigned to the same person. Include photographs and public contact details only with their consent.

| Photo | Team member | University | Contact | Role |
| --- | --- | --- | --- | --- |
| Pending | Carlos Andres Mendéz | Universidad de Costa Rica | carlosandres.mendez@ucr.ac.cr | Project coordination and repository management |
| Pending | Luis Gustavo Esquivel | Universidad de Costa Rica | luis.esquivel@ucr.ac.cr | Data engineering and dataset validation |
| Pending | Jason Murillo | Universidad de Costa Rica | jason.murillo@ucr.ac.cr | Model training and computational infrastructure |
| Pending | Victor Mata Quiros | Universidad Nacional | victor.mata.quiros@est.una.ac.cr | Evaluation, documentation and presentation |

Suggested photo location: `docs/team/`. Example Markdown after uploading a photo: `![Member name](docs/team/member-name.jpg)`.

## 4. Project plan and time frame

Proposed two-day working schedule (December 10–11, 2026, Costa Rica time). Dates and assignments must be confirmed by the team; training and publication may require additional time depending on measured performance.

| Work package | Target | Deliverable | Suggested owner | Status |
| --- | --- | --- | --- | --- |
| Define question, roles and repository | Dec 10 | Approved scope, README and GitHub collaborators | Project coordinator | Pending confirmation |
| Dataset extraction and validation | Dec 10 | 40/5/20 JSONL files and provenance record | Data engineer | Initial pilot verified; expanded sample pending |
| Base model evaluation | Dec 10 | Baseline predictions and metrics (train/dev; seal final predictions if precomputed) | Evaluation lead | Pending |
| LoRA smoke test and training | Dec 10–11 | Training logs, development loss, adapter | ML lead | Pending |
| Select configuration using development data | Dec 11 | Frozen model/checkpoint and configuration | ML lead | Pending |
| Final comparative evaluation | Dec 11 | Held-out test metrics, recall diagnostics and limitations | Evaluation lead | Pending |
| Publish to Hugging Face and GitHub | Dec 11 | Adapter, model card, dataset and results | Repository / ML leads | Pending |
| Prepare final slides and live demo | Dec 11 | Presentation PDF and reproducible demo | All members | Pending |

## 5. Dataset

### Source and scope

The local file `food.parquet` has the schema of the [Open Food Facts product database](https://huggingface.co/datasets/openfoodfacts/product-database). Confirm the exact download source and revision before publication.

| Source property | Observed value |
| --- | ---: |
| Local file size | 7.3 GB |
| Records | 4,843,801 |
| Parquet physical columns | 145 |
| Row groups | 4,841 |

Only a very small subset is needed. PyArrow reads selected columns and row groups rather than loading the entire dataset into memory.

### Dataset preparation

1. Use a fixed random seed (`42`) to select row groups and candidate records.
2. Extract product code, name, brand, and normalized nutrient values from the nested fields `product_name` and `nutriments`.
3. Require finite values for energy (`energy-kcal`), protein (`proteins`) and sugar (`sugars`). Exclude obsolete products and entries flagged as lacking nutrition data.
4. Remove duplicate product codes and normalized product names. Inspect near-duplicate variants and suspicious values where feasible.
5. Apply basic plausibility filters: energy 0–900 kcal, protein 0–100 g and sugar 0–100 g per normalized base of 100 g or 100 ml. These are screening heuristics, not independent verification of food labels.
6. Create one supervised question-answer example per product and retain the original product code for traceability.
7. Freeze the partitions and record the file hash and source revision. Do not modify the held-out test set in response to model results.

The initial extraction of 10 products was executed successfully. It exposed duplicate names and an anomalous 4,590 kcal record. The expanded extraction script addresses these issues; the 65-record output still needs to be confirmed.

### Dataset split (target)

| Split | Unique products | QA examples | Nutrient targets | Purpose |
| --- | ---: | ---: | ---: | --- |
| `train.jsonl` | 40 | 40 | 120 | Optimize LoRA weights |
| `dev.jsonl` | 5 | 5 | 15 | Select training configuration |
| `test.jsonl` | 20 | 20 | 60 | Final independent evaluation |
| **Total** | **65** | **65** | **195** | No product overlap between splits |

An additional diagnostic file, `test_seen.jsonl`, may contain 40 paraphrased prompts about the training products. This does not add new products or training examples and must be reported separately from the final test set.

### Example training record

Illustrative record from the initial extraction (not necessarily part of the expanded sample):

```json
{"messages":[{"role":"user","content":"¿Cuáles son los valores de energía, proteínas y azúcar del producto Lithuanian Rye Bread (código 0000127534587) por 100 g o 100 ml?"},{"role":"assistant","content":"Energía: 332.42 kcal; proteínas: 9.23 g; azúcar: 15.39 g."}]}
```

Questions and answers are in Spanish; product names retain their original language where needed. Values are taken from the dataset, not generated by an LLM. No nutritional values are included in the evaluation prompt.

### Data provenance and licensing

The upstream Open Food Facts product database is listed under the Open Database License (ODbL). Attribute Open Food Facts and review the applicable license obligations before redistributing the sample. Record the original download date, revision or checksum, and publish the subset with the appropriate notices. See the [upstream dataset](https://huggingface.co/datasets/openfoodfacts/product-database) and [licensing guidance](https://openfoodfacts.github.io/openfoodfacts-server/api/tutorials/license-be-on-the-legal-side/).

Do not commit the entire 7.3 GB source file to GitHub. Publish the small JSONL subsets and the extraction script instead.

## 6. Computational resources

The following environment was verified during setup; actual training resource usage is still to be measured.

| Component | Configuration |
| --- | --- |
| Operating system | Ubuntu 24.04.3 LTS under WSL2, x86-64 |
| CPU | 8 logical processors |
| RAM | 7.6 GiB total; 6.9 GiB available at measurement |
| Swap | 2 GiB |
| Free storage | 916 GB at measurement |
| GPU | Not confirmed; CPU training planned |
| Python | 3.12.3 |
| PyArrow | 26.0.1 |
| Ollama | 0.40.21 (Docker) |
| Ollama model | `qwen3:0.6b`, GGUF Q4_K_M, approximately 522 MB |
| Training libraries | PyTorch, Transformers, PEFT, Accelerate; record actual installed versions |

During training, record elapsed time, peak resident memory, actual precision, device, trainable parameter count and adapter size.

## 7. Model and fine-tuning method

- **Original model:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0.
- **Method:** supervised fine-tuning with LoRA using Hugging Face Transformers and PEFT.
- **Training:** freeze original model weights, optimize low-rank adapter matrices, and mask user/prompt tokens from the supervised loss.
- **Inference:** compare the same Hugging Face checkpoint with the adapter disabled and enabled. Use identical tokenization, prompt template, precision and generation settings. The existing quantized Ollama model is a separate smoke-test/demo option, not the primary baseline.

### Proposed initial hyperparameters

| Parameter | Value |
| --- | --- |
| Device / precision | CPU / FP32 |
| Random seed | 42 |
| LoRA rank (`r`) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Optimizer | AdamW |
| Learning rate | 0.0002 |
| Batch size | 1 |
| Epochs | 3 (initial trial) |
| Maximum sequence length | 256 tokens |
| Optimization steps | 120 for 3 epochs of 40 examples, with no gradient accumulation |
| Thinking mode | Disabled consistently for training and evaluation |

Run a short smoke test first. Evaluate development loss at the end of each epoch and save checkpoints. Use only the development set for model selection, acknowledging that five examples provide a noisy estimate. Record any changes and freeze the chosen configuration before examining final test results.

## 8. Evaluation protocol and results

### Protocol

1. Before fine-tuning, run baseline inference and record predictions and metrics for the training and development prompts. Final test baseline predictions may be computed and sealed in advance, or generated after the configuration is frozen.
2. Train on `train.jsonl` only and monitor development loss on `dev.jsonl` without gradient updates.
3. Freeze the selected adapter and generation configuration.
4. Evaluate both models on all 20 held-out test products using deterministic generation (greedy decoding), identical prompts and no external context or retrieval.
5. Report exact training-prompt recall and the paraphrased training-product diagnostic separately. These are not independent product-level generalization tests.

### Metrics

- **Exact Match:** percentage of complete responses matching the reference after predefined whitespace/case normalization.
- **Per-nutrient accuracy:** percentage of correct energy, protein and sugar values with valid units; use a fixed absolute tolerance of 0.01 in the corresponding unit to handle rounding/format differences.
- **Overall nutrient accuracy:** correctly reported nutrient values divided by all expected nutrient values (60 in the final test).
- **MAE:** mean absolute error for each nutrient, reported in its own unit and computed only on parseable, unit-valid predictions. Report parse coverage alongside MAE.
- **Format accuracy:** proportion of answers with all three identifiable nutrient fields and compatible units.
- **Efficiency:** training time, peak memory, adapter size and inference latency under comparable conditions.

Missing, ambiguous, non-finite or incorrectly unit-labeled predictions count as incorrect for accuracy; they must not silently become zero. Define scoring rules before final evaluation. Report raw counts as well as percentages because the test sample is small.

### Final test results — 20 unseen products

Measured on the 20 held-out products (60 nutritional targets), CPU only, greedy decoding, no external context. The hybrid configurations are reported in [Final experimental results](#final-experimental-results).

| Metric | Unmodified Qwen3-0.6B | LoRA fine-tuned | Difference |
| --- | --- | --- | --- |
| Exact Match (20) | 0% | 0% | 0 |
| Energy accuracy (20) | 0% | 0% | 0 |
| Protein accuracy (20) | 0% | 0% | 0 |
| Sugar accuracy (20) | 0% | 5% (1/20) | +5 pp |
| Overall nutrient accuracy (60) | 0/60 | 1/60 (1.67%) | +1 |
| Energy MAE (kcal) | 38.00* | 173.78 | — |
| Protein MAE (g) | 15.50* | 12.49 | — |
| Sugar MAE (g) | 37.00* | 13.04 | — |
| Format accuracy / parse coverage | 0% / 3 of 60 | 100% / 60 of 60 | +100 pp |
| Mean inference latency (s) | 15.09 | 5.30 | −9.79 |

\* Base-model MAE is computed from a single parseable value per nutrient and is not comparable with the LoRA column.

### Recall and paraphrase diagnostics

| Evaluation | Unmodified Qwen3-0.6B | LoRA fine-tuned |
| --- | --- | --- |
| Training prompts: exact match (40) | Pending | Pending |
| Training prompts: nutrient accuracy (120) | 0/120 | 10/120 (only 2 non-zero values) |
| Rephrased prompts about trained products: exact match (40) | Pending | Pending |
| Rephrased prompts: nutrient accuracy (120) | 0/120 | 7/120 (all zero values) |

Save individual predictions, expected answers, scores, timing, training logs and configuration in `results/`. Report both positive and negative findings. The final test is not a tuning set.

## Hybrid architecture: LoRA + structured RAG

Initial experiments showed that LoRA fine-tuning strongly improved the response structure of Qwen3-0.6B (format accuracy 0% → 100% on development products), but did not teach product-specific nutritional facts (0/15 correct values on development products; most correct values on training products were zeros).

To address this, NutriScan adds a lightweight Retrieval-Augmented Generation (RAG) layer that combines the existing fine-tuned model with a structured nutritional knowledge base.

### Features

- Natural-language questions about food products.
- Product identification by full name or barcode.
- Retrieval of nutritional records from `food_sample_lora.json` (65 products).
- Comparisons between up to five products in one question.
- Response generation with the existing LoRA adapter and the retrieved records as context.
- CPU-only inference; no additional training or GPU required.

### How it works

`demo_nutriscan.py` finds the products mentioned in the question (exact normalized name or barcode), builds a JSON context with their energy, protein and sugar values, and passes it to Qwen3-0.6B + LoRA with instructions to use only those values. The reference values are printed so the presenter can check the answer.

```bash
python -u demo_nutriscan.py             # interactive assistant (type "list" to see products)
python -u demo_nutriscan.py --compare   # also show the other three configurations
```

Example questions:

- How many calories does Melange Peps contain?
- How much sugar does Orange smoothie contain?
- Compare the protein content of Melange Peps and Doritos.

### Final experimental results

The four configurations were evaluated on the same 20 test products, which were not used in LoRA training (3 nutrients each, 60 targets per configuration), locally on CPU. The RAG configurations retrieve the product records from the JSON knowledge base before generating.

| Metric | A. Qwen3 base | B. Qwen3 + LoRA | C. Qwen3 + RAG | D. NutriScan (LoRA + RAG) |
| --- | --- | --- | --- | --- |
| Exact Match | 0% | 0% | 0% | 10% |
| Response format accuracy | 0% | 100% | 0% | 100% |
| Energy accuracy | 0% | 0% | 100% | 100% |
| Protein accuracy | 0% | 0% | 100% | 100% |
| Sugar accuracy | 0% | 5% | 100% | 100% |
| Correct nutritional values | 0/60 | 1/60 | 60/60 | 60/60 |
| All nutrients correct | 0% | 0% | 100% | 100% |
| Energy MAE (kcal) | 38.00* | 173.78 | 0.00 | 0.00 |
| Protein MAE (g) | 15.50* | 12.49 | 0.00 | 0.00 |
| Sugar MAE (g) | 37.00* | 13.04 | 0.00 | 0.00 |
| Parsed nutritional values | 3/60 | 60/60 | 60/60 | 60/60 |
| Mean inference time | 15.09 s | 5.30 s | 11.32 s | 8.71 s |

\* MAE uses parsed values under relaxed criteria; the base model produced only one parseable value per nutrient, so its MAE is not comparable. Strict and relaxed nutritional accuracy were identical for every configuration.

Knowledge retrieval: 20 of 20 products retrieved and uniquely identified (100%).

**Key findings**

- **LoRA** raised response format accuracy from 0% to 100%, but without external knowledge it recalled almost no facts (1/60).
- **Structured RAG** raised nutritional accuracy to 100% by giving the model the relevant records.
- **The hybrid** is the only configuration with both 100% nutritional accuracy and 100% format accuracy.
- **Efficiency:** NutriScan answered about 23% faster than base + RAG and about 42% faster than the base model, without extra fine-tuning or a GPU.

LoRA and RAG are complementary: LoRA shapes the response and task behaviour, RAG supplies product-specific facts.

Results and logs: `results/hybrid_test.json`, `results/hybrid_test.log`. To reproduce:

```bash
python -u evaluate_nutriscan.py --threads 6 --output results/hybrid_test_new.json
```

### Limitations and future work

- Small evaluation (20 test products). Their records were in the knowledge base, so the results show retrieval and context use, not memorization or prediction of unknown nutritional facts.
- Small JSON knowledge base and deterministic product identification: a product must be written with its full name or barcode. Ambiguous names, missing records, complex questions and multi-product comparisons still need evaluation.
- The LoRA adapter was trained without retrieved context, so it may follow its learned answer format instead of the context; generated answers still require validation against the source.
- Future work: PostgreSQL integration, Model Context Protocol (MCP), semantic product search, predictive nutritional models and automated response validation.

The main goal is to show how small language models can use external factual knowledge while running on limited computational resources.

## 9. Reproduce the experiment

The commands below describe the intended workflow; update the scripts to support the new split and evaluation protocol before running the complete sequence.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.53.3 peft==0.16.0 accelerate==1.8.1 safetensors pyarrow requests
pip check

# Record exact environment versions after installation.
pip freeze > requirements-lock.txt

# Place the source food.parquet in the repository root.
python prepare_dataset.py
wc -l train.jsonl dev.jsonl test.jsonl
sha256sum food.parquet train.jsonl dev.jsonl test.jsonl

# Download the unmodified model. Record/pin its revision for reproducibility.
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b
```

Planned commands after updating the scripts:

```bash
# Run the base-model evaluation before training (interface to be implemented).
python evaluate_lora.py --mode base --split train
python evaluate_lora.py --mode base --split dev

# Smoke test and then the selected full training configuration.
EPOCHS=1 python -u train_lora.py
mkdir -p results
set -o pipefail
/usr/bin/time -v python -u train_lora.py 2>&1 | tee results/training.log

# Run after freezing the adapter and evaluation configuration.
python evaluate_lora.py --mode compare --split test
```

The previous evaluation script used `test_seen.jsonl` and `test_unseen.jsonl` and does not yet implement these command-line options. Update it and add development-set evaluation/checkpoint selection to the training script before using the planned commands. Store the smoke-test adapter separately or start the full run from the original model.

## 10. Hugging Face publication

**Fine-tuned adapter URL:** Pending — replace with the actual public Hugging Face repository URL after upload.

Publish the selected LoRA adapter, configuration and a model card. Include the exact base model revision, dataset provenance, training settings, evaluation results and limitations. An adapter-only repository is sufficient to reproduce the adapted model when loaded with the original base weights.

Example upload, after authenticating and creating the target repository:

```bash
hf auth login
hf upload YOUR_HF_USERNAME/qwen3-food-lora models/qwen3-food-lora . --repo-type model
```

Ensure the selected adapter directory contains `adapter_model.safetensors`, `adapter_config.json` and an accurate model card. In `adapter_config.json`, use the portable base model identifier `Qwen/Qwen3-0.6B` rather than a machine-specific local path, and record the exact revision. Do not commit authentication tokens.

Reference: [Hugging Face PEFT quicktour](https://huggingface.co/docs/peft/quicktour).

## 11. Presentation and live demo

**Presentation PDF:** Pending — planned path `docs/presentation.pdf`.

Suggested slide sequence:

1. Team members, affiliations and roles.
2. Problem, motivation and research question.
3. Dataset source, cleaning, sample and 40/5/20 split.
4. Computational resources and experimental constraints.
5. LoRA method, model, training configuration and loss curves.
6. Baseline vs. fine-tuned results and recall/generalization analysis.
7. Live demonstration using one trained product with a paraphrased question and one held-out product; show the reference values after inference and discuss any errors.
8. Conclusions, limitations, GitHub and Hugging Face links.

The demo can use the same local Transformers/PEFT inference pipeline as the evaluation. If time permits, merge the adapter into the model, convert to GGUF and import into Ollama for an additional demo. The GGUF model is optional and should not replace the controlled comparison.

## 12. Repository layout

Proposed layout, preserving the existing root-level Python scripts and datasets:

```text
.
├── README.md
├── .gitignore
├── requirements-lock.txt
├── prepare_dataset.py
├── train_lora.py
├── evaluate_lora.py
├── food_sample_lora.json
├── train.jsonl
├── dev.jsonl
├── test.jsonl
├── test_seen.jsonl                 # optional diagnostic, not training data
├── docs/
│   ├── pitch-slide.png
│   ├── presentation.pdf
│   └── team/
└── results/
    ├── training.log
    ├── configuration.json
    ├── metrics.json
    └── predictions.jsonl
```

Keep `food.parquet`, `.venv/`, downloaded base weights, temporary checkpoints and secrets out of Git. Publish trained adapter weights through Hugging Face. Suggested `.gitignore` entries:

```gitignore
.venv/
__pycache__/
*.pyc
food.parquet
models/
.env
backup-dataset-*/
```

If the team intends to keep the final test blind, retain `test.jsonl` and the combined sample manifest privately until model selection and evaluation are complete, then publish them as required.

## 13. Deliverable checklist

- [ ] Assign project roles and confirm the timeline.
- [ ] Create the GitHub repository and invite all team members.
- [ ] Complete team photographs, universities and contact links in this README.
- [ ] Upload the approved pitch slide and link/embed it in the README.
- [ ] Generate and validate the 65-product dataset, with source attribution.
- [ ] Execute and record unmodified Qwen3 baseline testing.
- [ ] Train the LoRA adapter and document hyperparameters and resource usage.
- [ ] Select the final adapter using development results only.
- [ ] Complete comparative final test and separate recall/paraphrase diagnostics.
- [ ] Publish the trained adapter and model card to Hugging Face; add the URL here.
- [ ] Add the final presentation PDF and prepare the live demonstration.
- [ ] Publish dataset files, scripts, methodology and test results in GitHub.

## 14. Limitations and responsible use

This is an educational proof of concept, not a validated nutrition information service. The sample is small and not necessarily representative of the full database. Different barcodes or names may refer to similar products even after deduplication. Nutritional records may be incomplete, inaccurate or outdated, and normalized values may refer to 100 g or 100 ml depending on the product. Exact unseen-product facts are not identifiable from a product name or barcode alone. Pretraining exposure to public product data is also unknown. Do not use generated answers as a substitute for verified product labels or professional nutritional guidance.

## 15. References

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/quicktour)
- [Open Food Facts product database](https://huggingface.co/datasets/openfoodfacts/product-database)
- [Open Food Facts licensing guidance](https://openfoodfacts.github.io/openfoodfacts-server/api/tutorials/license-be-on-the-legal-side/)

