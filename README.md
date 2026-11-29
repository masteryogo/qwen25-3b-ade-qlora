# Qwen2.5-3B-ADE-QLoRA: Structured Pharmacovigilance Extraction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masteryogo/qwen25-3b-ade-qlora/blob/main/fine_tuning.ipynb)
![Base Model](https://img.shields.io/badge/Base_Model-Qwen2.5--3B--Instruct-blue)
![Method](https://img.shields.io/badge/Fine--Tuning-QLoRA_(4--bit_NF4)-orange)
![Dataset](https://img.shields.io/badge/Dataset-ADE_Corpus_V2-green)
![Hardware](https://img.shields.io/badge/GPU-NVIDIA_L4_(24GB_bf16)-76B900)

> **Language / Idioma:** [English](#english) | [Português (PT-BR)](#português-pt-br)

---

<a name="english"></a>

## English

Supervised Fine-Tuning (SFT) with **QLoRA (4-bit NF4)** of **`Qwen/Qwen2.5-3B-Instruct`** for detection and structured relational extraction (strict JSON) of Adverse Drug Events (ADEs) from medical literature (PubMed/MEDLINE).

### Table of Contents
1. [Overview & Clinical Motivation](#1-overview--clinical-motivation)
2. [Architecture & ML Engineering Decisions](#2-architecture--ml-engineering-decisions)
3. [Task Contract (Input / Output Schema)](#3-task-contract-input--output-schema)
4. [Data Engineering & Leakage Prevention (Data Card)](#4-data-engineering--leakage-prevention-data-card)
5. [4-Layer Evaluation Protocol & Zero-Shot Baseline](#5-4-layer-evaluation-protocol--zero-shot-baseline)
6. [Training: SFT, Loss Masking & QLoRA Hyperparameters](#6-training-sft-loss-masking--qlora-hyperparameters)
7. [Known Limitations & Production Scope (Model Card)](#7-known-limitations--production-scope-model-card)
8. [Reproducibility](#8-reproducibility)
9. [References & Citation](#9-references--citation)

---

### 1. Overview & Clinical Motivation

#### The Real-World Problem: Post-Marketing Surveillance
Phase III clinical trials evaluate drugs across a few thousand selected volunteers over restricted timeframes—frequently underrepresenting polymedicated elderly patients, rare comorbidities, and long-latency adverse effects (e.g., *"Four years after the beginning of IFN therapy, he acutely developed moderate hyperglycemia and severe ketonuria..."*).

Once a drug reaches millions of patients, rare, delayed, or interaction-induced adverse reactions surface first as **unstructured free-text medical case reports in PubMed/MEDLINE**. Regulatory bodies (**FDA, EMA, ANVISA**) require pharmaceutical and drug safety teams to perform continuous **literature screening** to detect safety signals, structure cases, and report them (driving label updates, clinical warnings, or usage restrictions).

#### The Operational Bottleneck & Human-in-the-Loop Workflow
- **High volume, low signal-to-noise ratio:** Tens of thousands of biomedical articles are indexed weekly, and **~80% of clinical sentences do not describe an adverse event**, even when drugs and diseases co-occur.
- **Role of the model:** Acts as a **triage and pre-extraction engine** within a *human-in-the-loop* pipeline. It does not replace clinical judgment; instead, it filters out irrelevant sentences, flags candidates (`has_ade: true`), and outputs a **structured JSON draft** containing exact text spans for rapid validation by a pharmacist or physician.
- **Metric alignment:** In pharmacovigilance, a false positive costs a human reviewer a few seconds; a false negative can cause a rare safety signal to go unnoticed. Therefore, the system is designed for **high Recall**, **100% valid JSON**, and **near-zero extractive hallucination**.

---

### 2. Architecture & ML Engineering Decisions

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                        OFFLINE DATA PIPELINE                               │
│                                                                            │
│  ADE Corpus V2 (HF) ──► Sentence-Level Unification (20,896 unique)         │
│    ├─ classification      ├─ Order by start_char & dedup (205 dup pairs)   │
│    └─ drug_ade_relation   ├─ Alphanumeric normalization (norm_key)         │
│                           └─ Frozen Stratified Split (0% data leakage)     │
│                              (train=3,000 | val=400 | test=500)            │
└────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     SFT + QLoRA (Qwen2.5-3B-Instruct)                      │
│                                                                            │
│  Prompt (System + User) ──► Masked in Loss (labels = -100)                 │
│  Completion (JSON + EOS) ──► Cross-Entropy active ONLY on JSON tokens      │
│  Quantization: 4-bit NF4 (Double Quant + bf16) | LoRA r=16, alpha=32 (0.84%)│
└────────────────────────────────────────────────────────────────────────────┘
```

#### Why a 3B QLoRA LLM over Classical Pipelines or External APIs?

| Approach | Primary Bottleneck in Clinical Production | How This Project Solves It |
| :--- | :--- | :--- |
| **Classical 3-Stage Pipeline** *(Classifier → NER → Relation Extraction)* | **Cascading error propagation:** any boundary failure in NER or initial classification breaks downstream causal relation pairing. | **Single-pass End-to-End extraction:** the causal LLM jointly solves binary classification, span extraction, $N:M$ relational pairing, and JSON formatting. |
| **Proprietary LLM API + Few-Shot** *(GPT-4 / Claude with long prompts)* | **Privacy (HIPAA / LGPD) & Cost:** sensitive clinical texts often cannot leave private infrastructure; long few-shot prompts make large-scale screening expensive. | **On-Premise / Private VPC Deployment:** at 3B parameters in 4-bit NF4 (~2.06 GB VRAM), the model runs locally on commodity GPUs with a concise system prompt. |
| **Zero-Shot Small Open Model (3B)** | **Schema breakage & poor Recall:** the base model breaks JSON syntax (~11% invalid) and misses >76% of positive ADEs (binary Recall of `0.232`). | **Domain criteria compressed into weights:** SFT with completion-only loss aligns the model with formal pharmacovigilance annotation guidelines. |

---

### 3. Task Contract (Input / Output Schema)

Given a biomedical sentence in the user turn, the model must return **only** a valid JSON object matching the schema:

```json
{
  "has_ade": true,
  "events": [
    {
      "drug": "string (exact span from sentence)",
      "adverse_effect": "string (exact span from sentence)"
    }
  ]
}
```

#### System Prompt
```text
You are a clinical pharmacovigilance extractor. Given a medical sentence, identify if it explicitly describes an adverse drug event (ADE) caused by a named drug. Return ONLY a valid JSON object with schema: {"has_ade": boolean, "events": [{"drug": string, "adverse_effect": string}]}. Copy exact spans from the sentence. If there is no ADE caused by a named drug, return {"has_ade": false, "events": []}.
```

#### Real Corpus Examples (Edge Cases)

| Case Type | Input Sentence (`text`) | Target Output (`target`) |
| :--- | :--- | :--- |
| **Negative** *(Therapeutic indication, no ADE)* | `"Adalimumab belongs to the group of tumour necrosis factor-alpha inhibitors and has been approved for the treatment Crohn's Disease since 2007."` | `{"has_ade": false, "events": []}` |
| **Negative** *(Anaphora / no named drug in sentence)* | `"We describe a patient in whom impressive hypoglycemia developed following treatment with this agent."` | `{"has_ade": false, "events": []}` |
| **Positive Single ($1:1$)** | `"While on a maximal dose of phenylephrine she developed prominent positive U waves, which disappeared with the cessation of the drug."` | `{"has_ade": true, "events": [{"drug": "phenylephrine", "adverse_effect": "positive U waves"}]}` |
| **Positive Multi-Relation ($1:N$)** | `"2-CdA typically causes a long-lasting state of immunodeficiency and the profound influence of this drug on the immune system has raised questions concerning the emergence of secondary neoplasms after its use."` | `{"has_ade": true, "events": [{"drug": "2-CdA", "adverse_effect": "immunodeficiency"}, {"drug": "2-CdA", "adverse_effect": "secondary neoplasms"}]}` |

---

### 4. Data Engineering & Leakage Prevention (Data Card)

#### Benchmark Selection
We use the **[ADE Corpus V2](https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2)** (*Gurulingappa et al., 2012*), built from real MEDLINE case report sentences manually annotated by domain experts. Unlike restricted EHR datasets requiring institutional credentialing (e.g., MIMIC-III/IV, n2c2), ADE Corpus V2 is openly accessible, human-annotated (non-synthetic), and tests true causal relational extraction.

#### Data Audit & Raw Leakage Trap
The raw Hugging Face dataset provides two separate subsets:
- `Ade_corpus_v2_classification`: **23,516 rows** (`16,695` negative, `6,821` positive).
- `Ade_corpus_v2_drug_ade_relation`: **6,821 rows** containing individual `(drug, effect, indexes)` tuples.

> **Leakage Hazard Identified:** In the raw tables, any sentence containing $k$ `(drug, effect)` relations is **duplicated $k$ times** across rows (23,516 rows for only **20,896 unique texts**). Performing a naive row-level `train_test_split` leaks multi-event sentences across train and test splits, artificially inflating evaluation metrics.

#### Sanitization & Unification Pipeline
1. **1-Row-Per-Unique-Sentence Aggregation:** All 6,821 relation rows were grouped into **4,271 unique positive sentences** and merged with the **16,625 unique negative sentences**, yielding **20,896 unique sentences** (`20.44%` positive prevalence).
2. **Deterministic Span Ordering & Intra-Sentence Deduplication:** Within each sentence, `(drug, adverse_effect)` pairs were sorted by character start offset (`start_char`), removing **205 duplicate pairs** annotated multiple times in the same sentence.
3. **Cross-Table Integrity Assertions (`assert`):**
   - Texts simultaneously labeled `0` and `1`: **`0`**
   - Negative texts (`label=0`) appearing in the relations table: **`0`**
   - Positive texts (`label=1`) missing from the relations table: **`0`**
4. **Word Length & Event Cardinality Distributions:**
   - **Word count:** mean `17.8 ± 8.6` | min `1` | p50 `17` | p90 `29` | p95 `33` | p99 `44` | max `135` (includes 347 short titles/phrases with $\le 4$ words, e.g., *"Losartan-induced angioedema."*).
   - **Relations per positive sentence (4,271):** 1 relation (`2,865`), 2 relations (`943`), 3 relations (`207`), 4 relations (`123`), 5 relations (`33`), 6+ relations (`100`).

#### Frozen Stratified Splits & SHA-256 Checksums
Prior to splitting, alphanumeric normalization (`norm_key = re.sub(r"[^a-zA-Z0-9]", "", s.lower())`) removed 1 near-duplicate differing only in punctuation/casing. Stratification used a 3-bucket cardinality key (`0_neg`, `1_single`, `2_multi`) with `SEED = 42` and strict zero-intersection assertions across `norm_key` sets:

| Split | File | Samples (`n`) | SHA-256 (first 12 chars) | `0_neg` (0 ev.) | `1_single` (1 ev.) | `2_multi` (2+ ev.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `train.jsonl` | **3,000** | `46e451ae6345` | 79.6% | 14.0% | 6.4% |
| **Validation** | `val.jsonl` | **400** | `23126f0eb545` | 79.5% | 14.0% | 6.5% |
| **Test** | `test.jsonl` | **500** | `00129a10a747` | 79.6% | 14.0% | 6.4% |

---

### 5. 4-Layer Evaluation Protocol & Zero-Shot Baseline

All evaluations run deterministically (`do_sample=False`, greedy decoding, `max_new_tokens=160`, `batch_size=32`, `padding_side="left"`). The evaluator (`evaluate_ade`) measures 4 layers:

1. **Layer 1 — Schema Validity (`valid_json_pct`):** Percentage of outputs parsable by `json.loads()` that satisfy the contract (`dict` with `has_ade` and `events` as `list`). Unparsable outputs default to `has_ade=False, events=[]`.
2. **Layer 2 — Binary Sentence Detection (`binary`):** Precision, Recall, F1, and confusion matrix (`TP`, `FP`, `FN`, `TN`) on `has_ade`.
3. **Layer 3 — Relational Pair Extraction `(drug, adverse_effect)`:**
   - **Strict (`strict_pairs`):** Micro-Precision, Recall, and F1 requiring exact normalized string equality for both `drug` and `adverse_effect`.
   - **Relaxed (`relaxed_pairs`):** Micro-Precision, Recall, and F1 using 1-to-1 greedy bipartite matching allowing substring overlap (`pred in gold` or `gold in pred`) on both fields.
4. **Layer 4 — Extractive Faithfulness / Hallucination (`hallucination_ent_pct`):** Percentage of extracted entity strings (`drug` or `adverse_effect`) whose normalized span does **not** appear as a substring in the source sentence.

#### Zero-Shot Baseline Results (`val.jsonl`, $n = 400$)
Performance of the quantized base model `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4) prior to fine-tuning:

| Evaluation Layer | Precision | Recall | F1-Score | Auxiliary Metrics / Confusion Matrix |
| :--- | :---: | :---: | :---: | :--- |
| **1. Valid JSON Contract** | — | — | — | **`89.25%`** valid JSON (`10.75%` malformed) |
| **2. Binary Detection (`has_ade`)** | `0.864` | `0.232` | **`0.365`** | `TP=19` \| `FP=3` \| `FN=63` \| `TN=315` |
| **3a. Strict Pairs `(drug, effect)`** | `0.542` | `0.102` | **`0.171`** | Requires exact span boundary match |
| **3b. Relaxed Pairs `(drug, effect)`** | `0.875` | `0.164` | **`0.276`** | Allows partial span inclusion (substring match) |
| **4. Entity Hallucination Rate** | — | — | — | **`4.17%`** of extracted spans not found in source text |

##### Baseline Error Diagnosis
- **JSON Syntax Corruption:** The base model frequently injects spurious tokens mid-object (e.g., `{"drug": "propylthiouracil", forgetme not: "cutaneous vasculitis"}`) or mismatches closing delimiters (`}}]'`).
- **Severe False Negatives (63 FN out of 82 positives):** Even on explicit phrases like *"Minocycline-induced autoimmune hepatitis is usually identical to sporadic autoimmune hepatitis"* or multi-drug chemotherapy regimens (`bleomycin`, `vincristine`, `vinblastine`), the zero-shot model defaults to `{"has_ade": false, "events": []}`.

---

### 6. Training: SFT, Loss Masking & QLoRA Hyperparameters

#### Tokenization & Completion-Only Loss Masking
To prevent the model from wasting capacity predicting the `SYSTEM_PROMPT` and user input sentence, `tokenize_with_mask` explicitly masks all prompt tokens with `-100`:

```python
input_ids      = prompt_ids + target_ids
attention_mask = [1] * (len(prompt_ids) + len(target_ids))
labels         = [-100] * len(prompt_ids) + target_ids  # Cross-Entropy active ONLY on JSON + <|im_end|>
```

- **Token length distribution (`train`, $n = 3,000$):** min `126` | median `152` | max `353` tokens (zero truncation under `max_length=512`).
- **Visual masking sanity check (positive sample):** `128` prompt tokens masked (`-100`) and `47` active target tokens (`{"has_ade": true, "events": [...]}<|im_end|>`).

#### Hyperparameter Specification (Experiment #1)

| Category | Parameter | Configured Value |
| :--- | :--- | :--- |
| **Hardware & Runtime** | GPU / VRAM / Precision | NVIDIA L4 (23.7 GB VRAM) / Native `bfloat16` |
| **Quantization (`bitsandbytes`)** | `load_in_4bit` / `quant_type` | `True` / `nf4` |
| | `bnb_4bit_use_double_quant` / `compute_dtype` | `True` / `torch.bfloat16` (Base VRAM footprint: `2.06 GB`) |
| **PEFT / LoRA** | `r` (Rank) / `lora_alpha` / `lora_dropout` | `16` / `32` / `0.05` |
| | `target_modules` | `["q_proj", "k_proj", "O_proj", "gate_proj", "up_proj", "down_proj"]` |
| | Trainable Parameters | **`26,247,168`** / `3,112,185,856` (**`0.8434%`**) |
| **Optimization (`Trainer`)** | Optimizer / Learning Rate / Scheduler | `paged_adamw_8bit` / `2e-4` / `cosine` |
| | Warmup / Weight Decay | `0.05` / `0.01` |
| | Batch Size (`per_device` × `grad_accum`) | `8 × 2` (**Effective batch size = 16**) |
| | Epochs / Total Steps / Wall Time | `3` epochs / `564` steps / `37m 25s` |
| | Memory & Checkpointing | `gradient_checkpointing=True`, `eval_steps=60`, `save_steps=60` |
| | Best Checkpoint Selection | `load_best_model_at_end=True` (`metric_for_best_model="eval_loss"`) |

#### Learning Curve (Completion-Only Cross-Entropy Loss)

| Step | Approx. Epoch | Training Loss | Validation Loss | Notes |
| :---: | :---: | :---: | :---: | :--- |
| 60 | ~0.32 | `0.0383` | `0.0284` | Fast convergence on JSON schema |
| 120 | ~0.64 | `0.0265` | `0.0242` | — |
| 180 | ~0.96 | `0.0184` | `0.0233` | End of Epoch 1 |
| 240 | ~1.28 | `0.0130` | `0.0218` | — |
| **300** | **~1.60** | **`0.0144`** | **`0.0209`** | **Best Checkpoint (`checkpoint-300`)** |
| 360 | ~1.91 | `0.0131` | `0.0217` | End of Epoch 2 |
| 420 | ~2.23 | `0.0083` | `0.0237` | Mild overfitting begins on training set |
| 480 | ~2.55 | `0.0053` | `0.0227` | — |
| 540 | ~2.87 | `0.0032` | `0.0229` | — |
| 564 | 3.00 | `0.0034` | `0.0229` | Training complete (`checkpoint-300` restored) |

---

### 7. Known Limitations & Production Scope (Model Card)

#### Validated Current Scope
- Binary triage (`has_ade`) and structured relational extraction of `(drug, adverse_effect)` pairs from **single English sentences** in biomedical case report style (PubMed/MEDLINE).

#### Current Limitations & Next Steps for Production
1. **Multi-Sentence Coreference Resolution:** Because `ADE Corpus V2` operates at the isolated sentence level, anaphoric mentions where the drug was named in a prior sentence (e.g., *"...developed hypoglycemia following treatment with this agent"*) lack local drug names and are labeled negative. Production deployment requires paragraph/abstract-level context windows.
2. **Additional Clinical Modifiers:** The current schema extracts `(drug, adverse_effect)` pairs but does not capture **dosage**, **route of administration** (e.g., intrathecal vs. intravenous), **onset latency**, or **severity grade**.
3. **Terminology Normalization (*Entity Linking*):** Extracted strings are verbatim surface spans. For pharmacovigilance database aggregation, outputs should feed into an Entity Linking module mapping spans to standardized vocabularies: **MedDRA** (for adverse effects) and **RxNorm / ATC / DCB** (for drugs).
4. **Domain & Language Shift (Biomedical Literature vs. Clinical EHR):** PubMed case reports consist of edited, formal biomedical English. Real-world Electronic Health Records (EHRs)—especially in other languages such as Brazilian Portuguese—contain ambiguous clinical abbreviations, typos, shorthand, and complex negation structures requiring dedicated domain adaptation.

---

### 8. Reproducibility

#### Runtime Artifact Structure
```text
.
├── fine_tuning.ipynb               # End-to-end notebook (Audit -> Split -> Baseline -> QLoRA SFT)
├── /content/data_v1/               # Frozen stratified splits verified via SHA-256
│   ├── train.jsonl                 # n = 3,000 (sha256: 46e451ae6345)
│   ├── val.jsonl                   # n = 400   (sha256: 23126f0eb545)
│   └── test.jsonl                  # n = 500   (sha256: 00129a10a747)
└── /content/runs/exp1_qlora_r16/   # Trainer logs and PEFT adapter weights
    └── checkpoint-300/             # Best checkpoint selected by eval_loss (0.0209)
```

#### Quickstart (Google Colab / Local GPU)
1. Open [`fine_tuning.ipynb`](https://colab.research.google.com/github/masteryogo/qwen25-3b-ade-qlora/blob/main/fine_tuning.ipynb) on a `bfloat16`-capable GPU runtime (validated on **NVIDIA L4 24GB**).
2. Install dependencies:
   ```bash
   pip install -q -U torch transformers peft trl bitsandbytes accelerate datasets scikit-learn pandas matplotlib
   ```
3. Run cells sequentially. All random seeds (`SEED = 42`) and integrity checks (zero data leakage assertions and `-100` loss masking verification) run automatically.

---

<a name="português-pt-br"></a>

## Português (PT-BR)

Fine-tuning supervisionado (*Supervised Fine-Tuning* — SFT) com **QLoRA (4-bit NF4)** do modelo **`Qwen/Qwen2.5-3B-Instruct`** para detecção e extração relacional estruturada (em JSON estrito) de Eventos Adversos a Medicamentos (*Adverse Drug Events* — ADE) a partir de literatura médica (PubMed/MEDLINE).

### Sumário
1. [Visão Geral e Motivação Clínica](#1-visão-geral-e-motivação-clínica)
2. [Decisões de Arquitetura e Engenharia de ML](#2-decisões-de-arquitetura-e-engenharia-de-ml)
3. [Contrato da Tarefa (Input / Output Schema)](#3-contrato-da-tarefa-input--output-schema)
4. [Engenharia de Dados e Prevenção de Vazamento (*Data Card*)](#4-engenharia-de-dados-e-prevenção-de-vazamento-data-card)
5. [Protocolo de Avaliação em 4 Camadas e Baseline Zero-Shot](#5-protocolo-de-avaliação-em-4-camadas-e-baseline-zero-shot)
6. [Treinamento: SFT, Loss Masking e Hiperparâmetros QLoRA](#6-treinamento-sft-loss-masking-e-hiperparâmetros-qlora)
7. [Limitações Conhecidas e Escopo de Produção (*Model Card*)](#7-limitações-conhecidas-e-escopo-de-produção-model-card)
8. [Reprodutibilidade](#8-reprodutibilidade)
9. [Referências e Citação](#9-references--citation)

---

### 1. Visão Geral e Motivação Clínica

#### O Problema Real: Farmacovigilância Pós-Comercialização (*Post-Marketing Surveillance*)
Ensaios clínicos de Fase III avaliam medicamentos em poucos milhares de voluntários selecionados e por janelas de tempo restritas — frequentemente sub-representando idosos polimedicados, comorbidades raras e efeitos adversos de longa latência (ex.: *"Four years after the beginning of IFN therapy, he acutely developed moderate hyperglycemia and severe ketonuria..."*).

Quando o fármaco entra no mercado, reações adversas raras, tardias ou decorrentes de interações medicamentosas surgem primeiramente como **relatos de caso (*medical case reports*) publicados em texto livre no PubMed/MEDLINE**. Por exigência regulatória (**FDA, EMA, ANVISA**), equipes de farmacovigilância precisam executar **varredura contínua da literatura (*literature screening*)** para identificar sinais de segurança, estruturar os eventos e notificar agências reguladoras.

#### O Gargalo Operacional e o Fluxo *Human-in-the-Loop*
- **Alto volume e baixa relação sinal-ruído:** Dezenas de milhares de artigos biomédicos são indexados semanalmente, e **~80% das sentenças clínicas não descrevem um evento adverso**, mesmo quando coocorrem nomes de fármacos e patologias.
- **Papel do modelo:** Atuar como **motor de triagem e pré-extração** em uma esteira *human-in-the-loop*. O modelo não substitui a decisão clínica: ele filtra o volume irrelevante, sinaliza sentenças candidatas (`has_ade: true`) e pré-popula os pares `(drug, adverse_effect)` com trechos literais da frase para validação rápida por um farmacêutico ou médico revisor.
- **Implicação nas métricas:** Um falso positivo custa segundos de revisão humana; um falso negativo pode ocultar um sinal crítico de segurança. Por isso a arquitetura prioriza **alto Recall**, **100% de aderência ao schema JSON** e **taxa de alucinação extrativa próxima de zero**.

---

### 2. Decisões de Arquitetura e Engenharia de ML

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE DE DADOS (OFFLINE)                         │
│                                                                            │
│  ADE Corpus V2 (HF) ──► Unificação por Sentença (20.896 únicas)            │
│    ├─ classification      ├─ Ordenação por start_char & dedup (205 pares)  │
│    └─ drug_ade_relation   ├─ Normalização alfanumérica (norm_key)          │
│                           └─ Split Estratificado Congelado (0% leakage)    │
│                              (train=3.000 | val=400 | test=500)            │
└────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     SFT + QLoRA (Qwen2.5-3B-Instruct)                      │
│                                                                            │
│  Prompt (System + User) ──► Mascarado na Loss (labels = -100)              │
│  Completion (JSON + EOS) ──► Cross-Entropy ativa apenas nos tokens do JSON │
│  Quantização: 4-bit NF4 (Double Quant + bf16) | LoRA r=16, alpha=32 (0.84%)│
└────────────────────────────────────────────────────────────────────────────┘
```

#### Por que um LLM 3B com QLoRA em vez de Pipelines Clássicos ou APIs Externas?

| Abordagem | Limitação Principal em Produção Clínica | Como Este Projeto Resolve |
| :--- | :--- | :--- |
| **Pipeline Clássico de 3 Estágios** *(Classificador → NER → Relation Extraction)* | **Propagação de erro em cascata:** qualquer falha de fronteira no NER ou no classificador inicial inviabiliza a extração da relação causal. | **Extração *End-to-End* em 1 passada:** o modelo causal resolve detecção binária, extração de spans, pareamento relacional $N:M$ e formatação JSON simultaneamente. |
| **LLM Proprietário via API + Few-Shot** *(GPT-4 / Claude com prompt longo)* | **Privacidade (LGPD / HIPAA) e Custo:** dados clínicos sensíveis frequentemente não podem sair da infraestrutura interna; prompts *few-shot* longos encarecem a inferência em larga escala. | **Deploy Local / VPC Privada:** com 3B de parâmetros em 4-bit NF4 (~2.06 GB de VRAM), o modelo roda localmente em GPUs de baixo custo com prompt enxuto. |
| **Zero-Shot com Modelo Pequeno (3B)** | **Quebra de contrato e baixo Recall:** o modelo base falha na sintaxe JSON (~11% inválidos) e perde >76% dos eventos adversos (Recall binário de `0.232`). | **Critério comprimido nos pesos:** o SFT com *completion-only loss* alinha o modelo às diretrizes formais de farmacovigilância do corpus. |

---

### 3. Contrato da Tarefa (Input / Output Schema)

O modelo recebe uma sentença médica no turno do usuário e deve retornar **exclusivamente** um objeto JSON válido seguindo o schema:

```json
{
  "has_ade": true,
  "events": [
    {
      "drug": "string (exact span from sentence)",
      "adverse_effect": "string (exact span from sentence)"
    }
  ]
}
```

#### System Prompt
```text
You are a clinical pharmacovigilance extractor. Given a medical sentence, identify if it explicitly describes an adverse drug event (ADE) caused by a named drug. Return ONLY a valid JSON object with schema: {"has_ade": boolean, "events": [{"drug": string, "adverse_effect": string}]}. Copy exact spans from the sentence. If there is no ADE caused by a named drug, return {"has_ade": false, "events": []}.
```

#### Exemplos Reais do Corpus (Casos de Borda)

| Tipo de Caso | Sentença de Entrada (`text`) | Saída Esperada (`target`) |
| :--- | :--- | :--- |
| **Negativo** *(Indicação terapêutica, sem ADE)* | `"Adalimumab belongs to the group of tumour necrosis factor-alpha inhibitors and has been approved for the treatment Crohn's Disease since 2007."` | `{"has_ade": false, "events": []}` |
| **Negativo** *(Correferência sem fármaco nomeado na frase)* | `"We describe a patient in whom impressive hypoglycemia developed following treatment with this agent."` | `{"has_ade": false, "events": []}` |
| **Positivo Simples ($1:1$)** | `"While on a maximal dose of phenylephrine she developed prominent positive U waves, which disappeared with the cessation of the drug."` | `{"has_ade": true, "events": [{"drug": "phenylephrine", "adverse_effect": "positive U waves"}]}` |
| **Positivo Múltiplo ($1:N$)** | `"2-CdA typically causes a long-lasting state of immunodeficiency and the profound influence of this drug on the immune system has raised questions concerning the emergence of secondary neoplasms after its use."` | `{"has_ade": true, "events": [{"drug": "2-CdA", "adverse_effect": "immunodeficiency"}, {"drug": "2-CdA", "adverse_effect": "secondary neoplasms"}]}` |

---

### 4. Engenharia de Dados e Prevenção de Vazamento (*Data Card*)

#### Fonte e Escolha do Benchmark
O dataset utilizado é o **[ADE Corpus V2](https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2)** (*Gurulingappa et al., 2012*), composto por sentenças reais de *case reports* do MEDLINE anotadas manualmente por especialistas. Diferente de bases clínicas restritas que exigem credenciamento institucional (como MIMIC-III/IV ou n2c2), o ADE Corpus V2 é aberto, possui anotação humana padrão-ouro e exige raciocínio relacional causal.

#### Auditoria e Descoberta de Risco de *Data Leakage* no Formato Bruto
O repositório original no Hugging Face disponibiliza dois subsets separados:
- `Ade_corpus_v2_classification`: **23.516 linhas** (`16.695` negativas e `6.821` positivas).
- `Ade_corpus_v2_drug_ade_relation`: **6.821 linhas** contendo pares individuais `(drug, effect, indexes)`.

> **Armadilha de Vazamento Detectada:** No formato bruto, uma única sentença que contém $k$ relações `(drug, effect)` aparece **repetida $k$ vezes** em ambos os subsets (23.516 linhas para apenas **20.896 textos únicos**). Um `train_test_split` ingênuo sobre as linhas brutas colocaria a mesma sentença simultaneamente no treino e no teste, inflando artificialmente as métricas.

#### Pipeline de Saneamento e Unificação
1. **Agrupamento 1-linha-por-sentença:** As 6.821 linhas de relações foram agrupadas nas **4.271 sentenças positivas únicas** e mescladas às **16.625 sentenças negativas únicas**, totalizando **20.896 sentenças únicas** (`20.44%` de prevalência positiva).
2. **Ordenação determinística e deduplicação intra-sentença:** Dentro de cada frase, os pares `(drug, adverse_effect)` foram ordenados pelo índice de caractere inicial (`start_char`) na sentença, eliminando **205 pares duplicados** anotados mais de uma vez na mesma frase.
3. **Verificação cruzada de integridade (`assert`):**
   - Textos rotulados como `0` e `1` ao mesmo tempo: **`0`**
   - Textos negativos (`label=0`) presentes na tabela de relações: **`0`**
   - Textos positivos (`label=1`) ausentes na tabela de relações: **`0`**
4. **Estatísticas de comprimento (em palavras) e cardinalidade de eventos:**
   - **Comprimento em palavras:** média `17.8 ± 8.6` | mín `1` | p50 `17` | p90 `29` | p95 `33` | p99 `44` | máx `135` (inclui 347 títulos/frases curtas com $\le 4$ palavras, ex.: *"Losartan-induced angioedema."*).
   - **Cardinalidade nas frases positivas (4.271):** 1 relação (`2.865`), 2 relações (`943`), 3 relações (`207`), 4 relações (`123`), 5 relações (`33`), 6+ relações (`100`).

#### Splits Estratificados Congelados e Checksums (SHA-256)
Antes da divisão, aplicou-se deduplicação por chave alfanumérica normalizada (`norm_key = re.sub(r"[^a-zA-Z0-9]", "", s.lower())`, removendo 1 quase-duplicata adicional). A estratificação utilizou uma chave composta por 3 faixas (`0_neg`, `1_single`, `2_multi`) com `SEED = 42` e verificação formal (`assert`) de interseção zero de `norm_key` entre os conjuntos:

| Split | Arquivo | Amostras (`n`) | SHA-256 (primeiros 12 chars) | `0_neg` (0 ev.) | `1_single` (1 ev.) | `2_multi` (2+ ev.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `train.jsonl` | **3.000** | `46e451ae6345` | 79.6% | 14.0% | 6.4% |
| **Validation** | `val.jsonl` | **400** | `23126f0eb545` | 79.5% | 14.0% | 6.5% |
| **Test** | `test.jsonl` | **500** | `00129a10a747` | 79.6% | 14.0% | 6.4% |

---

### 5. Protocolo de Avaliação em 4 Camadas e Baseline Zero-Shot

Toda avaliação roda em modo determinístico (`do_sample=False`, decodificação gulosa, `max_new_tokens=160`, `batch_size=32`, `padding_side="left"`). O avaliador (`evaluate_ade`) decompõe o desempenho em 4 níveis:

1. **Camada 1 — Validade de Contrato (`valid_json_pct`):** Percentual de predições que podem ser lidas por `json.loads()` e respeitam o contrato (`dict` contendo `has_ade` e `events` como `list`). Falhas de parsing são penalizadas como predição vazia (`has_ade=False, events=[]`).
2. **Camada 2 — Classificação Binária de Sentença (`binary`):** Precision, Recall, F1 e contagens absolutas (`TP`, `FP`, `FN`, `TN`) sobre a flag `has_ade`.
3. **Camada 3 — Extração Relacional de Pares `(drug, adverse_effect)`:**
   - **Strict (`strict_pairs`):** Micro-Precision, Recall e F1 exigindo correspondência exata (`exact match` após `lower()` e normalização de espaços) de ambos os campos do par.
   - **Relaxed (`relaxed_pairs`):** Micro-Precision, Recall e F1 via pareamento bipartido guloso 1-para-1 aceitando superposição de substring (`pred in gold` ou `gold in pred`) simultaneamente no medicamento e no efeito.
4. **Camada 4 — Fidelidade Extrativa / Alucinação (`hallucination_ent_pct`):** Percentual de entidades preditas (`drug` ou `adverse_effect`) cujo span normalizado **não existe** como substring na sentença de entrada original.

#### Resultados do Baseline Zero-Shot (`val.jsonl`, $n = 400$)
Desempenho do modelo base `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4) antes do treinamento:

| Camada de Avaliação | Precision | Recall | F1-Score | Métricas Auxiliares / Matriz de Confusão |
| :--- | :---: | :---: | :---: | :--- |
| **1. Contrato JSON** | — | — | — | **`89.25%`** de JSONs válidos (`10.75%` quebrados) |
| **2. Detecção Binária (`has_ade`)** | `0.864` | `0.232` | **`0.365`** | `TP=19` \| `FP=3` \| `FN=63` \| `TN=315` |
| **3a. Pares Strict `(drug, effect)`** | `0.542` | `0.102` | **`0.171`** | Exige fronteira de span idêntica à anotação humana |
| **3b. Pares Relaxed `(drug, effect)`** | `0.875` | `0.164` | **`0.276`** | Aceita inclusão parcial de span (substring match) |
| **4. Alucinação de Entidade** | — | — | — | **`4.17%`** de spans inventados fora da sentença |

##### Análise Qualitativa de Erros do Baseline
- **Corrupção de sintaxe JSON:** O modelo base frequentemente injeta tokens espúrios no meio das chaves (ex.: `{"drug": "propylthiouracil", forgetme not: "cutaneous vasculitis"}`) ou fecha chaves incorretamente (`}}]'`).
- **Excesso de Falsos Negativos (63 FN em 82 positivos):** Mesmo em frases diretas como *"Minocycline-induced autoimmune hepatitis is usually identical to sporadic autoimmune hepatitis"* ou cenários multi-droga como quimioterapia combinada (`bleomycin`, `vincristine`, `vinblastine`), o modelo zero-shot responde `{"has_ade": false, "events": []}`.

---

### 6. Treinamento: SFT, Loss Masking e Hiperparâmetros QLoRA

#### Tokenização e *Completion-Only Loss Masking*
Para evitar que o modelo desperdice capacidade modelando o `SYSTEM_PROMPT` e o texto clínico do usuário, a função `tokenize_with_mask` constrói os tensores com mascaramento explícito:

```python
input_ids      = prompt_ids + target_ids
attention_mask = [1] * (len(prompt_ids) + len(target_ids))
labels         = [-100] * len(prompt_ids) + target_ids  # Loss ativa apenas no JSON + <|im_end|>
```

- **Distribuição de tokens por exemplo (`train`, $n = 3.000$):** mín `126` | mediana `152` | máx `353` tokens (zero truncamento com `max_length=512`).
- **Auditoria visual do masking (exemplo positivo):** `128` tokens mascarados com `-100` (prompt) e `47` tokens ativos na loss (`{"has_ade": true, "events": [...]}<|im_end|>`).

#### Especificação Completa de Hiperparâmetros (Experimento #1)

| Categoria | Parâmetro | Valor Configurado |
| :--- | :--- | :--- |
| **Hardware & Ambiente** | GPU / VRAM / Precisão | NVIDIA L4 (23.7 GB VRAM) / `bfloat16` nativo |
| **Quantização (`bitsandbytes`)** | `load_in_4bit` / `quant_type` | `True` / `nf4` |
| | `bnb_4bit_use_double_quant` / `compute_dtype` | `True` / `torch.bfloat16` (VRAM base: `2.06 GB`) |
| **PEFT / LoRA** | `r` (Rank) / `lora_alpha` / `lora_dropout` | `16` / `32` / `0.05` |
| | `target_modules` | `["q_proj", "k_proj", "O_proj", "gate_proj", "up_proj", "down_proj"]` |
| | Parâmetros Treináveis | **`26.247.168`** de `3.112.185.856` (**`0.8434%`**) |
| **Otimização (`Trainer`)** | Otimizador / Learning Rate / Scheduler | `paged_adamw_8bit` / `2e-4` / `cosine` |
| | Warmup / Weight Decay | `0.05` / `0.01` |
| | Batch Size (`per_device` × `grad_accum`) | `8 × 2` (**Batch efetivo = 16**) |
| | Épocas / Steps Totais / Tempo de Treino | `3` épocas / `564` steps / `37m 25s` |
| | Memória & Checkpointing | `gradient_checkpointing=True`, `eval_steps=60`, `save_steps=60` |
| | Seleção de Modelo | `load_best_model_at_end=True` (`metric_for_best_model="eval_loss"`) |

#### Curva de Aprendizado (Cross-Entropy Loss apenas na resposta JSON)

| Step | Época Aprox. | Training Loss | Validation Loss | Observação |
| :---: | :---: | :---: | :---: | :--- |
| 60 | ~0.32 | `0.0383` | `0.0284` | Rápida adaptação ao formato JSON |
| 120 | ~0.64 | `0.0265` | `0.0242` | — |
| 180 | ~0.96 | `0.0184` | `0.0233` | Fim da 1ª época |
| 240 | ~1.28 | `0.0130` | `0.0218` | — |
| **300** | **~1.60** | **`0.0144`** | **`0.0209`** | **Melhor Checkpoint (`checkpoint-300`)** |
| 360 | ~1.91 | `0.0131` | `0.0217` | Fim da 2ª época |
| 420 | ~2.23 | `0.0083` | `0.0237` | Início de sobreajuste leve no treino |
| 480 | ~2.55 | `0.0053` | `0.0227` | — |
| 540 | ~2.87 | `0.0032` | `0.0229` | — |
| 564 | 3.00 | `0.0034` | `0.0229` | Término do treino (restaura `checkpoint-300`) |

---

### 7. Limitações Conhecidas e Escopo de Produção (*Model Card*)

#### Escopo Atual Validado
- Triagem binária (`has_ade`) e extração estruturada de pares `(drug, adverse_effect)` em **sentenças individuais em inglês** extraídas de relatos de caso biomédicos (estilo PubMed/MEDLINE).

#### Limitações e Próximos Passos para Produção (*Out-of-Scope* Atual)
1. **Resolução de Correferência Multi-Sentença:** Como o `ADE Corpus V2` opera no nível de sentença isolada, frases anafóricas em que o medicamento foi mencionado em períodos anteriores (ex.: *"...developed hypoglycemia following treatment with this agent"*) não possuem o nome do fármaco no contexto local e são rotuladas como negativas. Em produção, requer expansão para janela de parágrafo/resumo.
2. **Atributos Clínicos Adicionais:** O schema atual foca no par `(drug, adverse_effect)` e não extrai modificadores como **dosagem**, **via de administração** (ex.: intratecal vs. intravenosa), **cronologia/latência** ou **grau de severidade**.
3. **Normalização Terminológica (*Entity Linking*):** O modelo realiza extração fiel de superfície (*exact span copy*). Para agregação analítica em sistemas de farmacovigilância, a saída deve ser acoplada a um módulo de *Entity Linking* para vocabulários padronizados: **MedDRA** (eventos adversos) e **RxNorm / ATC / DCB** (medicamentos).
4. **Transferência de Domínio e Idioma (Literatura vs. Prontuário Eletrônico):** Artigos do PubMed apresentam inglês biomédico formal e editado. Textos clínicos de prontuários hospitalares reais (especialmente em português brasileiro) contêm abreviações locais ambíguas, ausência de pontuação, erros ortográficos e estruturas complexas de negação/hipótese diagnóstica, demandando *domain adaptation* específica.

---

### 8. Reprodutibilidade

#### Estrutura Gerada em Runtime
```text
.
├── fine_tuning.ipynb               # Notebook completo (Auditoria -> Split -> Baseline -> QLoRA SFT)
├── /content/data_v1/               # Splits estratificados gerados e verificados via SHA-256
│   ├── train.jsonl                 # n = 3.000 (sha256: 46e451ae6345)
│   ├── val.jsonl                   # n = 400   (sha256: 23126f0eb545)
│   └── test.jsonl                  # n = 500   (sha256: 00129a10a747)
└── /content/runs/exp1_qlora_r16/   # Artefatos do Trainer e adaptadores PEFT
    └── checkpoint-300/             # Melhor checkpoint selecionado por eval_loss (0.0209)
```

#### Executando no Google Colab / Ambiente Local
1. Abra o [`fine_tuning.ipynb`](https://colab.research.google.com/github/masteryogo/qwen25-3b-ade-qlora/blob/main/fine_tuning.ipynb) em uma instância com GPU compatível com `bfloat16` (validado em **NVIDIA L4 24GB**).
2. Instale os pacotes necessários:
   ```bash
   pip install -q -U torch transformers peft trl bitsandbytes accelerate datasets scikit-learn pandas matplotlib
   ```
3. Execute as células em ordem sequencial. Todas as sementes aleatórias (`SEED = 42`) e verificações de integridade (`assert` de ausência de *data leakage* e de alinhamento da máscara de loss `-100`) são executadas automaticamente.

---

<a name="9-references--citation"></a>

## 9. References & Citation / Referências e Citação

- **Dataset (ADE Corpus V2):**
  > Gurulingappa, H., Rajput, A. M., Roberts, A., Fluck, J., Hofmann-Apitius, M., & Toldo, L. (2012). *Development of a benchmark corpus to support the automatic extraction of drug-related adverse effects from medical case reports*. **Journal of Biomedical Informatics**, 45(5), 885–892. [https://doi.org/10.1016/j.jbi.2012.04.008](https://doi.org/10.1016/j.jbi.2012.04.008)
- **QLoRA:**
  > Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. **Advances in Neural Information Processing Systems (NeurIPS)**, 36.
- **Base Model / Modelo Base:** [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- **Dataset on Hugging Face Hub:** [`ade-benchmark-corpus/ade_corpus_v2`](https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2)
