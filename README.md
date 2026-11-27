# `qwen25-3b-ade-qlora`

Fine-tuning supervisionado com **QLoRA** (4-bit NF4 + adaptadores LoRA) do **Qwen2.5-3B-Instruct** para extração estruturada em JSON de **Adverse Drug Events (ADE)** e relações `(drug, adverse_effect)` em textos clínicos/biomédicos usando o **ADE Corpus V2**.

## Visão Geral do Pipeline

O notebook [`fine_tuning.ipynb`](./fine_tuning.ipynb) estrutura o fluxo de ponta a ponta em etapas auditáveis:

1. **Auditoria e unificação dos dados:** Carrega os subsets `Ade_corpus_v2_classification` e `Ade_corpus_v2_drug_ade_relation` do dataset `ade-benchmark-corpus/ade_corpus_v2`, verifica integridade entre as tabelas, consolida duplicatas/pares repetidos por sentença única e ordena relações pela posição de ocorrência no texto (`start_char`).
2. **Split estratificado sem vazamento:** Deduplica por chave normalizada (`norm_key`), estratifica por buckets de eventos (`0_neg`, `1_single`, `2_multi`) com `seed=42` e congela os splits em JSONL com verificação de interseção zero e checksum SHA-256.
3. **Avaliação baseline (zero/few-shot prompt sem fine-tuning):** Executa inferência determinística (`do_sample=False`) com o modelo base quantizado em 4-bit NF4 e avalia em múltiplas camadas (validade JSON, detecção binária, pares `strict` e `relaxed`, e taxa de alucinação de entidades).
4. **SFT com Loss Masking explícito:** Aplica o chat template do modelo e mascara os tokens do prompt com `-100` nos `labels`, garantindo que o cálculo de cross-entropy ocorra apenas sobre o JSON alvo (`target`) + token de fim (`<|im_end|>`).
5. **Treinamento QLoRA e análise de perda:** Anexa adaptadores LoRA (`r=16, lora_alpha=32, lora_dropout=0.05`) sobre projeções de atenção e MLP (`q_proj`, `k_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) e acompanha as curvas de `train_loss` e `eval_loss`.

## Dataset e Splits (`data_v1`)

A partir do **ADE Corpus V2** (`20.896` sentenças únicas unificadas, prevalência de `20,44%` com `has_ade=True` e `205` pares `(drug, effect)` duplicados removidos dentro da mesma frase), os splits congelados seguem a distribuição:

| Split | Exemplos (`n`) | `0_neg` (%) | `1_single` (%) | `2_multi` (%) | SHA-256 (12 chars) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train` | 3.000 | 79,6% | 14,0% | 6,4% | `46e451ae6345` |
| `val` | 400 | 79,5% | 14,0% | 6,5% | `23126f0eb545` |
| `test` | 500 | 79,6% | 14,0% | 6,4% | `00129a10a747` |

### Schema de Saída Esperado

```json
{
  "has_ade": true,
  "events": [
    {
      "drug": "string",
      "adverse_effect": "string"
    }
  ]
}
