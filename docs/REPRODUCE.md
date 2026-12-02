# Reproduce SPARE

The supported precision and pinned settings are in [paper_v3.json](../configs/paper_v3.json). This guide uses operator-level tests, short model integration checks and releasable benchmark procedures. The [validation report](VALIDATION.md) identifies which of these were actually run.

## Download and verify the checkpoints

The exact snapshots can be downloaded with the Hugging Face Hub CLI. Each command prints a local snapshot path. The model and calibration commands accept paths to these local snapshots. Use the terms of each source repository when acquiring weights and data.

```bash
OLMO_DIR=$(hf download allenai/Olmo-Hybrid-7B --revision 4f1cc566f9fdf3ce68da2ab6a788a83d89896dcf --include '*.json' '*.safetensors' '*.model' '*.txt')
GRANITE_DIR=$(hf download ibm-granite/granite-4.0-h-small-base --revision 4b4faa80c56f74d6fbd8ff305646aa32dd53d600 --include '*.json' '*.safetensors' '*.model' '*.txt')
spare verify-checkpoint olmo --checkpoint "$OLMO_DIR"
spare verify-checkpoint granite --checkpoint "$GRANITE_DIR"
```

The explicit verification command streams and hashes all listed model shards and metadata. Routine loading checks the metadata hashes and trusts the weights already verified in your snapshot. Use one CUDA device for OLMo and four for Granite. Granite loads ten consecutive layers per GPU in visible-device order, without CPU offload or weight quantization. A bounded test fits on one or four A6000 48 GB GPUs respectively, with approximately 22–23 GiB of free VRAM per GPU before loading. Larger batches and longer contexts require additional workspace. Use a clear memory reserve and confirm UUID mappings with `nvidia-smi`.

## Calibration

Acquire the WikiText-103 raw training split independently. Supply the first Arrow IPC stream shard with a text column. Check its SHA-256 against the [paper configuration](../configs/paper_v3.json) if reproducing the same cached corpus. This code takes the first eligible distinct documents and freezes their initial 512 native token IDs. Use the train split only.

```bash
python -m pip install pyarrow==24.0.0
spare freeze-calibration olmo --checkpoint "$OLMO_DIR" --train-arrow "$WIKITEXT_TRAIN_ARROW" --output outputs/olmo_train.jsonl
spare freeze-calibration granite --checkpoint "$GRANITE_DIR" --train-arrow "$WIKITEXT_TRAIN_ARROW" --output outputs/granite_train.jsonl

CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare calibrate olmo --checkpoint "$OLMO_DIR" --inputs outputs/olmo_train.jsonl --output outputs/olmo_state.pt
CUDA_VISIBLE_DEVICES="$GRANITE_GPUS" spare calibrate granite --checkpoint "$GRANITE_DIR" --inputs outputs/granite_train.jsonl --output outputs/granite_state.pt
```

The default run uses 256 windows and three checkpoints per window. Use `--windows 1` only for a smoke test. Each calibration artifact contains the ordered eigenvectors, spectrum and generated ranks. To reproduce a different mean rank, supply `--mean-rank`, or supply a compatible integer rank map via the inference CLI. `--basis-sha256` checks the actual file. The paper configuration records historical basis and rank hashes for authorized holders to verify. Freshly computed eigenvectors and BF16 trajectories can differ by math library or backend. Compare identities and ranks explicitly. Exact paper basis files and original held-out membership lists require separate artifact approval.

## Correctness checks

```bash
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p 'test_core.py' -v
CUDA_VISIBLE_DEVICES="$OLMO_GPU" python -m unittest discover -s tests -p 'test_cuda.py' -v
CUDA_VISIBLE_DEVICES="$OLMO_GPU" python tests/model_smoke.py olmo --checkpoint "$OLMO_DIR" --basis "$OLMO_STATE_PCA" --ranks "$OLMO_RANK_MAP" --graph
CUDA_VISIBLE_DEVICES="$GRANITE_GPUS" python tests/model_smoke.py granite --checkpoint "$GRANITE_DIR" --basis "$GRANITE_STATE_PCA" --ranks "$GRANITE_RANK_MAP" --graph
```

An embedded rank map in a newly calibrated artifact can be exported as a JSON two-dimensional integer array from its `ranks` field using `torch.load(path, weights_only=True, map_location="cpu")`. The full-rank identity control in the smoke script reconstructs Dense dimensions for one short request. The user-facing compact modes allocate only the configured persistent recurrent coefficients.

## Representative quality evaluation

### RULER

Check out the upstream generator at the pinned commit. Install the upstream generator's prerequisites in the evaluation environment. For the selected tasks, the runner needs NumPy, PyYAML, NLTK and its punkt resources, tqdm, and wonderwords. The paper workspace used NLTK 3.9.2, NumPy 2.2.6 and wonderwords 2.2.0. Follow the pinned upstream data instructions for Paul Graham essays and SQuAD v2 assets. Preserve their hashes if comparing with a frozen population.

```bash
git clone https://github.com/NVIDIA/RULER.git external/RULER
git -C external/RULER checkout db43f92ff634bbce1c33d1fb15858aec4bba509a
python -m pip install numpy==2.2.6 PyYAML nltk==3.9.2 tqdm wonderwords==2.2.0
python -m nltk.downloader punkt punkt_tab
spare freeze-ruler --checkpoint "$OLMO_DIR" --upstream external/RULER \
  --task niah_multikey_1 --context 4096 --output outputs/ruler_4k.jsonl

CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare evaluate olmo --checkpoint "$OLMO_DIR" \
  --kind ruler --task niah_multikey_1 --upstream external/RULER \
  --inputs outputs/ruler_4k.jsonl --output outputs/ruler_4k_dense

CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare evaluate olmo --checkpoint "$OLMO_DIR" \
  --kind ruler --task niah_multikey_1 --upstream external/RULER --mode heterogeneous \
  --basis "$OLMO_STATE_PCA" --ranks "$OLMO_RANK_MAP" \
  --inputs outputs/ruler_4k.jsonl --output outputs/ruler_4k_h24
```

For SPARE-U, pass `--mode uniform`, the same basis and a separate output directory. Supply the same frozen inputs for all methods. Repeat over the six tasks and four budgets in the paper configuration. The budget includes generation reserve. The adapter executes the pinned upstream postprocessor and scorer. Recall tasks can award per-reference partial credit. QA awards credit for any reference alias contained in the answer. These are substring-based official scores. Outputs are saved atomically per example with a run manifest. Use one process per output directory and rerun the same command to resume.

### Contains Accuracy and synthetic retrieval

Use [source pins and hashes](../configs/contains_sources.json) to acquire the six BASED/JRT datasets. The `freeze-contains` command uses the pinned upstream answer-centered context crop and prompting functions. It then freezes the last 2,048 input tokens. A supplied cohort JSON lists source row indices. To make a method-level reproduction without an approved paper cohort, use the eligible validation rows and label that evaluation population. In particular, the exact held-out SQuAD membership and Granite BF16 batch peers are separate release artifacts. Evaluation here uses batch one. Avoid combining alternate cohorts or numerical backends as exact comparisons.

```bash
git clone https://github.com/HazyResearch/prefix-linear-attention.git external/based
git -C external/based checkout 7490f22bda3e38dc057bcbaffe6bdb09b4d475e6
spare freeze-contains olmo --checkpoint "$OLMO_DIR" --upstream external/based \
  --task squad_completion --parquet "$SQUAD_PARQUET" \
  --dataset-revision d152c14c2d7d8d5114db4cb1306eee547bdbb5a7 \
  --source-sha256 a97003a58c17f401670ef1f86991a4b64da56ed13096425423d36641370d0248 \
  --output outputs/squad_olmo.jsonl
CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare evaluate olmo --checkpoint "$OLMO_DIR" \
  --kind contains --task squad_completion --upstream external/based \
  --inputs outputs/squad_olmo.jsonl --output outputs/squad_dense

spare freeze-associations olmo --olmo "$OLMO_DIR" --granite "$GRANITE_DIR" \
  --output outputs/olmo_associations.jsonl
CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare evaluate olmo --checkpoint "$OLMO_DIR" \
  --kind retrieval --inputs outputs/olmo_associations.jsonl --output outputs/assoc_dense
```

Use greedy generation, the original Contains function and a cap of 48 tokens for downstream QA. Generation ends on EOS or newline. The context construction uses answers to locate relevant source spans. This protocol measures completion with that context construction. It differs from conventional QA EM/F1 and full-document retrieval. The association benchmark compares four single-token candidate logits, with 256 prompts per depth at N=64/128. NLL evaluation accepts a frozen JSONL containing `id`, `input_ids` and optional `scored_start` (default 64). It reports token-weighted next-token NLL. Repeat with the model-specific basis and rank options to compare paired populations.

## Full-model decoding timing

Set UUID-based visibility and confirm exclusive access to the selected GPUs for this procedure. The sampler rejects observed CUDA process contention. Timing holds input token IDs fixed across methods. Granite routing can still differ because compression can change hidden activations. The output records measured repetitions, allocated and reserved memory, state-only bytes per request and median decode tokens/s. Prefill and decode are timed separately.

```bash
CUDA_VISIBLE_DEVICES="$OLMO_GPU" spare benchmark olmo --checkpoint "$OLMO_DIR" \
  --batch 8 --prefix 128 --steps 64 --repeats 3 --graph --output outputs/olmo_b8_dense.json
CUDA_VISIBLE_DEVICES="$GRANITE_GPUS" spare benchmark granite --checkpoint "$GRANITE_DIR" \
  --mode uniform --basis "$GRANITE_STATE_PCA" \
  --batch 8 --prefix 128 --steps 64 --repeats 3 --graph --output outputs/granite_b8_u32.json
```

Run Dense and compressed methods at each batch on the same hardware. Record OOMs separately. Use the largest observed median for each method to calculate peak decode speedup. Report matched-batch speedup separately. The package omits the private batch-capacity scheduler and paper A100 timing harness. Its fixed-batch driver provides a comparable workload, with its own cache management and runtime overhead. The historical results are a separate reference.
