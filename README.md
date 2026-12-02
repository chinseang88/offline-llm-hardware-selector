# Offline LLM Hardware Selector

Evidence-backed sizing tables and tools for running LLMs **offline** on GPUs, CPUs and unified-memory boxes.

* `data/models.csv` – 194 open-weight LLMs and domain models (params, active params, layers, KV heads, head dim, context, licence, HF repo)
* `data/gpus.csv` – 101 accelerators, including 7 explicitly marked Crescent Island (CRI) pre-release planning rows
* `data/cpus.csv` – 56 CPUs / SoCs, including 15 explicitly marked Nova Lake (NVL) pre-release planning rows
* `data/reference_models.csv` – 75 public reference-catalog models with tier, rank, parameter scale, architecture, licence, release, model-card and GGUF links
* `data/voice_models.csv`, `data/quant.csv` – ASR/VAD/diarization checkpoints and quantization bits-per-weight
* `data/libraries.csv`, `data/arch_support.csv`, `data/task_rules.csv` – 15 inference runtimes with bandwidth efficiency per hardware class, which runtime loads which model architecture, and the minimum safe quantization per task
* `data/compute.csv` – compute estimates (TFLOPS) for all 101 GPUs and 56 CPUs, used only for time to first token. 94 released GPUs and 41 released CPUs carry the workbook's planning estimate (no vendor source). The 22 pre-release rows carry a figure derived from their published columns instead: bandwidth × the median TFLOPS per GB/s of the same vendor's accelerators, or cores × the median TFLOPS per core of the same CPU class. Everything is logged as `DERIVED/ESTIMATE`.
* `data/evidence.csv` – 2,760 checks: every published parameter with its source URL, quoted source value and status

Every row carries a `Source URL` and an `Evidence status` ("7 verified / 0 corrected / 0 estimate-or-unsourced"). Sources are Hugging Face metadata/configs/model cards, Intel ARK, AMD and NVIDIA product pages, whitepapers and datasheets, Apple tech specs, llama.cpp, and the PCI-SIG / SATA-IO / USB-IF / JEDEC / OCP specifications. Nothing is copied from third-party spec aggregators.

## Browser comparison page

Open the live selector at **https://chinseang88.github.io/offline-llm-hardware-selector/**.

- **Model → Hardware:** exact catalog dropdowns for model/vendor/type, quantization, context/users, target speed, runtime, primary application, KV precision, prompt/answer lengths, CPU offload, host CPU/RAM, GPU quantity/VRAM, host power and PCIe width. Intel-only rebuilds the CPU and GPU dropdowns, results, Database and product-evidence views.
- **Hardware → Models:** independently select CPU and installed RAM, GPU and physical VRAM, GPU quantity, runtime, application, KV precision, offload, headroom and bandwidth utilization, then list models that fit. Intel mode includes 15 Nova Lake planning CPUs and 7 Crescent Island planning GPUs, labelled with pending public-source verification.
- **Multi-LLM:** configure Stage 1 VAD, Stage 2 diarization, Stage 3 speech recognition and Stage 4 (one LLM) on one accelerator. Every stage has its own runtime and its own KV cache precision (the LLM's cache is sized from its geometry; a voice stage's activation reserve is taken as its FP16 size and scales with the bits chosen, a planning assumption). Stage 5 shows how many complete sets of Stage 1 to 4 run concurrently, each set with its own copy of every model, limited by memory or bandwidth; each stage's bandwidth is divided by its runtime's bandwidth efficiency on the accelerator.
- **Time to first token:** every tab reports it as prompt tokens ÷ prefill tok/s + 1 ÷ decode tok/s, with prefill tok/s = 0.35 × TFLOPS × 1000 ÷ (2 × active params in billions), after users, card count, CPU offload and (on Multi-LLM) the number of busy sets. Every GPU and CPU row has a compute figure, so every row that fits has a first-token time; rows whose figure is derived from published columns are marked “derived compute”. The Database, Evidence and Know more tabs show the result for the current Model → Hardware selection with the numbers behind it. Know more → Time to first token lists the formula step by step, where each input comes from, and a worked example for the current selection; “How this is calculated” next to a first-token result opens it.
- **Database / Evidence:** search, inspect, sort every column, filter, and download the public model/reference-model/GPU/CPU/runtime/task-rule and source-check tables.
- **Know more:** model 360 details explain parameter scale, architecture, context, current memory fit, release/lineage, tier/rank, publisher card, GGUF repository, licence source, and individual fact citations. Internal benchmark results are not published without a public source and complete machine/runtime/workload provenance.
- **Output sorting:** sort every result column; sorting direction toggles by clicking the column header. GPU selections synchronize across model-led, hardware-led and mixed catalog controls.
- **Excel parity:** each result shows the page vs Excel decode estimate, and the Method view summarizes aggregate 8K/32K memory/throughput deltas from the same workbook formulas. A comparison with another external site requires that site's URL.
- **Light and dark themes:** the header button cycles light, dark and match-system. The choice is remembered in the browser.

The static app lives in `docs/`: `index.html`, `styles.css` (colour tokens with a light and a dark palette), `formulas.js` (all sizing maths, shared with the checks), `theme.js`, `pipeline.js`, `app.js` and `selftest.js`. Rebuild its dataset after changing any CSV:

```bash
python scripts/build_web_data.py
```

With access to the authenticated Client Edge AI reference export, `scripts/import_reference_catalog.py` imports 75 public model rows and 300 public source checks. It also preserves every structured reference record locally under ignored `out/reference_private/` and builds an ignored `docs/private_reference.json`; the local Database view then exposes private leaderboard, timing, runtime, KV, drafter, platform, source-lineage, docs, findings and issue tables. Private/redacted measurements never enter Git or GitHub Pages.

With access to the workbook, `python scripts/export_compute_estimates.py <workbook.xlsx>` refreshes `data/compute.csv` from its Power sheet. The workbook estimates for pre-release planning rows are written only to the ignored `docs/private_compute.json`, which the page loads when it is present locally; the published file carries the derived figure for those rows. After adding or changing a GPU or CPU row, `python scripts/export_compute_estimates.py --derive` redoes the derived rows without the workbook.

## Command-line selector

```bash
pip install -r requirements.txt

# Which hardware runs Qwen3 32B at Q4_K_M, 8K context, 1 user?
python scripts/selector.py "Qwen3 32B"

# Only Intel accelerators, 2 cards allowed, 32K context, 4 users, Q8
python scripts/selector.py "Llama 3.3 70B" --vendor Intel --max-cards 2 --context 32768 --users 4 --quant Q8_0

# What fits on a given card / CPU?
python scripts/selector.py --hw "Arc Pro B60"
python scripts/selector.py --hw "Ryzen AI Max+ 395" --quant Q5_K_M

# JSON for programs / agents
python scripts/selector.py "gpt-oss-120b" --json

# Another runtime, FP16 KV cache and a task's minimum safe quantization
python scripts/selector.py "Qwen3 32B" --runtime vLLM --kv-bits 16 --task Coding
```

Output shows the memory breakdown (weights + KV cache + runtime), the accelerators and CPU platforms that fit, an estimated decode tok/s per user, and the evidence status of each row. The CLI and the web app use the same formulas (`scripts/formulas.py` mirrors `docs/formulas.js`); they are listed in [skills/offline-llm-hardware-selector/references/conventions.md](skills/offline-llm-hardware-selector/references/conventions.md). They are **planning estimates**, not benchmarks.

## Re-verifying everything

```bash
python scripts/reverify_all.py            # data, cross-references, page wiring, themes, formulas (offline)
python scripts/reverify_all.py --online   # also Hugging Face repos, source links and newer releases
```

One run checks the data tables, every cross-reference between them, that `docs/data.json` matches the CSVs, that each page control is wired to a script, that both colour palettes are complete and readable, the formulas against hand-computed cases and cached workbook values, and that `scripts/formulas.py` and `docs/formulas.js` return the same numbers for the whole catalog (needs Node.js). It exits non-zero on any failure, lists items to review, and writes the summary shown on the site to `docs/verification.json`.

Open the site with `?selftest=1` to exercise every page and control in the light and the dark theme in your own browser; results appear at the bottom of the page.

## Re-verifying the data against its sources

```bash
python scripts/verify_models.py            # Hugging Face API + config.json/params.json + model card
python scripts/verify_gpus.py  "RTX 5090"  # Intel ARK / AMD / NVIDIA / Apple pages (+ NVIDIA whitepapers)
python scripts/verify_cpus.py              # Intel ARK / AMD / Jetson / Raspberry Pi / Rockchip
python scripts/verify_misc.py              # voice models, quant bits, storage-interface ceilings
```

Each writes `out/<table>_evidence.csv|json` with one record per (row, parameter): sheet value, source value/quote, status, source type, URL, note. Responses are cached in `out/cache/`. Status legend and column conventions (hybrid-model layer counting, MLA KV representation, unified-memory usable share, etc.) are in `references/conventions.md`; URL patterns and known pitfalls per vendor are in `references/sources.md`.

## Using it as an agent skill

`skills/offline-llm-hardware-selector/SKILL.md` packages the workflows for VS Code Copilot / Claude Code style agents: copy that folder into your skills directory (e.g. `~/.copilot/skills/` or `.claude/skills/`) and the agent will use the CSVs + scripts to answer sizing questions with citations, refresh evidence, or add new models/hardware with sources.

## Excel workbook

`excel/Offline_LLM_Hardware_Selector_public.xlsx` is the public Excel edition of the selector. Its sheets *Model to Hardware*, *Hardware to Models* and *Multi-LLM* use live Excel formulas (the ones in `scripts/formulas.py`) over the same tables as the site: memory fit, decode tok/s, time to first token and, on Multi-LLM, the concurrent sets of Stage 1 to 4 with a runtime and KV cache setting per stage. Change the yellow cells; the other sheets are the published data tables. It leaves out CPU offload, per-device memory overrides and the Intel-only switch.

```bash
python scripts/build_public_workbook.py                 # rebuild it from data/*.csv after changing a table
pwsh scripts/excel/finalize_public_workbook.ps1         # Windows + Excel: store calculated values, strip personal information
```

The build reads nothing but `data/*.csv`, refuses to write a file that carries a marker of non-public material, and `scripts/reverify_all.py` fails when the workbook no longer matches the tables.

The tables originate from an internal Excel planner (`Offline_LLM_Hardware_Selector_v28.xlsx`). That file is **not** included and must not be committed: it carries non-public source notes and compute figures for pre-release hardware. `scripts/export_public_data.py` exports the CSVs from it; the other scripts in `scripts/excel/` write corrections, cell notes, colour fills and an *Evidence* sheet back into the open planner via Excel COM (Windows only).

## Scope and limitations

* Private document IDs, internal pricing and NDA source notes are excluded. Nova Lake and Crescent Island planning rows are included only because they were explicitly requested and are labelled **Pre-release planning / public source pending**; verify against a future public Intel source before commitment. PTL/RZL and other private rows remain excluded.
* Prices are deliberately not tracked.
* Some legacy vendor pages are retired or JavaScript-only (older GeForce, Qualcomm); those rows are marked amber (`SOURCE UNAVAILABLE` / `NOT ON PAGE`) rather than filled from secondary sites.
* Token-rate estimates use a memory-bandwidth model with one efficiency factor per runtime and hardware class; real throughput depends on runtime version, kernels, batch size and thermals.

## Contributing

Add a row to the relevant CSV with a primary source URL, run the matching `verify_*.py` with a name filter, fix anything that is not `VERIFIED`, and append the new records to `data/evidence.csv`. Then run `python scripts/build_web_data.py` and `python scripts/reverify_all.py`. Please do not submit values without a vendor or Hugging Face source.

## License

All rights reserved. See [LICENSE](LICENSE). Spec data remain © their respective vendors; quoted for interoperability/planning purposes.
