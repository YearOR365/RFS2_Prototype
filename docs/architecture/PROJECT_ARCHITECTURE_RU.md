# RFS2 — архитектура проекта и карта реализации

**Дата аудита:** 2026-12-20  
**Проверяемая ветка:** `main`  
**HEAD до структурной правки:** `bcc9396473f58bc7c75bbc868db60e752a12a8a5d08557ac11c425a292033e00`  
**Статус:** фактическая архитектурная карта + целевая схема; не сертификат production readiness.

## 1. Определение и границы

**RFS2 — Recursive Fractal Storage 2** — архитектура рекурсивного фрактального представления, хранения, сжатия, адресации, связывания, выборочного восстановления и использования данных ИИ.

HEL — зонтичное имя модельного проекта, не синоним RFS2. Историческая HEL application line включала Executor на базе Ministral 3B; HEL Fractal Learning Engine 0.1 была отдельной tokenizer-free рекурсивной модельной гипотезой. На актуальном main пакет `hel/` содержит её первую каноническую text-only реализацию, перенесённую из проверенной feature lineage. Это исследовательская модель, не Ministral, не Instruct и не production-ready.

## 2. Архитектурная схема

```text
                 APPLICATION / SERVING
         HEL Executor | Future Executors | Request API
                              |
              GENERATION / SERVING CONTROL
      Candidate -> Validate -> Publish -> Pin -> Retire
                              |
                     EXECUTOR INTERFACE
       Model adapter | Tensor mapping | KV/LoRA policy
                              |
                        RFS2 RUNTIME
       Reader | Selective decode | Delta apply | Cache
                              |
                      FAMILY GRAPH LAYER
        Shared Base | XOR Delta | REF | FULL | SPLIT
                              |
                       ARCHIVE / CODECS
        .rfs2 container | .rfsrf graph | .rfsrec codec
                              |
                     STORAGE / INTEGRITY
       File I/O | Safetensors | SHA-256 | CPU / CUDA
```

Это логические слои, а не требование одного физического файла или одного codec. Разным доменам данных могут потребоваться разные physical layouts и adapters при общих identity, reference, addressing, integrity и restore contracts.

## 3. Реальная карта текущих модулей

| Слой | Текущие файлы | Ответственность и статус |
|---|---|---|
| Archive | `rfs2/format.py`, `writer.py`, `reader.py` | Формат, запись и чтение single-model archive. |
| Codec | `rfs2/codecs.py`, `w16_recursive_codec.py` | Базовые codecs и recursive matrix experiment. |
| Family Graph | `rfs2/family.py`, `recursive_family.py` | Shared data, version graph, recursive tree/delta structures; границы builder/N-version нужно сверять с тестами. |
| Pattern Discovery | `rfs2/fractal_discovery.py` | Read-only F2 analyzer; reuses existing RFSRF1 partition, W16 `_best_leaf`, Family `_xor_block` and Safetensors region path. Static prototype; no archive writes or runtime acceptance. |
| Tensor adapter | `rfs2/safetensors_adapter.py` | Адаптация model tensor storage. |
| Reader / Runtime | `rfs2/runtime.py`, `reader.py`, `w15_*`, `w16_*` | Selective read, delta apply, transfer, GPU-resident и integrity workstreams. |
| CUDA integrity | `rfs2/cuda/sha256_chunks.cpp`, `sha256_chunks.cu` | CUDA SHA-256 chunk component; acceptance относится только к точному commit/config. |
| W16.10 | `experiments/w16_10_runtime_hardening/` | Fault probes, transaction/lease/coordinator prototypes, E1/E2/E3 bridges, tests, source pins, runners. |
| HEL INT4/CUDA | `experiments/hel_int4_cuda_sm75/` | HEL-specific packed INT4 operator, C++/CUDA extension, tests and benchmarks; historical Ministral application lineage. |
| HEL Fractal Text 0.1 | `hel/fractal_text.py`, `experiments/HEL_FRACTAL_01_*.py` | Shared recursive byte composer, scale and node residuals, multi-scale continuation, FractalGraphFlow and RFS2 model checkpoint; original fixed-context prototype. |
| Evidence | `outputs/` | Saved measurements, traces, source audits, validation logs. |
| CI | `.github/workflows/` | Targeted workflow definitions, не полноценная общая CI matrix. |

## 4. Форматы и точность терминов

- **RFS2** — имя архитектуры *Recursive Fractal Storage 2*.
- **`.rfs2`** — single-model/archive container.
- **`.rfsrec`** — отдельный экспериментальный recursive matrix codec.
- **`.rfsrf`** — **RFS Recursive Family Graph**, экспериментальный family graph format.
- **LOSSLESS** — точное обратимое восстановление.
- **Semantic / controlled-loss** — контролируемая потеря; точное восстановление возможно только при наличии original, sufficient residual или точной ссылки.

«Фрактальность» обозначает рекурсивный самоподобный принцип; математическая фрактальная размерность не заявляется без формализации.

## 5. HEL как Executor

Документированный целевой путь HEL:

```text
Ministral 3B INT4 .rfs2 archive + separate SFT LoRA artifact
           -> INT4 loader / RFS2MistralRuntime
           -> RFS2MistralModel / forward / attention / KV-cache
           -> RFS2TextGenerator
           -> optional fused INT4 CUDA backend
```

Зафиксированные экспериментальные параметры: groupwise symmetric INT4, group size 128; 98 quantized projections и 31 lossless tensor; LoRA хранится отдельным artifact. Fused Tile8/SM75 имеет узкую eligibility и fallback; Tile16 остаётся benchmark candidate.

**Граница исторической Ministral integration:** HEL CUDA extension и experiment scripts остаются отдельной application lineage; новый `hel/` пакет реализует HEL Fractal 0.1 и не делает отсутствующие `core/mistral/int4_quantizer.py` и `core/mistral/int4_runtime.py` доступными. Старый Ministral path требует отдельной clean-checkout проверки.

## 6. Целевой контракт RFS2 Runtime ↔ HEL ↔ Serving

1. Family Runtime строит private candidate Target нужной версии.
2. HEL adapter проверяет model config, tensor names/shapes/dtypes/layout, INT4 packing/scales и совместимость LoRA с base version.
3. Integrity, schema и parity/quality gates завершаются до публикации.
4. Serving Catalog публикует Generation атомарно с CAS/epoch/fencing.
5. Каждый запрос pin-ится на одну Generation; KV-cache и stream state request-scoped.
6. Старый Generation остаётся доступным, пока не завершатся все leases.
7. Retirement, crash recovery и multi-process convergence проверяются отдельно от process-local прототипов.

Порядок: сначала LOSSLESS baseline и точная проверка; затем отдельный явный INT4 representation profile. Нельзя применять произвольный XOR к packed INT4 без representation-specific contract.

## 7. Пять доменов RFS2

| Домен | Фактическая зрелость |
|---|---|
| Model weights/checkpoints | Основной реализованный W15/W16 домен: Archive, Family, Reader/Runtime, delta/GPU paths. Production готовность определяется конкретным stage acceptance. |
| Inputs/tokens | Исследовательский план; общего Token Store нет. Exact restore требует tokenizer identity/version и точных token IDs/bytes. |
| Hierarchical context | Исследовательский план. Summaries не заменяют source; нужны source offsets/provenance. |
| KV-cache/compute states | HEL имеет model-local cache, но общего RFS2 cache/reuse layer нет. Reuse требует полной semantic compatibility: model, layers/heads, dtype, positions/RoPE, masks, prefix, adapters и др. |
| Operations on compact representation | Долгосрочная цель. On-demand selective decode не равен native operations over compressed representation. |

## 8. Что отделить до production

- Versioned schemas/contracts для archive, family graph и codec metadata.
- Отдельные API для Archive, FamilyGraph, Reader/Runtime и Executor.
- General N-version Family Builder, graph validation и selective restore.
- Executor API с модельно-специфичными adapters.
- Generation Catalog: CAS/fencing, leases, recovery, multi-process convergence.
- INT4/LoRA compatibility policy.
- Reproducible dependency/build/install manifest и clean-checkout examples.
- Единый корневой test suite; сейчас тесты распределены по experiment dirs.
- CI matrix для CPU/unit/integration/CUDA с явными состояниями PASS/FAIL/SKIPPED/NOT RUN.

## 9. Целевая структура кода (план, не текущее дерево)

Не перемещать существующие модули до фиксации import/API contracts и migration tests.

```text
rfs2/
  archive/       # format, writer, reader, manifests
  codecs/        # lossless and domain codecs
  family/        # graph model, builder, validation, deltas
  runtime/       # selective read, apply, cache, lifecycle
  adapters/      # safetensors, future token/context adapters
  executors/     # Executor API and shared contracts
  backends/      # CPU/CUDA ops and dispatch
hel/
  adapter/       # Ministral tensor mapping and compatibility
  runtime/       # model execution and generation
  kernels/       # HEL-specific fused INT4 CUDA ops
serving/
  catalog/       # Generation identity and atomic publication
  leases/        # request pinning and retirement
tests/
  unit/
  integration/
  cuda/
experiments/
outputs/
archives/
docs/
```

## 10. Проверка качества на момент аудита

- В исходном дереве `main` было 245 tracked files.
- В `.github/workflows/` определено шесть workflow.
- Для аудированного HEAD `bcc9396473f58bc7c75bbc868db60e752a12a8a5d08557ac11c425a292033e00` GitHub API не вернул workflow runs и combined status checks. Это отсутствие CI-результата, не PASS.
- В tree не обнаружены root `tests/`, `pyproject.toml` или единый build/test manifest.
- В рамках этой операции не запускались Python unit tests, MSVC/NVCC build или CUDA tests. Git-tree reorganization не заменяет локальную сборку и аппаратную валидацию.

## 11. Следующий технический порядок

1. Зафиксировать воспроизводимую package/build/test основу для существующего RFS2 core.
2. Формализовать Archive/Family/Reader API и acceptance matrix.
3. Завершить N-version Family Graph и независимую проверку восстановления.
4. Утвердить Executor contract и вынести HEL из внешне-зависимого experiment в clean-checkout package.
5. Принять LOSSLESS RFS2→HEL integration; затем INT4/LoRA profiles.
6. Доказать process-local Generation lifecycle, затем отдельно multi-process serving/recovery.
7. После этого расширять систему на token/context/KV domains и native compressed operations.

См. [Research Vision](RFS2_RESEARCH_VISION_AND_ROADMAP_RU.md) и [Master Roadmap](../roadmap/RFS2_MASTER_ROADMAP_RU.md).


## 12. HEL Fractal Text — канонический mainline baseline

На main перенесён исходный HEL Fractal Learning Engine 0.1 из feature commit `bc811c720456...` в пакет `hel/`. Это прямое продолжение byte-level non-Transformer гипотезы из технического журнала §2 и архитектурной сверки §33, не продолжение Instruct/Transformer.

- UTF-8 byte → восемь упорядоченных бинарных листьев.
- Единый shared ordered composer на bit-tree и context-tree.
- Scale residuals и node-local residuals внутренних узлов.
- Рекурсивные byte prototypes и similarity readout без отдельного dense LM head.
- Multi-scale byte continuation loss и FractalGraphFlow без Adam/AdamW.
- RFS2 v2.0 checkpoint содержит параметры, compute graph manifest, train state, dataset provenance и RNG state.

Ограничение этой канонической первой версии: context_bytes пока power-of-two и width ограничен исходным диапазоном 16–512. Динамический рост topology, multimodal pathways и semantic memory пока не приняты. См. [HEL Fractal Text Core](HEL_FRACTAL_TEXT_CORE_RU.md). 
