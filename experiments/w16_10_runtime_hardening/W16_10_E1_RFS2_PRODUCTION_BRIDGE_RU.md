# W16.10-E1 — RFS2 production bridge (first correctness slice)

**Branch:** \`rfs2/w16-10-e1-rfs2-production-bridge\`  
**Status:** implementation and tests added; local Windows/CUDA execution is the next validation gate. Do not mark production-ready yet.

## What this slice connects

This stage connects the existing W16.10-E Torch/Generation adapter to the real RFS Recursive Family archive reader and the pinned W16.5 adaptive delta apply implementation.

The branch contains the exact RFS2 Python source files needed by the W16.5 import chain. Their SHA-256 values are recorded in `w16_10_e1_source_pins.json` and the companion `w16_10_e1_hardening_source_inventory_20270101.json`. This pin refresh supersedes the December 2026 source snapshot while preserving its identifier in `supersedes_snapshot`. The bridge still refuses to build a Target if any required production file is missing or differs from its recorded SHA-256.

Runtime path:

1. Pin the active Base generation with \`build_target_generation()\`.
2. Create a private Target \`torch.nn.Module\` using \`copy.deepcopy\` by default (or an explicit model factory).
3. Verify schema, device, parameter and buffer storage isolation before applying anything.
4. Open the actual \`.rfsrf\` archive with \`RFSRecursiveFamilyReader\`; the archive footer is verified on open.
5. Validate Base/Target version labels and exact parameter names, shapes, dtype, contiguity and byte counts.
6. Call production \`rfs2.w16_5_adaptive_delta_runtime._apply_recursive_version_to_model\` on the private Target only. W16.5 checks resident Base hashes, decodes and authenticates the required graph leaves, reconstructs the Target, verifies Target tensor SHA-256, and commits each verified parameter to the private module.
7. Verify every Target parameter against the manifest; by default, run \`reader.verify_all()\` over every tensor in every archive version.
8. Re-check that Base parameter/buffer identities, data pointers, storage identities and PyTorch version counters have not changed.
9. CAS-publish the Target through the existing ServingGenerationRuntime only after all checks pass. Each Target artifact receives a distinct Executor instance and its own cache factory reference.

If archive opening, source-pin validation, Base hash validation, delta decoding, Target hash validation, model schema validation, or publication verification fails, the active Base generation remains in service.

## API

\`\`\`python
from w16_10_e1_rfs2_production_bridge import build_rfs2_target_generation
from w16_10_torch_executor_integration import TorchExecutorKernel

result = build_rfs2_target_generation(
    runtime,
    "artifacts/model_family.rfsrf",
    base_version="base",
    target_version="target",
    executor_factory=lambda model, version: TorchExecutorKernel(
        lambda live_model, cache, input_ids: live_model(input_ids),
        label=version,
    ),
)
print(result.to_dict())
\`\`\`

The supplied \`executor_factory(target_model, target_version)\` must return a new callable executor. The optional \`private_model_factory(base_model)\` must return a same-class, same-device model whose Tensor backing storage is independent while containing the Base weights. The default is \`copy.deepcopy\`.

## Validation included

- Source bundle SHA-256 pin check.
- Real \`RFSRecursiveFamilyWriter\` creates a small two-version \`.rfsrf\` test archive.
- Real \`RFSRecursiveFamilyReader\` opens and verifies the archive.
- Real W16.5 decoder/apply reconstructs a new PyTorch model from the Base parameters plus graph Delta.
- CPU integration checks that Target is published, actual forward output matches the Target reference, and Base parameters are unchanged.
- Wrong resident Base hash must reject publication and keep Base serving.
- Corrupt archive footer must reject publication and keep Base serving.
- CUDA integration test runs the same real archive/Reader/W16.5 apply against a CUDA-resident tiny model; it is skipped on machines without CUDA.

## Explicit scope boundaries

- This is a **W16.5 correctness bridge**, not the full W16.5–W16.9 GPU-optimized pipeline. W16.6 pinned transfer, W16.7 tiled GPU XOR, W16.8 GPU-resident apply, and W16.9 GPU chunk-hash overlay are not selected by this bridge yet. They remain subsequent acceleration/integrity work after the real Reader-to-Target path is stable.
- W15.12 source is included as an import dependency but its \`parameter.copy_()\` transition has not been patched. The new bridge does not call that in-place Target transition.
- No Pythia-1.4B or production serving workload has been run here. The tests use a tiny real PyTorch module and a real RFSRF archive.
- The default private copy stays on the Base model's device. On a 4-GB GPU, a full second copy of a large model may not fit. OOM must abort the build; it must not fall back to mutating Base. An offload / low-VRAM builder policy is a later engineering task.
- The existing Reader's compound file seek/read and mutable cache are not made generally thread-safe here. This bridge uses one Reader from the calling thread; W16.5 reads encoded payloads in that thread and passes immutable byte strings to decode workers.
- The existing W16.10 runtime is process-local and does not provide multi-process atomic serving visibility.

## Run on Windows

Use the branch runner:
\`experiments/w16_10_runtime_hardening/RUN_W16_10_E1_RFS2_PRODUCTION_BRIDGE.bat\`

It writes the full test output and a JSON summary under \`experiments/w16_10_runtime_hardening/reports\`. It checks source pins before running tests and pauses on completion or failure.

## Exit criteria for this slice

1. CI compile/import checks pass.
2. Real archive CPU tests pass with no failures.
3. Windows local run confirms the same result.
4. CUDA archive-to-private-Target test executes on GTX 1650 (not skipped) and passes.

Only after these criteria should W16.10-E1 be marked validated. The next phase can route the private builder through W16.6–W16.9, with separate evidence for actual GPU XOR and hashing behavior.


The native RFS2 disk-index implementation is included in the 23-file fail-closed E1 source inventory.