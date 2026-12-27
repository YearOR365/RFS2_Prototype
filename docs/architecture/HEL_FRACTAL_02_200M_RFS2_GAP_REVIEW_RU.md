# HEL Fractal 0.2 200M — RFS2 architectural gap review

**Status: experimental draft only. Do not start training from this branch.**

This review compares the current HEL Fractal 0.2 200M proposal with the canonical RFS2 architecture documents:
- docs/architecture/RFS2_ARCHITECTURE_MEMORY_RU.md
- docs/architecture/RFS2_FAMILY_COMPUTATION_GRAPH_RU.md
- docs/roadmap/RFS2_FRACTAL_WEIGHTS_COMPUTE_TRACK_RU.md
- docs/architecture/HEL_FRACTAL_LEARNING_ENGINE_RU.md

## 1. What the current 200M branch actually does

The current branch defines a multi-field, balanced binary context tree and directly trainable matrix tensors:
- shared context operators;
- scale-specific operator matrices;
- a full matrix residual for every context-tree node;
- field-interference tensors;
- binary byte leaves and recursive byte prototypes.

The exact parameter count is 200,059,935. The count is arithmetically consistent with the declared tensor shapes.

This does not by itself establish that the model is a faithful RFS2-native fractal architecture.

## 2. RFS2 integration gap

The current model writes tensors into the existing .rfs2 Archive with RFS2Writer. It adds a representation_graph JSON object under model metadata. The existing .rfs2 schema still represents tensor descriptors and their physical chunks; the standard writer/reader do not resolve or execute the nested model graph.

The branch does not implement:
- a .rfsrf recursive family graph for the model's parameter domains;
- typed source identity for DOMAIN_REF (object, version, tensor, region, dtype, layout and digest);
- an executable TRANSFORM node contract;
- exact or controlled-loss residual semantics;
- a dependency-validated region resolver/decoder;
- native operators that execute directly on compact DOMAIN_REF / residual representations;
- the RFS2 model Family/Compute Graph binding from typed tensor_ref data to a registered model_executor.

Consequently, a DOMAIN_REF string in the metadata is currently descriptive, not an actual resolved RFS2 graph dependency. The branch must not claim native RFS2 fractal weight storage or native compute.

## 3. Fractal self-similarity gap

The current model has 187,269,120 address-specific matrix parameters out of 200,059,935 total parameters, approximately 93.61%.

Those are independently trainable full matrix corrections, not compact references to a shared source domain with a transform and bounded residual. This makes most of the capacity node-specific. It is a recursively arranged tree model with a shared component, but its dominant parameter representation does not yet embody the intended RFS2 self-similar domain-to-range reuse.

The fixed count of 30 parallel fields is also a design choice introduced by this prototype; it has not been derived from an RFS2 structural law or supported by measurement.

## 4. Correct design direction before another 200M implementation

A revised design must be driven by the existing RFS2 F0–F2 contracts, rather than treating graph-shaped parameter lists as equivalent to RFS2.

The next architecture specification should distinguish:

1. HEL execution graph — the mathematical recursive computation performed by the model.
2. RFS2 data graph — typed, addressable parameter domains, recursive partitions, source references, transforms and residuals.
3. Archive representation — physical .rfs2 or .rfsrf storage and codecs. These are not interchangeable.
4. Runtime/backend — bounded dependency resolution, decoding, and eventually CPU/GPU operators over compact representations.

The trainable architecture should favour:
- shared recursive operator domains referenced at multiple scales and nodes;
- explicit transforms mapping source-domain coordinates into target-domain coordinates;
- compact exact or controlled-loss residuals, with a stated error/reconstruction contract;
- a small structured node-specific correction rather than an independent full dense matrix at every node;
- a measured, learnable or otherwise justified field/branch structure rather than an arbitrary fixed field count;
- recursive node/topology identity that is stable independently of physical file offsets.

Parameter count should be obtained from the amount of unique trainable source domains and residual degrees of freedom—not by allocating a full new dense matrix to each tree node merely to reach 200M.

## 5. Required sequence

Before any new 200M training run:
1. Complete a source-to-design map for the implemented RFS2 Archive, .rfsrf Family Graph, .rfsrec codec and Family/Compute Graph.
2. Specify the exact HEL recursive compute node and parameter-domain schema.
3. Define DOMAIN_REF, TRANSFORM, and residual dependencies with stable object/version/tensor/region identity and DAG constraints.
4. Estimate actual unique parameter count and memory/compute cost from that representation.
5. Only then implement a new 200M model and its matching loader/runtime.

## 6. Decision

The existing 200M branch is retained as a research draft for historical comparison, not as the next official HEL architecture. Its code must not be used for training or presented as a completed RFS2-native fractal model. The earlier HEL Fractal 0.1 checkpoint and source remain unchanged.

No tests, training, imports or benchmarks were run as part of this static source review.
