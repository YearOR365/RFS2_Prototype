# F7 — deterministic bounded global graph planning

API: `plan_fractal_graph(discovery_report, config, baseline_bytes_by_target=None,
read_frequency_by_target=None)`.

The planner treats standalone LEAF as a mandatory fallback for every target in
the discovery candidate set. It filters candidates by exactness by default;
controlled-loss edges require both an APPROVED source candidate and an
explicit relative-L2 threshold. Such edges are marked not encoder-compatible
with exact RFSRF2.

A bounded beam searches target blocks in deterministic rolling windows. The
objective may include archive bytes, decode work, working memory, read
amplification, graph depth and source fanout. Source depth and fanout are
carried between windows, and hard limits can reject edges. Candidate order and
tie-breaking are deterministic.

This is not a mathematically global optimum: beam width and window length bound
the search; targets without candidates stay implicit LEAF-only; input costs
come from F2 metadata estimates rather than a runtime benchmark. The planner is
analysis-only and does not alter the current RFSRF2 encoder's greedy choice.
