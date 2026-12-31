# HEL Semantic Memory Core v1

**Статус:** начальный versioned data contract, добавленный в main. Не считать полноценной когнитивной памятью или доказательством semantic reasoning.

## Граница ответственности

HEL Semantic Memory — логический граф знаний. Он хранит Episode, Concept, Evidence и typed Relation с контекстом, provenance и mutation history. RFS2 остаётся контейнером и проверяет физическую целостность payload; он не интерпретирует значения concept или relation.

Текущая сериализация — canonical JSON bytes внутри одного стандартного RFS2 tensor `hel.semantic.graph.json` типа U8. Это HEL-level payload в `.rfs2`, не изменение RFS2 format 2.0, не новый `.rfsrf` и не typed columnar graph из отдельной ветки DG/RFS2-native.

## Объекты

- **Evidence** — immutable source identity: source_id, SHA-256 всего source, byte_count, точный byte span, language и observed_at. `verify_evidence_source` проверяет digest/длину и возвращает точный фрагмент исходных байтов.
- **SurfaceForm** — наблюдаемая форма с language tag и ссылками на Evidence. Форма не равна понятию.
- **Concept** — устойчивый адресуемый смысловой идентификатор, kind, lifecycle, evidence refs и ноль или больше SurfaceForms. Несколько языковых форм принадлежат одному Concept только через явное создание этой связи и собственные Evidence refs; автоматического merge по сходству нет.
- **Episode** — конкретное наблюдение/событие: evidence, время, task, focus concepts, participant roles, discourse context, constraints и prior episode refs.
- **Relation** — typed predicate между двумя Concepts, evidence refs, confidence, optional episode/time interval и polarity `supports` или `contradicts`. Противоречия не сливаются в одно ребро.
- **SemanticGraph** — immutable snapshot с graph_id, revision, parent_revision, records и mutation_log.
- **MutationCandidate / MutationApproval** — candidate указывает base_revision; approval фиксирует actor, decision time, validation-report hash и validation-dataset hash. Accepted candidate создаёт новую ревизию, предыдущий snapshot остаётся воспроизводимым.

## Контракт commit

`commit_candidate`:
1. проверяет, что candidate создан для текущей revision;
2. проверяет уникальность identity и все Evidence/Concept/Episode/Relation references;
3. требует явную approval attestation и hashes внешнего validation report/dataset;
4. добавляет только новые записи; существующие записи не переписывает;
5. создаёт contiguous revision и MutationRecord; при ошибке исходный graph неизменен.

Это структурная и provenance-проверка. В v1 ещё нет независимого Critic или semantic-quality evaluator; caller не должен выдавать переданную approval attestation за автоматически проверенное понимание. Никакой код из graph payload не исполняется.

## Запуск тестов

```bash
python -m compileall -q hel experiments
python -m pytest -q experiments/tests
```

## Что сознательно не реализовано

- MDL-driven Concept birth и reuse acceptance на независимых эпизодах;
- split/merge с redirects и семантической проверкой сохранения смысла;
- полноценный semantic retrieval/ranking и context resolver; реализованы только exact SurfaceForm lookup и source-backed inspection;
- learned/calibrated uncertainty, semantic ambiguity resolution и contradiction resolution; реализован только консервативный deterministic abstention gate;
- independent Critic, mutation quarantine и rollback controller;
- lifecycle transitions, retention, leases и safe garbage collection;
- полноценная интеграция cognitive graph с Fractal Text executor и training objectives;
- native typed/columnar RFS2 graph backend и parity/migration из DG_04 SQLite.

Cross-context regression fixtures и read-only independent-corpus evaluator реализованы; см. §47 технического журнала. Реальная оценка на новом human-labelled corpus ещё не выполнена. Следующий шаг — сверить source inventory с training/validation, затем получить per-language and ambiguity-class precision/abstention metrics. Controlled split/merge proposals остаются отложенными до анализа этих ошибок. Source Evidence остаётся неизменным при любом будущем forgetting/GC.


## Ambiguity and contradiction fixtures

The semantic tests intentionally allow two Concepts to share the same observed `bank/en` SurfaceForm when their Evidence differs. They do not auto-merge those Concepts. The graph also retains `supports` and `contradicts` Relation records for the same subject/predicate/object without collapsing either one. This is only faithful storage of competing observations; a context resolver, calibrated uncertainty policy and independent contradiction evaluator remain future work.


## Read-only SurfaceForm candidate lookup

`lookup_surface_candidates(graph, form, language, context_episode_id=None)` performs NFC + casefold exact lexical matching and returns every candidate with its Concept ID, lifecycle, matching SurfaceForms and Evidence IDs. If an Episode is provided, its declared focus concepts and participant roles are returned as a separate `contextual_concept_ids` hint. The context never filters the candidate list or upgrades it to a resolved truth. Status is `not_found`, `unique` or `ambiguous`; contextual status reports whether an Episode supplied an explicit candidate hint. This is a deterministic lookup primitive, not a learned resolver, semantic similarity search or reasoning step.



## Source-backed candidate inspection и conservative abstention

`inspect_surface_candidates(graph, lookup, source_bytes_by_id=None)` проверяет, что lookup соответствует текущему graph. При наличии полных source bytes сверяются source byte count и SHA-256 до извлечения точного byte span. Если bytes не переданы, evidence получает статус `source_unavailable`; фрагмент не выдаётся за проверенный.

Для context Episode показываются его Evidence и только непосредственные Relations, привязанные к этому Episode и касающиеся candidate. Транзитивного обхода или удаления конкурирующих candidates нет.

`evaluate_surface_ambiguity(inspection)` возвращает `abstain` при отсутствии кандидатов, нескольких lexical candidates, непроверенном Evidence или конфликтующих supports/contradicts. Единственный полностью проверенный lexical candidate получает `review_required`, но API всегда оставляет `selected_concept_id=null`. Это детерминированная политика отказа/передачи на внешний review, не learned resolver и не semantic reasoning.

CPU acceptance для реализации в PR #4: run `53035224757` — completed/success; full `experiments/tests` suite и compileall прошли. Изменение находится в PR branch до merge.


## Explicit cross-Episode inspection

inspect_surface_candidates(..., related_context_episode_ids=()) accepts only explicitly selected Episode IDs. It does not follow previous_episode_ids or traverse the graph. The original candidate set remains intact; only direct Relations attached to the selected Episodes and touching each candidate are inspected. Contradictory polarities for the same subject/predicate/object across those selected Episodes produce abstain. Source byte-count and SHA-256 verification remain mandatory before an excerpt is returned.

## Independent labelled abstention evaluation

hel/semantic_evaluation.py and experiments/HEL_SEMANTIC_MEMORY_EVALUATE.py provide a read-only evaluation path for a human-labelled HEL-SEMANTIC-EVAL-CORPUS manifest with split=independent_test. Reports include graph/manifest/cases SHA-256, exact candidate-set metrics, decision accuracy, abstention precision/recall/F1 and per-case reasons. The CLI has bounded source input, rejects symlinks/path traversal and refuses to overwrite inputs or the RFS2 graph snapshot.

CPU run 53037789481 on main commit 80af7ed8 passed compileall and all **34 tests**. This is synthetic CPU acceptance only. No real external corpus was evaluated; independent_test is a manifest declaration and source-disjointness must be independently checked. The evaluator does not resolve Concepts or train a Critic.
