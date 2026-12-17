# Regression ownership

Keep broad numerical cases separate from expensive full-consumer parity. Shared
filesystem scaffolding lives in `common/mod.rs`; `common/file.rs` owns its
test-only file envelope and format selection. Sparse nodes use fensor's production
codec, covered directly by `sparse_codec`; unit tests reuse the same file support.
Special codec/error/independent-adapter fixtures remain local to their contracts.

| Contract | Primary coverage |
|---|---|
| Public downstream composition, geometric mutation, logical-block access, copy/sync/reload | `handoff` (f32 dense/sparse sources, explicitly dense expression); no transaction-readiness claim |
| Logical u64 geometry, inline rank spilling, overflow, large-coordinate persistence | `geometry`; request/mapping/storage-run unit bounds |
| Matrix transpose/diagonal dtype and consumer parity, output transforms, huge selected reads, corruption, cache pressure, cancellation and write constraints | `matrix_unary`; matrix unit request counters; diagonal doctests |
| Matrix shapes, dtypes, operand layouts and backend agreement | `matmul` numerical parity matrix, block streams |
| Matrix point/sparse/copy/sync/reload parity | Every dtype/layout pair on `(2,3,2)`; f32 dense/dense and sparse/sparse on `(33,129,35)`; all large pairs retain boundary point checks |
| Reduction numerical lengths, operations, axes and keepdims | `reduce` parameterized block/terminal parity |
| Reduction full consumer/persistence parity | Sum at length 7 and axis 1 of `[2,3,4]` with both keepdims values for every dtype/layout; sum at length 4097 for f32 dense/sparse; all operators retain numerical and terminal assertions |
| Matrix transforms, batches, nesting, exceptional values and exact bounds | Dedicated `matmul` cases, retained independently |
| Sparse slice dtype semantics and persistence | `slice_reductions` small f32/f64/u8 fixtures |
| Multi-node sparse index topology across axes/capacities/shapes | `slice_reductions::indexed_topology` (f32) |
| Block-ID scan continuation and bounded lookahead | Tensor unit `occupied_block_scan_resumes_after_a_bounded_batch` |
| Matrix, diagonal, and Fourier sparse consumer delegation | `sparse_consumers`: transformed outputs, cross-batch selections, zeros, nonfinite values, empty sparse storage |
| Sparse output order, duplicates, final zeros, NaN and lengths | Expression unit `sparse_output_*` |
| Request/affine/irregular planning bounds and block grouping | Request, storage-read, matrix and tensor unit cases; mapping compact-run/reference parity and view owned-consumption counters |
| Compact block ranges, exact payload lengths, region tails, high-rank scratch reuse | Storage geometry traversal tests; sparse replacement lock/validation precedence fixture; Collection stored-length and materialization-handoff fixtures |
| Ordinary implicit zeros, dense-equivalent statistics, explicit dense conversion and bounded groups | `dense_sparse_rows`; `sparse_semantics`; reduction zero-gap integration/unit cases |
| Canonical sparse zeros through reads, dense conversion, and indexed reductions | Reduction unit `sparse_zeros_are_canonical_in_reads_and_reductions` |
| Corruption, boolean decision boundaries, cache pressure, cancellation and live reads | Native `tensor::physical_tests` and `tensor::dtype_storage`; dedicated copy cases |
| Reshape/slice, repeated flips, gather/flip, slice/broadcast, and no implicit result storage | `storage_runs` (streams versus point reads across sparse axes and block capacities) |
| Recursive operand order, first-error propagation, and final-argument ownership | Mapping unit `recursive_transforms_stop_at_first_error_and_move_the_final_argument` |
| Transform input rejection and ordered scans for unindexed mappings | Public access, storage-source, and slice-reduction integration cases. View unit tests cover live mapped reads. |
| Sparse axis bounds on creation and reload | `foundations::public_create_rejects_invalid_sparse_axis_hint`, `storage_codec::reload_rejects_out_of_bounds_sparse_axis` |
| Shared preferred/ordered walker: precedence, errors and single invocation | Expression units `request_providers_delegate_once_in_order_and_propagate_errors`, `ordered_providers_visit_operands_left_to_right` |
| Tiled propagation, reduction boundaries and transformed current-shape coverage | Matrix `coordinate_traversal_propagates_and_preserves_coverage` |
| Full-shape linear batches and invalid shapes | Request unit `linear_batches_preserve_boundaries_and_validate_shape`; reduction tests retain boolean error boundaries |
| Request-to-update parity, affine allocation bounds, owned source consumption and release | View unit `update_planning_matches_coordinates_without_affine_expansion`, `update_stream_evaluates_once_and_owns_its_source` |
| Bulk block publication counts, compact tails, duplicate writes, NaN, and missing-block mutation rejection | `tensor::physical_tests::bulk_mutation` |
| Sequential copy backpressure, drop/error cancellation | `copy_pipeline` with a held filesystem block guard |
| Sequential batch backpressure and ordered delivery | Expression unit `sequential_batches_are_ordered_and_cancelled_by_drop` for borrowed and owned handles |
| Request pairing, backpressure, independent consumers and cancellation | Expression unit `sequential_consumption_preserves_pairs_and_backpressure` |
| Unboxed constructor futures retain generic Send guarantees, defer cloning/inspection until polling, and perform no source evaluation | `traits::tests::constructor_futures_are_send_and_defer_work_until_polled` |
| Dynamic expression depth on normal worker stacks, wide-expression numerical completion, shared operands, sparse values, failed transforms, cancellation/error and unpolled-drop source release | `expression_depth` isolated subprocesses in default and complex suites; also run the target in release |
| Wide sparse candidate merging, high-rank compact request retention, duplicates, empty requests, EOF/error/cancellation cleanup | Expression traversal `wide_sparse_candidates_retain_compact_requests_and_release_sources`, `ready_sparse_candidates_can_be_cancelled_and_errors_release_sources` |
| Pending-frame poison and cleanup during unwinding | Expression driver unit `poisoned_driver_rejects_polling_and_releases_pending_work`; permit-specific tests removed with aggregate admission |
| Ready expression cancellation and peer-task progress | `expression_depth` ready-cancel subprocess case; expression traversal cancellation test |
| Shared owned/borrowed block consumption, transformed values and nonfinite values | `storage_source::owned_and_borrowed_consumers_preserve_geometry_zeros_and_nonfinite_values` |
| Owned source release after errors | Expression unit `owned_stream_error_releases_pending_evaluation_on_drop` |
| Request-order errors and evaluation cleanup | Expression unit `sequential_errors_stop_before_later_evaluation` |
| Numeric terminal input delays, wrapping and aggregate accuracy | Expression unit `numeric_terminals_preserve_values_across_input_delays` |
| Fixture directory uniqueness and scoped cleanup | `foundations::temporary_directory_names_are_unique_across_threads`, `fixture_directories_are_removed_on_completion_and_unwind` |
| Public type restrictions and no adapter Clone requirement | Doctests |
| Composition and coordinate-stream consumption example | Crate-level compile-checked doctest in `src/lib.rs` |

Do not replace topology/scan tests with dtype permutations, or structural
assertions with timing thresholds. Ignored benchmarks share fixtures but are not
ordinary regression tests. [BENCHMARKS.md](../BENCHMARKS.md#measurement-and-reproduction)
describes the shared workloads, two entrypoints, smoke instructions and record schema. Smoke runs are not performance evidence.

Routine checks use `cargo test`; benchmark harnesses compile only with the
`benchmarks` feature. See [CONTRIBUTING.md](../CONTRIBUTING.md) for targeted
checks and [BENCHMARKS.md](../BENCHMARKS.md) for opt-in smoke/profile runs.

## Concrete dtype coverage

- The `tensor::sparse_lifecycle_tests` module in the Tensor test directory owns same-key zero writes, persisted block geometry,
  compact region tails, shared leaf nodes, interrupted publication, and capacity/axis
  allocation. `tensor::dtype_storage` checks geometric and bulk zero writes for every
  supported dtype. Existing storage/planner tests retain logical block grouping coverage
  with explicitly persisted layouts.
  Its `tiny_blocks_share_nodes_and_preserve_numeric_values` fixture also checks
  NaN and infinity, signed-zero replacement within a nonzero block, complex
  component identity, and reopening after replacement.

- `fourier` owns complex conjugate transpose, independent forward/inverse Fourier
  expectations, propagated round-trip bounds, consumer parity, sparse values,
  output transforms, corruption and axis-limit rejection. Fourier unit tests own
  complete-group packing and duplicate scatter.

- `tensor::dtype_storage`: all concrete dtypes in dense/sparse storage, spill/reload,
  base writes, zero lifecycle, copy persistence, malformed blocks, and typed
  metadata mismatch, concrete tensor/view/schema classes, typed metadata shape,
  and complex feature gating. `number_type` owns abstract-class rejection and
  computed-output classes.
- `integer_types`: every integer width's operation families, axis/terminal
  reductions, matrix consumers, wrapping boundaries, and signed negative powers.
- `all_casts`: every enabled source/destination pair against backend buffers and
  the number-general scalar pipeline, reusing one source per dtype/layout.
  Literal conversion fixtures independently check fensor point and block reads.
- `complex_types`: complex operation families, component projections, signed zeros,
  branch cuts, exceptional predicates and concurrent/cancelled
  consumption across batch boundaries. Existing float suites retain their accuracy
  and exceptional-value ownership. Public doctests own capability restrictions.

The `handoff` smoke test reuses public APIs only. Broader transform coverage stays
with `access_matrix` and mapping tests; independent codecs with `storage_codec`;
sparse lifecycle and corruption with `tensor::dtype_storage` and tensor unit tests;
bounded requests and execution with the structural suites listed above.

- `mapping::traversal_tests` covers mapped request order, duplicates, empty requests,
  prevalidation, early errors, reusable scratch beyond inline rank capacity, and
  singleton-axis identity preservation for indexed request planning.

## Test consolidation policy

- Elementwise numerical matrices retain every operation, dtype, operand-layout,
  and scalar case through ordered block comparisons. Full point/sparse/copy/sync/
  reopen checks use representable pointwise operations and conditional selection.
  Densifying scalar operations instead require structured rejection and explicit
  dense-conversion checks. Dedicated sparse, exceptional
  value, cache-pressure, cancellation, and persistence regressions remain separate.
- `common::Directory` owns temporary storage for default-cache, custom-cache, and
  independent-codec fixtures. `common::fixture` owns native stream construction and
  consumer assertions. Helpers return the directory guard alongside each tensor;
  numerical setup uses construction while mutation tests retain explicit writes.
  `common::numbers::same` owns exact values, NaN classification, and signed zeros.
  Tolerance-based numerical assertions remain operation-specific. Predicate tests
  use the same consumer assertions while retaining their truth tables and densification errors.
- `math_trig` compares every abs/trig operation, float dtype, and layout with the
  backend through ordered blocks, including nonfinite values and signed zeros.
  Sine supplies shared point/sparse/copy/sync/reopen parity per dtype/layout;
  the separate composed-chain case retains values, transform, and drop coverage.
- `access_matrix` parameterizes dense/sparse slice, transpose, chained transpose/
  slice, squeeze, and unsqueeze while retaining original geometry, sparse axes,
  capacities, and values. Dense reload and sparse index-update reload stay distinct.
  Its sparse slice/permutation and squeeze/unsqueeze cases complement `storage_runs`.
  Coverage is representative: some longer chains are dense-only, and stream/point
  comparisons share coordinate mapping rather than providing an independent oracle.
  Supported transform composition does not imply indexed sparse traversal support.
- `tensor::dtype_storage::f64_storage` includes PI/E values and full schema checks
  after reopening; it subsumes the former standalone f64 roundtrip smoke test.

## Native storage ownership

| Contract | Primary coverage |
|---|---|
| Absent-zero, insertion, replacement, deletion, reinsertion, block presence and stable logical addressing | `sparse_point_mutation_lifecycle`; shared-node, edge and interrupted-publication fixtures remain separate |
| Every dtype/layout, borrowed non-Unpin input, schema/type checks, original mutation/reopen, transformed copy/reopen and malformed payloads | `tensor::dtype_storage`; full block comparisons, exhaustive sparse point/entry checks, dense point probes at special values, every block boundary and the modified final element |
| Dense trailing regions, scalar sparsity, omitted zero blocks, compact tails, exact nonfinite bits, capacity-independent values and reopening | `dense_sparse_rows` parameterized cases |
| Lazy dense conversion, unchanged operand clones, transformed layout and implicit zeros across batch boundaries | `dense_sparse_rows::lazy_dense_conversion_includes_implicit_zeros_across_batches` and companion geometry case |
| Copy batch boundaries, explicit destination layout, pre-consumption rejection, independent geometry and exceptional values | `tensor_copy`; collection copy policy fixture retains axis hints; specialized errors and cancellation remain separate |
| Typed source errors, cardinality, coordinate bounds/order/duplicates, cancellation, incomplete metadata and strict rejection | `tensor::construction::tests`; interrupted staging, publication and completion release guards |
| Replacement ID-before-length validation, missing/wrong-type/malformed payloads remain unrepaired | Native replacement fixtures, with borrowed dense validation |
| Creation-only metadata publication preserves existing contents | Native metadata tests |
| Occupied-key validation and full cursor continuation | Native index scan tests |
| Shared metadata fields and extra-field rejection | `storage_codec` |
| Ordered insertion errors, duplicates, cancellation, reopening and subsequent mutation | b-tree example tests |
| Transaction overlay suppression and prefetched-workspace cleanup | Collection storage tests |

`common::fixture::reads` checks blocks, every point and sparse entries; `copied`
checks independent copy/sync/reopen; `consumers` delegates to both. Large dense dtype
fixtures select their own point probes without changing other callers. Numerical
and storage matrices retain all types; repeated persistence is restricted to the
representative cases above. Future integration coverage does not replace these
contracts until equivalent assertions are running.

Sparse-output conversion uses named explicit, linear, rectangular, transformed,
high-rank, empty and zero-only cases. All request forms retain ordering and final
zero filtering; explicit coordinates retain ownership and compact requests allocate
only emitted coordinates. Invalid cardinality/request tests remain separate.

Benchmark runner tests own paired summaries, zero baselines, thread grouping and
admission filtering. The existing production/profiling entrypoints share
`common/storage_cases.rs`; `common::benchmark::storage` distinguishes encoded
bytes from retained node memory. Construction and final synchronization remain
separate measurements. Results stay outside tracked documentation.

Generic ordered-union duplicates, polling precedence, cooperative progress, and input
release belong to collate stream tests. Fensor retains compact-request adaptation,
batch error boundaries, high-rank scratch, and expression integration coverage.

## Call-site cleanup assertion ownership

- `access_matrix::section_g_sparse_iteration` owns row-major output, sliced
  output, and invalid sparse ranges. `sparse_consumers::parity` checks full
  and selected sparse reads against logical values for transformed matrix,
  diagonal, and Fourier outputs, including empty selections.
- `sparse_copy_requires_a_sparse_reader` checks that a point-only reader fails
  sparse copying with a structured error. `strict_reopen_rejects_duplicate_ids_across_leaves`
  checks that two correctly ordered rows sharing a block ID fail sparse reopen.
- `validate::tests::range_cardinality_handles_empty_selections_and_overflow`
  owns shared range-validation boundaries; `slice` unit tests retain independent
  descriptor validation. Iterator construction and sparse conversion share the
  validator without cloning explicit selections for validation alone.
- Cancellation phases and expression-depth cases remain separate. Local pinned
  futures leave their owning scope before release assertions; already boxed
  construction futures are cancelled directly without an additional box.

Private unit-test implementations live under `tests/unit/` and shared fixtures
under `tests/common/`. The test/benchmark filesystem adapter and its tagged
codec live in `tests/common/file.rs`, re-exported as `common::FsEntry`.
Existing unit-test module names and targeted test commands are unchanged; see [test ownership](../CONTRIBUTING.md#test-ownership).

## Schema validation

`unit/schema/tests.rs` owns the named valid/invalid cases in
`rank_zero_has_one_coordinate_and_dense_value`, `contiguous_strides_valid_shapes`,
`contiguous_strides_reject_invalid_shapes`,
`compact_linear_blocks_cover_regions_and_progressions`, and
`compact_flat_rectangles_preserve_exact_coverage`.
They distinguish the valid dense scalar shape `[]` from invalid sparse scalars
and zero-length dimensions. They also cover singleton dimensions, edge
capacities, and overflow with exact range, stride, and structured-error checks.

Sparse owner locking is covered by
`tensor::sparse_storage::validation_tests::index_guards_preserve_batch_reads_and_partial_updates`:
a blocked payload read retains its BTree guard across consecutive and separated
ID groups, concurrent partial updates preserve both values, and quiesced sync
reopens successfully after overlapping native operations. Raw corruption helpers
live in `tests/unit/tensor/sparse_storage/corruption.rs`; production exposes no
sparse BTree or directory handles. Existing cancellation and validation-order
fixtures acquire native BTree guards directly.

Dense construction belongs to `dense_storage::Construction`; construction tests
retain their owning module. Storage benchmarks live in `common/storage_cases.rs`
and use the `storage` selector.

`traits::tests::batching_only_consumes_its_bounded_prefix` owns bounded coordinate
batching. Malformed mapping and dense-file fixtures live in their owners' test
support without adding production visibility.

Read validation in `unit/storage/traversal_tests.rs` checks exact block lengths,
region tails, validation precedence, and `u64` boundary geometry. Storage and sparse consumer fixtures
cover invalid IDs, corruption, ordering, and absent rows.

Sequential-consumer fixtures check one active request, borrowed/owned cancellation,
and source release. `sequential_errors_stop_before_later_evaluation` checks
request-order errors; `numeric_terminals_preserve_values_across_input_delays`
checks numerical results with delayed inputs.
`dense_reads_delegate_capacity_and_release_failed_work`
checks sufficient-capacity success (including one handle), deterministic capacity
failure, release, and retry. `buffered_reads_preserve_order_and_release_guards`
owns dense-read buffering, duplicate positions, ordered corruption errors, and
guard cancellation.

Small-cache binary, conditional, unary, reduction, and matrix copy fixtures keep
their construction and destination budgets. They synchronize and reopen sources
with sufficient read capacity before evaluating expressions; their numerical,
spill, destination synchronization, and reopen assertions remain unchanged.

The Fourier complete-pack fixture likewise uses sufficient read capacity while
retaining request-count, duplicate-read sharing, numerical, and no-materialization
assertions. Constrained-cache behavior is owned by the dense-reader capacity fixture.

Complex exceptional-value and Fourier parity fixtures use adequate source-read
capacity for both layouts; all existing numerical and copy assertions remain.

## Compact-block assertion migration

`compact_linear_blocks_cover_regions_and_progressions` replaces the tile-only
`greedy_block_shape_valid_capacities`, `greedy_block_shape_reject_invalid_inputs`,
`block_schema_new_covers_whole_tensor`, and
`storage_schema_from_block_shape_matches_new` fixtures. It checks independent
per-region chunking, address inversion, and signed progressions;
`compact_flat_rectangles_preserve_exact_coverage` checks the traversal bridge.
Arbitrary rectangular tile selection is intentionally removed.

Existing corruption and bulk-write fixture names are retained. Their former
padding assertions now check exact per-ID lengths and compact tails. Valid
nonfinite values remain supported; extra or missing stored elements are corruption.
Metadata fixtures reject the former shape field rather than interpreting it as a
capacity. Borrowed-read counters check that decomposing a chunk into rectangles
still visits each native payload once per bounded request.

## Prepared selection and visit boundaries

`slice::tests::validation_and_huge_bounded_prefix` compares explicit clipping with
an independent linear oracle and bounds comparison work for repeated narrow clips
of a prepared sorted selection. `ordered_coverage_and_permanent_exhaustion`
retains ordering, duplicate, exhaustion, and moved-vector observations.

`replacement_validation_preserves_lock_precedence` and
`buffered_reads_preserve_order_and_release_guards` cover invalid and empty block
selections through both native owners and Tensor dispatch while native guards
are held. Invalid suffixes invoke no callbacks. Sparse callback errors remain
unmarked; the existing corruption and borrowed-read fixtures retain native-error
classification and release coverage. The rectangle oracle now borrows a validated
schema while retaining independently enumerated coverage expectations.

## Filtered candidates and constructor ordering

`preferred_regions_skip_gaps_and_include_sparse_zeros` includes an always-ready
candidate source: filtered runs must yield and wake before exhaustion, retain
partial request coverage when resumed, preserve source errors, and release the
source after completion, cancellation, or unpolled drop. It requires no payload
reads or source-holder clones.

`invalid_or_interrupted_inputs_withhold_metadata` covers duplicate and descending
coordinates across construction-batch boundaries, including zero values and
input errors. `sparse_stream_uses_bounded_single_pass_construction` retains
successful single-pass coverage and adds an exact-batch completion control.
