# Bounded execution design

This is the implementation reference for fensor's execution invariants. Public
usage and sparse semantics are in [README.md](README.md); benchmark methodology
and interpretation are in [BENCHMARKS.md](BENCHMARKS.md). Inline documentation owns
individual field and function invariants.

## Resource and persistence contract

Tensor execution must not allocate values, coordinates, or
partial-result collections proportional to total tensor size, output size, or
reduction-group size. Coordinates must be generated lazily and consumed in
bounded batches. Each collection must have an identifiable bound. Each consumer
evaluates one expression request at a time; native dense storage buffers file reads.

Rank-sized metadata and caller-supplied values or explicit index selections are
separate, documented memory costs. They must not justify expanding implicit
ranges or collecting execution results. Filesystem/cache metadata remains subject
to its own limits; this contract is not a total-process memory guarantee.

Construction creates descriptions only, including asynchronous construction.
Consumption evaluates bounded intermediates through one explicit stack of native
continuations. Each elementwise operation realizes its numerical result before
returning it to the parent, so backend operation depth cannot grow with runtime
expression depth. Reductions, matrix products, and Fourier transforms use the
same process. None may create temporary tensor files or persist computed
intermediates. Persistence requires an explicit write or `Tensor::copy_from`.
The copy caller selects destination layout; reader layout never selects allocation
implicitly. Geometry validates block IDs and exact lengths for native storage
and caller-owned logical-block replacements; storage owners retain payload and
mutation validation.

The private evaluation driver is a trampoline using an explicit continuation
stack: concrete operations request children without recursively polling them.
Request discovery has its own iterative traversal; owned expressions detach their
operands for iterative destruction. Boxing futures does not flatten polling or
destruction, and Tokio cooperation controls fairness rather than stack depth.

Source-cache spill/reload is permitted. No result cache, shared cursor, or
expression registry is part of execution.

## Requests and evaluation

Fourier views are bounded evaluation boundaries like reductions and matrix
products. Each transformed axis is capped at `MAX_BATCH_ELEMENTS`; complete
axis groups pack into requests within that same limit. Request-sized group keys
and scatter positions retain output order and duplicates. Source packs execute
sequentially inside the outer consumer, using the shared evaluator and backend
buffer FFT. Backend planning and scratch allocations are bounded by the capped
transform size, separately from fensor's input/output batches.

Output transforms map back to original Fourier groups. Sparse absent values are
zero inputs to the same kernel. Two-dimensional transforms compose these
boundaries; nested evaluation can recompute earlier groups and has no result cache
or intermediate files.

The private expression contract accepts one `BatchRequest` containing at most
`MAX_BATCH_ELEMENTS` logical elements:

| Representation | Metadata bound |
|---|---|
| Linear span | Start/count; coordinates use rank-sized scratch |
| Cartesian rectangles | Bounded collection of rank-sized axes; intervals or bounded explicit indices |
| Flat arithmetic runs | At most one signed start/step/count run per batch element |
| Explicit coordinates | At most one rank-sized coordinate per batch element |

Requests preserve order and duplicates. A coordinate cursor writes into reusable
scratch. Unary, binary, and conditional nodes share the same immutable request
through `Arc`; they do not copy its descriptors or expand rectangles into coordinate
lists when submitting child work. Coordinate streams own a compact request and
its values in `CoordinateBatch`. Native copying consumes that request directly;
coordinates expand only when a consumer explicitly calls `into_coordinates`.
Value-only consumption moves the batch's values without expansion.
Owned-expression mappings share affine progression planning with storage leaves.
They retain signed flat runs through child evaluation; irregular and nested
mappings use reusable coordinate scratch and coalesce singleton runs.
Value-only output discards the request without constructing output coordinates.
Sparse output reuses the request cursor and allocates coordinates only for emitted
nonzero values; explicit selections transfer their existing coordinate allocations.

`evaluate_batch` is the common numerical evaluation boundary. It validates request
cardinality before expression construction, array size before backend evaluation,
and returned values afterward. Violations are structured `InvalidLayout` errors,
not debug-only assertions. Both layouts carry the same numerical batches; no
numerical support mask is retained.

The evaluation driver owns suspended parent futures and polls only its active
frame. A child request suspends its parent and appends one frame; storage I/O can
then suspend the driver normally. Operand requests remain sequential inside a
batch. Batch construction completes numerical operations with ha-ndarray's
`into_read`, retaining a native bounded buffer and its platform rather than an
unbounded backend chain. Host-value construction uses its already completed
buffer directly. Owned mappings and diagonal projection forward completed batches
without another numerical realization. Only value consumers convert results to host values.

Frames retain bounded requests and completed sibling batches until their parent
finishes. Their allocation is checked independently of batch cardinality, with a
private frame limit. Numerical kernels and conversion scratch are bounded by a
fixed multiple of the execution batch. There is no aggregate intermediate-payload
admission limit: retained numerical memory can grow with expression structure even
though each batch is bounded. Rust ownership releases these buffers on completion,
error, or cancellation; Tokio cooperation controls scheduling, not memory use.
Runtime expression construction also checks retained description size; repeated
shared operands count at each occurrence. These are
resource limits, not assumptions about a safe machine-stack depth. Metadata at
owned value boundaries is retained directly, so inspecting dtype, layout, or
shape does not descend through runtime composition.

Cancellation detaches any queued child and drains active frames from child to
parent. `TensorExpression` owns its destructor directly. Its private optional
source is a detachable slot, emptied before draining shared operands; detached
values drop harmlessly. Consuming geometric transforms clone rank-sized mapping
metadata because Rust prevents moving fields out of a Drop owner. Gather payloads
remain shared, and tensor values are never cloned by these transforms.
Final owners are drained iteratively; other references remain live. This path handles
completed, failed, cancelled, and never-polled consumption. There is no spawned
child task, nested executor, or recursive evaluation fallback.

## Request providers and concurrency

Expression methods provide actual bounded request iterators, not strategy tags.
A private, dtype-independent planning interface provides shallow `preferred_step`, `ordered_step`, and
`selection_step` hooks. A shared bounded walker consumes preferred and ordered
hooks left to right, following borrowed operands and their request arguments;
default hooks return a leaf result without reentering traversal. Preferred traversal
returns an iterator or no preference. Matrix products
generate tiles for the consuming expression's current shape, using linear requests
below rank two. Unary/scalar nodes delegate; binary nodes consult left then right;
conditionals consult condition, then, else. The first iterator or error ends the
search. Geometric sources provide bounded requests in intersecting physical-block order
when their mapping is positive and separable. They advance directly past untouched
block regions, including stepped gaps, and include absent sparse blocks for complete
coordinate coverage. Reduction output remains a traversal boundary even over
a matrix source. The planner carries the original consumer selection plus optional rank-sized
`StorageSlice` metadata. Owned and native views compose positive separable mappings
with checked arithmetic; identity delegation adds no mapping allocation. Native
leaves emit requests directly in consumer coordinates, without nested stream
adapters. The walker
owns borrowed-child ordering, fallible stack allocation, and the
expression traversal limit. Its consumers retain first-provider selection and
ordered union respectively; single-child selection remains an explicit loop.
Concrete operations own mathematics, native storage owns address discovery,
and shared consumers own bounded stack-safe execution.

Ordered providers use the same operand order as evaluation: left before right,
and condition before then and else. One work list flattens their leaf streams;
there is no separate error-ordering tree.

Sparse occupied-candidate traversal retains one bounded request and reusable
coordinate cursor per leaf, plus one output batch. Each cursor supplies row-major
positions to collate's flat ordered union; only distinct output positions become
coordinates. Implicit requests retain compact metadata, and explicit requests
retain their caller-provided bounded coordinates. Request metadata and rank-sized
scratch scale with the bounded leaf count, separately from numerical payloads.
Both union polling and empty-request traversal yield cooperatively.

Borrowed and owned block streams share request selection and ordered consumption.
Sparse request planning borrows its source during setup; the returned stream owns
its geometry, mapping, and occupied-block cursor independently. Sequential owned
evaluation retains its source once and borrows it for each batch.

One sequential stream evaluates each request before pulling the next. Row-major,
sparse, coordinate, update, and terminal consumers share this implementation.
Coordinate and update streams retain preferred request partitioning, which need
not be row-major; delivery follows that partitioning without a completion queue.

ha-ndarray owns numerical parallelism. Dense storage uses ordinary read futures
with `buffered(num_cpus::get().max(1))`, retaining validated borrowed payloads
until their ordered consumer completes. There is no second expression-batch buffer,
prefetch phase, or payload-copy queue. Independent consumers remain concurrent.
freqfs owns resource admission; a cache too small for pinned reads can return a
bounded capacity error. Successful execution with a one-block cache is not required.
The evaluation driver and occupied-candidate adapters cooperate with Tokio's
per-task scheduler budget. Completed frames, queued children, and candidate
advances record progress; pending operations refund their cooperation attempt.
Tokio owns accounting and wakeups, with no fensor scheduling counter. This keeps
ready traversal cancellable on Tokio without spawning tasks or adding expression
buffering. Outside Tokio (or in an unconstrained task), these hooks do not enforce
fairness. They do not preempt a synchronous numerical kernel or impose a
wall-clock latency bound.

Synchronous backend evaluation occupies the polling thread and may use backend
workers. Inner sources, reduction groups, and matrix contraction chunks do not
buffer recursively. Dropping consumption cancels pending futures. Numeric
terminals accumulate completed partials immediately under the backend aggregate
contract; boolean terminals preserve logical short-circuit/error boundaries.

## Mapping and shared storage reads

Storage geometry maps base tensor coordinates to logical block IDs and offsets.
The empty shape has one dense value at the empty coordinate. Sparse layouts
require a coordinate axis.
View geometry maps output coordinates back to those base coordinates. Transform
composition updates the latter without changing persisted block geometry or
building an axis index. Dense and sparse owners consume the same bounded address
plans. The sparse BTree orders block IDs, not multidimensional rectangles: a
selection can require disjoint reads or scanning candidate keys. Indexed traversal
eligibility is separate from the validity of the transform; see
[slices and reductions](#slices-and-reductions) for its rejection boundaries.

`CoordinateMap` shares geometric mapping between storage views and aggregate
outputs. Its private mapping fields describe read addresses and identity;
callers borrow shape metadata. Identity and affine eligibility are derived structurally, without cached
flags. `AxisRange::Of` may allocate metadata proportional to explicitly supplied
indices. Slicing/flipping an existing gather shares its table through offset,
direction/stride, and length; interval slices do not expand to index lists.

Affine leaves fold broadcast constants into the base offset and retain signed
strides. Linear requests become row segments; Cartesian requests become fastest-
axis progressions. Explicit axis selections are scanned for constant-step runs
without sorting or removing duplicates. Checked widened arithmetic validates
endpoints before I/O. Invalid mappings fail; only unsupported optimization geometry
selects bounded coordinate mapping.

Storage leaves split flat progressions at contiguous block boundaries. Each storage run holds destination start, source-block offset,
signed stride, and count. At most one run per requested element is retained.
Nested affine `FlatRuns` compose directly, splitting at mixed-radix carries and
borrows while retaining signed and zero strides. Gather mappings and explicit
requests emit/coalesce singleton runs using the same
mapping logic and rank-sized scratch, without collecting mapped base coordinates.

Request cursors, affine leaves, and matrix rows share checked logical decoding and
lazy segment iteration. Storage owns linear block splitting; matrix products own
tile intersection and scattering. Consumers obtain these behaviors through ordinary
expression delegation, without selecting a planning strategy.

Batch assembly validates positions into bounded logical-address groups before I/O
and retains scatter positions, including repeated selections.
`TensorSource::visit_blocks` borrows the visible payload for each requested ID
until its synchronous consumer returns. Native sparse reads group consecutive
requested IDs into BTree ranges and skip absent rows. Transactional sources
select visible blocks and can omit known-zero overrides in either layout.
`TensorSource::read_block_value` uses that visitor with a checked block address
and returns a scalar directly.
Each BTree or file guard is released before entering another domain. Unit-stride
runs copy slices; negative, zero, and other strides use the shared scatter loop.
Missing sparse storage blocks yield zero; malformed stored blocks fail closed.
Payload validation checks each block's exact expected length; there are no padding slots.
Standalone block payloads with dense geometry retain signed zeros, including
otherwise-zero blocks. Sparse geometry can omit every numerically zero block.
Block visits validate the complete bounded, increasing ID selection before native
access or callbacks. Rectangle decomposition borrows validated shape/stride metadata.
Explicit selections retain their input order and duplicates; their immutable ordering
metadata allows binary-search clipping when nondecreasing, with a linear filter otherwise.
Sparse candidate discovery consumes Tokio's cooperative budget before requesting
another occupied ID, including when every candidate is rejected by the selection.
It yields without retaining native node guards. Sparse construction borrows the
current batch's last coordinate for ordering and moves its final coordinate into
the predecessor slot after staging; it does not clone every input coordinate.

Native shape helpers describe broadcasting and normalize reduction axes without
narrowing logical dimensions. Callers choose automatic versus explicit broadcasting
and scalar versus tensor results.

`StorageGeometry` derives each block's flat range and exact length. Dense values
form one region; sparse prefixes select independent dense suffix regions.
Native sparse block copies stream occupied source blocks in flat order. They
group adjacent source blocks within the execution batch bound and skip gaps.
An aligned span moves directly; other spans merge into one destination block
at a time.

Matrix diagonal projection maps each bounded output request to correlated source
coordinates using reusable rank-sized scratch and one explicit request. It calls
the shared driver for its source batch, preserving values without another
numerical realization or concurrency boundary. Output transforms use
the existing coordinate map. Diagonals use logical slice traversal; matrix
transpose delegates to the existing final-axis permutation.

## Slices and reductions

A validated slice retains source rank and compact axis descriptors, checking rank,
bounds, steps, endpoints, and cardinality with checked arithmetic. Iteration
preserves explicit order/duplicates, handles empty selections, and stays exhausted.
Whole reductions use a full slice; axis groups fix unreduced coordinates.

Slices of at most one execution batch retain direct requests. Larger eligible
sparse slices stream existing logical block IDs, intersect their bounds, and reuse
the ordinary reader for values. Conservative block ranges can scan more occupied
metadata than they consume. Keys/intersections are validated before
data I/O; unrelated data blocks are not read merely to test intersection.
Occupied IDs are buffered in bounded batches. Index guards are released before
value reads. Small intersecting regions pack into bounded batches, with one
overflow rectangle retained.

Base-coordinate slices, forward separable mappings, and supported permutations
can use indexed traversal. Selections within one execution batch retain compact
logical requests. Gathers, reversals, broadcasts, and reshapes without an applicable
index stream bounded logical requests. Ordered candidates also require compatible
block order; fixed and singleton selected axes do not constrain that order.
Computed aggregate outputs retain their logical planning boundary. Eligible
binary and conditional sources merge their ordered candidates.
Unary/scalar nodes inherit their source's slice requests and evaluate the complete
expression; they never consume an intermediate zero-filtered reader. Boolean
terminals deliberately use logical requests to preserve error/decision order.

Reductions consume every selected logical value, including implicit sparse zeros.
Indexed traversal evaluates candidate coordinates once and accounts for the
remaining cardinality through zero partials, without expanding absent coordinates.
Every sparse expression delivers the dtype's canonical zero for entirely zero
elements. Point reads and batch producers enforce this before another operation
consumes their values. Geometry forwards those values directly. Indexed
reductions use that zero for gaps. ha-ndarray reduces each
bounded batch and combines partials, seeding from the first partial to preserve
the numerical result for scalar and dense outputs. Complete small groups share one source
request and bounded segment boundaries, then delegate each nonempty group directly
to the operation's partial and finish methods. Terminals and long groups share one
active accumulator and chunked inputs, never a partial list. Requested axis outputs
are processed sequentially within each output batch. Output transforms map reduced coordinates
and do not move through source axes. Selected output ranges still require their
source groups.

Native Tensor geometry has nonempty shapes. An all-axis reduction without
retained dimensions represents its scalar output with shape `[1]`; scalar
terminal methods return the numerical value directly.

## Matrix planning and accumulation

Output requests are normalized into bounded rectangle plans grouped by matrix
batch and spatial tile. Identity output mappings split Cartesian requests directly
at tile boundaries; linear spans derive row segments arithmetically. Compact
scatter descriptions preserve regular output order. Explicit requests and
nonidentity mappings use reusable coordinate scratch and the irregular planner.

Duplicate outputs share computation but retain scatter positions. A rectangle is
used when its area is at most twice the unique requested outputs; otherwise rows
with identical requested columns form exact rectangles. Plans retain only metadata
proportional to the current request. Process rectangles sequentially.

Each rectangle gathers only referenced rows/columns. Operand slices use the same
validated request construction as reductions and remain direct bounded reads.
Contraction chunks have length `min(remaining_k, MAX_BATCH_ELEMENTS / max(rows, cols))`.
Evaluate operands, reshape their bounded arrays, and call ha-ndarray `matmul`.
Seed one running result from the first partial, then combine validated partials
in place with backend `Number::add`. Do not skip numerical work based on zeros.

Output mapping, tiling, kernels, and contraction order are shared by both layouts.
Implicit zeros participate in numerical arithmetic, including zero times infinity
or NaN. Contraction scans scale with logical length; nested products and separate
output batches may reevaluate operands.
Ordered wide-output streams limit cross-row reuse; tiled coordinate requests
improve reuse without guaranteeing locality after arbitrary transforms.

## Destination writes

`copy_from` consumes its source once. Dense copying validates bounded coordinate/value
batches and their cumulative count, then groups updates by destination block.
`from_values` and dense copying share first-use file allocation in an unpublished
construction owner. A bounded batch updates existing construction files when
coordinates revisit them; no incomplete-block map is retained. Published dense
replacement instead requires one existing, correctly typed and sized file. Missing required
files return `InvalidLayout`; replacement never creates or repairs them.
`from_sparse_elements`, sparse copying, and full sparse assignment share ordered
block packing and native sorted append. Geometry validates each coordinate once
and retains one unfinished block. All-zero blocks are omitted. The native writer
buffers a bounded batch of completed blocks. Source errors retain their original
type, and constructors pin borrowed streams locally. Constructors publish
metadata after the stream succeeds. Cancellation or error withholds metadata
and strict reopening fails. Callers own cleanup and durability.

Dense copying and native value-buffer writes share request-to-block planning.
Published writes retain their read-modify-write corruption checks. Value-buffer writes validate cardinality before mutation and group at
most one execution batch by logical block.
Native fills construct one compact replacement at a time and validate the old
payload under the replacement guard. Sparse zero fills delete occupied blocks
through the same validated replacement path.
Sparse nodes encode complete block/payload leaf rows and typed routing prefixes,
including block-only separators. Recreate storage containing old copied-minimum
internal nodes; loading does not migrate it.
Sparse replacement, construction, and strict reopening share bounded payload
validation. The geometry visitor reuses rank-sized coordinate scratch without
per-element allocations.
Base write selections expose bounded `BlockUpdates` through `plan_updates` and
`updates_from`. Fixed coordinates and forward spans give one affine selection
in base coordinates. Both methods use the storage-run planner. Affine updates
keep compact requests. Owned expression updates share sequential evaluation with
coordinate consumption, retaining source handles until consumed or dropped.
Planning describes addresses only; callers enforce write permissions.
Creation alone initializes dense blocks; mutation fails on missing storage.
Full stored lengths and offsets are validated before mutation.

Each destination update completes before the next source batch is requested.
Memory includes the current batch, its grouped positions/values, and one block
guard in addition to the source's own bounded window. There is no copy lookahead,
cross-batch block cache, or additional worker pool. Errors or cancellation drop
the active operation and source stream. Failed construction remains unpublished;
callers own cleanup, and no write prefix or rollback is promised.

## Bound and policy constants

These constants have distinct owners and are not tuning options. The public
`MAX_BATCH_ELEMENTS` lets custom readers and update planners respect the execution
limit; `MAX_BLOCK_CAPACITY` bounds stored payloads. Equal values do not couple
execution batches, storage blocks, metadata ranks, or index scan batches.

| Meaning | Owner / constant | Current value |
|---|---|---:|
| Execution elements / Fourier axis length | `expression::MAX_BATCH_ELEMENTS` | 4096 |
| Active evaluation frames | `expression::driver::MAX_FRAMES` | 16384 |
| Runtime description admission / planning steps | `expression::traversal::MAX_EXPRESSION_NODES` | 65536 |
| Occupied block IDs per scan batch | `tensor::OCCUPIED_BATCH_SIZE` | 4096 |
| Values per storage block | `schema::MAX_BLOCK_CAPACITY` | 4096 |
| Sparse-node allocation hint | `schema::SPARSE_INDEX_BLOCK_BYTES` | 4096 |
| Sparse-node retained-memory target | `schema::SPARSE_NODE_MEMORY` | 16384 bytes; even node order derived from dense payload bytes, row containers, cells, and child IDs |
| Matrix spatial tile side | `matmul::TILE_SIDE` | 32 |
| Rectangle area / unique outputs | `matmul::MAX_RECTANGLE_AMPLIFICATION` | 2 |
| Inline rank capacity | `PORTABLE_INLINE_RANK` | 8 |

Result tiles hold at most `TILE_SIDE * TILE_SIDE` values. Contraction chunks use
`min(remaining_k, MAX_BATCH_ELEMENTS / max(selected_rows, selected_columns))`;
full tiles therefore use `MAX_BATCH_ELEMENTS / TILE_SIDE` contraction positions.
These are derived capacities, not extra configuration. Index scan batches bound
retained keys separately from the requests constructed for their visible regions.
Boundary tests use owning constants and adjacent values; numerical and benchmark fixtures retain
explicit inputs. Structural contract tests are indexed in [coverage ownership](tests/COVERAGE.md).

## Element types and payload ownership

Native metadata and sparse rows own their format-neutral destream grammars.
Metadata decoding receives the caller's maximum rank; dtype tags, byte-format
selection, and admission policy remain in file adapters. The metadata rank limit
is independent of tensor block capacity.

Expressions use native backend element types and delegate numerical conversions
and complex operations to ha-ndarray. Real-only capabilities are method bounds,
not runtime dtype dispatch. Complex projections and casts share numerical kernels
across layouts.
Element traits impose no per-element codec. Adapters own dense complex block
representations. Sparse payloads use the shared destream codecs for primitive
numbers and ordered pairs of real and imaginary components.
Adapters preserve concrete types through reload. The optional complex feature only enables
additional types/operations; it does not select another execution path.

Batch and storage capacities count elements. Their bounded payload bytes scale
with element width, including both complex components; cache accounting uses the
actual Rust payload size. Typed geometry metadata remains unchanged.

## Geometry and collection ownership

`Shape` and `Strides` hold `u64` metadata inline through `PORTABLE_INLINE_RANK`
and spill above it. `Axes` comes from ha-ndarray and contains machine-sized axis identifiers.
Private coordinate scratch uses `Coord`; public coordinate batches remain
`Vec<Vec<u64>>`. `Range` holds local `AxisRange` bounds with `u64` endpoints and
steps. Explicit selections are caller-sized vectors, never expanded intervals.

Logical cardinalities are checked and `TensorGeometry::size()` is fallible.
Signed mapping calculations use checked `i128`, including shared gather offsets.
Only bounded batch and storage-block dimensions become backend `usize` indices;
the complete logical shape is never narrowed to construct an ndarray.

Payload and batch collections remain heap-backed with their existing execution
bounds. Large axis descriptors, affine coefficients, and matrix map keys also
remain heap-backed to avoid embedding oversized inline arrays in requests and
futures. SmallVec does not alter the execution bound or promise allocation-free
operation. See [collection rules](CODE_STYLE.md#collections-and-geometry).

## Native storage and sources

A sparse-axis coordinate prefix selects a **dense subtensor** with the trailing
dimensions. A **storage block** holds a bounded, contiguous piece of that
subtensor in row-major order. Its **payload** is the dense numerical buffer
and its logical block ID identifies one B+ tree row. Dense storage uses one
payload file per block. The tree groups sparse rows in leaf nodes by block ID.

`tensor/dense_storage.rs` and `tensor/sparse_storage.rs` own their concrete reads,
updates, replacements, validation, metadata publication, synchronization, and
unpublished `Construction` processes. Storage handles remain private.
`TensorSource::visit_blocks` delegates I/O to the native owner. Construction stream validation remains in
`tensor/construction.rs`.

Native creation and loading select dense or sparse storage directly. The sparse
owner creates or strictly loads one typed native BTree from validated geometry;
loading never enters creation code. Creation requires empty delegated storage and
withholds metadata until construction succeeds. Metadata publication is
creation-only: existing metadata is an error, never an overwrite.

`TensorSource` is the statically typed storage boundary. Sources lend their
immutable `StorageGeometry`. Native tensors and caller sources share
`TensorView<Source>`, logical reads, occupied traversal, and numerical evaluation.
`StorageGeometry` exposes logical block positions,
bounds, and valid offsets. `occupied_blocks(range)` delivers sorted unique logical
block IDs within a half-open range, with bounded lookahead, and releases index guards
before delivery. Resume after an ID with `id + 1..range.end`. Ordered sparse entries
pack into logical destination blocks with one unfinished block of lookahead.
`SparseBlocks::replace` reports whether the native owner stored a payload.
Callers use this result when their own representation distinguishes an explicit
zero replacement from an absent block.
`SparseBlocks::fill_empty` constructs constant contents with the same payload
rule and appends blocks in order. An implicit zero needs no block traversal.
`visit_occupied` checks a bounded block selection under one native read guard
using the same selection traversal as block reads.

Lazy operation constructors return statically dispatched `Send` futures; `.await`
performs validation and builds the view without evaluating its values. Unpolled
constructors do not clone operands or perform validation. Callers needing erased
futures box at their own boundary; local consumers pin when necessary. Storage
and evaluation retain their boxed boundaries and stack-safe driver.

Views own source handles. `TensorExpression<T>` erases only the owned read-only
value description; storage remains statically typed. Its lazy `into_dense()`
conversion includes implicit zeros without copying storage or changing shared
clones. Nonidentity output mappings conservatively report scalar sparse layout
instead of retaining a stale dense-suffix axis. External handles may retain read
leases. `copy_from` delegates coordinate batches or ordered sparse entries to
the destination construction owner.
Native clones share live storage and are not snapshots. Borrowed and owned
consumption use one evaluator and one sequential request stream.

The [public layout model](README.md#layout-and-geometric-views) defines sparse-axis
regions independently of block capacity. `StorageGeometry` validates the selected
layout and block capacity; `create_with_geometry` accepts that geometry, while normal
creation chooses it and delegates. Metadata records shape, layout, sparse axis,
and block capacity. Loading validates these fields without retessellating storage.

Each sparse BTree row stores a logical block ID and dense typed vector.
One private BTree schema validates the key and payload fields; geometry validation
and native node decoding remain separate.
`SparseCell<T>` separates integer keys from typed payloads;
its equality compares numerical values, treating signed zeros as equal and NaNs
as one equality class. Complex equality compares components; the explicit collator
orders complex values by norm and places NaN norms after non-NaN norms. No bit
representation participates in comparison. Stored payloads retain the sign of
floating-point zero in formats that represent it.
`SparseNode<T>` wraps a native BTree node and supplies its bounded row codec. File
adapters borrow or move its native contents for BTree access; they retain no
second payload. Explicit dtype tags and byte-format selection belong to adapters.
The tree stores block IDs and payloads together in its leaves.

`b-tree` encodes the leaf or index fields and child IDs. Leaf rows contain a block
ID and nonempty typed payload. Index separators may contain only the block ID.
The selected format determines which numeric values it can represent. Each
floating-point component treats NaNs as one semantic value. Decoding bounds rows
and children independently at 1,024 entries, each payload at
`MAX_BLOCK_CAPACITY` elements, and aggregate payloads at four full blocks. These
allocation limits are independent of native node packing and execution batches.
Logical Tensor transfer formats remain the caller's concern and do not encode
storage-index fields.

An absent storage block is all-zero. Removing a block's last nonzero value
removes its row. Malformed lengths, empty stored blocks, and
incorrect block IDs are errors. Ordered initialization validates streamed blocks
and appends bounded batches to an empty, exclusively delegated store. It releases
the destination guard before pulling more input. Batch reads borrow native rows
for synchronous payload validation and consumption, sharing a BTree range for
consecutive requested block IDs. Exact singleton reads resolve semantic uniqueness
before the callback.
Gaps retain separate reads so unrelated payload corruption remains outside the
selection. Borrowed row references cannot escape the callback or span asynchronous
consumer work; owned block reads remain available for read-modify-write.
Replacement and read-modify-write hold one native BTree write guard. The owner resolves the old row once, validates
its payload, and computes the replacement. Existing rows use native in-place
replacement; zero replacements remove the row. The `values/primary` directory
holds the native BTree nodes. Helpers receive the acquired guard instead of
reacquiring it. A bounded batch holds one read guard
across all requested groups. Point reads and occupied-ID batches acquire their own
read guards inside the sparse owner. Operation guards are released before
synchronization enters the directory hierarchy.

Failed or cancelled mutation may leave partial changes. Callers must discard all
handles to the affected storage and coordinate recovery before reuse. Callers own
transaction cleanup and safe reuse; fensor retains no recovery state and neither
marks clones invalid nor repairs partial writes.

Strict loading requires typed metadata, directories, every dense file, and a valid
sparse BTree. Missing required storage entries and malformed native directory
layouts carry the storage integrity marker. The tree visits borrowed leaf rows
in order during structural validation. The sparse schema checks block geometry
and payloads, and the sparse owner verifies strict block ID order across leaves.

`sync` delegates buffered writeback of the owning directory to freqfs.
`sync_all` delegates durable synchronization of the same directory.
Callers own transaction visibility and commit decisions.
Synchronization does not exclude mutation for its entire call;
callers quiesce writes when they require a precise durable boundary. Structural
validation and payload validation also do not form a transaction snapshot during
concurrent writes. Callers own recovery from failed materialization.

`tests/storage_source.rs` owns external-source composition and consumer parity.
`tests/dense_sparse_rows.rs` exercises sparse-axis geometry, omitted zero blocks,
nonfinite values, reopening, and explicit dense conversion. Independent corruption,
cancellation, scan continuation, and lifecycle fixtures retain their owning assertions;
see [test ownership](tests/COVERAGE.md).

## Ordered sparse traversal and statistics

Ordered sparse consumers share occupied-candidate request providers. Storage uses
bounded batches of occupied block IDs when their bounds match logical row-major order.
Forward separable slices preserving axis order
reuse that traversal. Eligible unary operations delegate candidates, while binary and
conditional operations combine candidate sources through explicit traversal steps.
The resulting union consumes a flat list of leaf streams, retaining one bounded
request and lookahead per leaf plus one output batch. Polling and dropping a union
do not recurse through the expression. Provider order and ordered delivery remain
explicit; candidate occupancy is not numerical support provenance. Numerical zeros
are filtered at the public sparse output boundary. Pointwise construction rejects
operations which change the implicit zero background with `Error::WouldDensify`;
explicit `TensorExpression::new(source)?.into_dense()` permits full evaluation.

Positive separable mappings compose through owned expressions. Logical scans
generate bounded requests lazily in row-major order and use the ordinary
evaluation driver. Copying streams directly into the destination.

Mean, population standard deviation, and Euclidean norm reuse numeric terminal
batching and axis-group traversal. Counts include all logical values, including
implicit sparse zeros. Partial statistics delegate typed accumulation, merging,
and result conversion to ha-ndarray. fensor owns traversal and logical cardinality. Standard
deviation uses squared complex magnitude. Real
results are f64; complex mean is c64 and complex standard deviation and norm are
f64. Nonfinite arithmetic and backend reproducibility limits remain
part of numerical evaluation, not transaction visibility.

`TensorView::logical_block_range` derives a conservative half-open grid interval
from mapping metadata. Points cover one block. Explicit gathers are inspected as
caller-owned metadata; implicit logical selections are never expanded. Gaps may
be included. Callers own reservations and publication; fensor owns neither.

### Adapter writes

File adapters decode once and report actual retained allocation through `GetSize`.
Freqfs admits complete decoded values before publication, independently of serialized
bytes. Adapters retain structural decoding limits; decoded temporaries can occupy
memory outside the cache target while awaiting admission. In-place mutations reconcile actual
retained size when mutable file guards are released; they can exceed the cache target
before eviction. This is not a strict mutation-memory ceiling or a host OOM
guarantee. The caller's cache must also fit simultaneously pinned native
split/merge nodes; the node memory target is not the minimum usable whole-cache
capacity.

File adapters should coalesce small codec chunks with bounded buffered writes and
flush before returning from `FileSave`. This does not change encoded bytes or make
`sync` durable; delegated `sync_all` retains that responsibility.

Occupied scans retain a cursor and a bounded batch of block IDs until consumed
or dropped. Expression consumers retain the scan across output batches. The
sparse owner validates ordered block IDs before returning keys. Payload reads
validate the selected dense blocks. Dense and sparse
validation borrow required payloads without cloning them. Native fills retain
old-value validation and fill every element in the compact block.

Geometry owns address validation; storage owns payload validation and file access.
Buffered dense reads retain at
most the CPU-derived window of payload guards.
Each consumed guard is released after scatter. Insufficient pinned capacity returns
freqfs's bounded admission error; error or cancellation drops the stream and its
guards. Sparse storage retains its coherent BTree guard and no read-ahead queue.

## Completed-buffer ownership

A batch retains a concrete completed array buffer until numerical delegation or
output extraction. Unary, binary, scalar, conditional, reduction, matrix, and
Fourier operations consume concrete arrays directly; temporary operands and
operation results do not require shared accessor erasure. Operation helpers return
lazy concrete readers. Batch realization checks the bound before consuming the
reader; implicit-zero probes still read one value without realizing a full buffer.
Host output extraction consumes that buffer; backend transfers continue through
ha-ndarray. Fourier extraction also consumes its completed result. Sequential request streams retain one source owner
and borrow it during evaluation, without cloning that owner per request. Shared
expression operands and iterative destruction still preserve independently
retained sources and stack safety.

See [the native-storage migration guidance](README.md#native-storage-migration)
for removed tile APIs and the capacity-based metadata format.
