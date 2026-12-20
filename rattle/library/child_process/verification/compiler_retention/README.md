# Source-bound compiler retention review

These are read-only analyses at source commit
`4dc633f9d4988f1ef8232f0f9603259134395325`, with primary-source identities in the
companion JSON files. They do not measure retained allocation sizes or prove
a resource bound.

- [Allocator review](allocator-review.md): the existing custom heap release
  frees eligible cached allocations, while live owners, other threads' heaps,
  term arenas and stack reservations remain outside that operation.
- [Native facade review](native-facade-review.md): the native call includes
  parser completion, preparation, module checking and validation. An outer
  marker cannot identify which internal phase caused memory growth.
- [Frontend lifetime review](frontend-retention-review.md): decoded `known`
  contracts have no later functional use after layer construction. Headers,
  Plan and Selected still support detailed error diagnostics; Claims,
  checked Interfaces, output Layers and assembly checks retain their roles.

The [completed matched experiment](../compiler_release_kept/README.md) reached
the existing global cache release and then stopped inside the native facade.
It therefore does not justify installing the tested earlier release as a
complete-core memory fix. Any later ownership-lifetime candidate needs its own
fresh build, controls, theorem and typing results; these source analyses cannot
substitute for that evidence.

The [source-line erratum](frontend-retention-review-erratum.md) corrects only
anchor references in the frozen frontend review. Its ownership findings and
required acceptance gates are unchanged.
