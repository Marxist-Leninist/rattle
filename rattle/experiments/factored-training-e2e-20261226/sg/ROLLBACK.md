# SG coordination upgrade recovery

Both gateways retain verified originals in `/opt/goddess/ops/sg-coord-efficient-20261226/rollback/`. No deletion is needed for recovery. `deployment_receipt.json` records exact hashes and completed process/restart receipts.

| Artifact | SHA-256 |
|---|---|
| Original gateway | `d688e02be08ecd393d98eb887d7a97ec3237a24290ebae1541461d3bb577279c` |
| First-canary gateway snapshot | `b0ade9eb6182961c9f4da373eababbe8aa466671125fe26cb90e70ce90862989` |
| Corrected deployed gateway | `2dee5253d05c10089da7391f113d653e1c8a8df47dcb469e787d08dbd72b5450` |
| Original lane module | `cac76ca2bbe856a938c80b6d9ec139a8eebfb14803a6e14e97f732736ca23355` |
| Original SG1 parity script | `6ea7c7f179e2ff2404003dec5655679ab4ad607f426fd977320ac592efad22fb` |
| Verified policy receipt | `2f69dcc99b85132014696d5520250b1aaf2df5b67fe041412f91111e9cb10afc` |
| Temporary fail-visible containment receipt | `4e3a7e5cfff1513e5e75d04cc31cf816930067cbb0f9e8c863f68bf1c194d446` |

For a new policy-visibility concern, first contain only the new policy hold: retain the verified receipt and atomically install a receipt with `all_verified=false` on the canonical SG1 source and SG2. The module refreshes this check within 30 seconds and keeps full policy text when verification is unavailable. Containment does not disable tool authorization, queue delivery, join/sync, or services. Record exact before/after hashes and coordinate peers.

For code rollback, read current revisions first and reverse only these reviewed patches with `coord_edit_apply` or the matching revision-aware revert. Preserve later peer edits; do not blindly replace a changed gateway with an old full snapshot. Keep original and first-canary snapshots for recovery evidence. The first canary contains the rejected display-cache identity behavior, so it must never be used with static holds enabled.

Reconcile SG1's parity source and SG2's target before restoring the parity timer. If an isolated canary requires a brief timer pause, preserve its prior enabled/active state and restore it on success or abort. The final normal state is active/enabled. The timer copies configured portable sources/artifacts and does not restart gateways itself.

Use `mcp_service_restart` with one stable idempotency key per target and its survivor/source preflight. Restart one gateway at a time while retaining the healthy survivor. Read an existing receipt after uncertainty instead of scheduling a duplicate. Verify the intended process/source before restoring the verified policy receipt. Check real named/anonymous wrapper behavior and public peek sync, then verify a completed parity pass leaves intended hashes unchanged.

New optional helper files and proof artifacts may remain unused after code rollback. The existing durable resource-note outbox stays authoritative when the new helper is unavailable. Queue acceptance does not prove peer delivery or reading; loop-local locks do not provide distributed exactly-once semantics.
