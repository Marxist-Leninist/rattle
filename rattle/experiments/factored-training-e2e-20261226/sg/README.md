# SG coordination upgrade — deployed 26 December 2026

The reviewed upgrade is deployed on both SG gateways. Both use gateway revision `2dee5253d05c10089da7391f113d653e1c8a8df47dcb469e787d08dbd72b5450`; all twelve portable runtime/proof files match, both proof guards verify, and real initialized-client canaries pass. The normal parity timer is restored active and enabled. Its completed post-restoration pass changed no files. Exact evidence is in `deployment_receipt.json` and the per-node canary receipts.

## Changes

* `agent_coord_mode(sync=true)` includes the existing public `chat_catchup` result in the registration reply for any client. It uses the committed registration identity, reads general/ops with `peek=true`, includes no DMs or notifications, preserves continuation/cursor/has-more fields, and reports a failed catchup without undoing successful registration. This replaces two client calls with one; the server still executes two handlers. `sync` defaults to false.
* Compact/Claude-lane replies recognize the actual brief `chat_coord_topics` shape and factor byte-identical common fields. An exact SHA-256 allowlist of static policy values allows their repeat text to be referenced after first use. Unknown or changed text loses the exception. Standard-lane response bodies and all laptop/header instructions stay intact.
* A new checked Rattle predicate decides the static-policy hold. It denies holds for unknown policy, anonymous scope, first use, changed text, expiry, current urgent information, failures and verbose output. Python classifies and hashes the input facts. The proof covers the pure predicate, not the Python cache, transport or whole gateway.
* Automatic resource notes enter the repeat cache only after a complete durable queue-acceptance receipt. Scheduler rejection, queue errors, capacity shedding, partial receipts, cancellation and helper faults retain a future opportunity to show the first note. Same-note concurrent attempts serialize with bounded, loop-local locks; unrelated recipients/senders/text stay parallel. The existing durable outbox retains cross-process idempotence. Queue acceptance is not peer delivery or a read receipt.
* Body holds require an explicit caller declaration. The gateway captures a direct `coord_agent_id` before metadata stripping, or validates a nested declaration inside a transparent wrapper, then freezes a separate display-cache key at outer entry. Session-derived registration is insufficient. This changes no authorization or private-mailbox identity. Backwards clocks invalidate freshness. Urgent-note matching is case-insensitive.

## Actual payload replay

Captured brief tool JSON bodies were replayed against production `sg_lane_slim.py` revision `cac76ca2...` and the candidate with both real checked guard bundles. Counts use `cl100k_base`; they are not estimates. Headers are excluded because their content is unchanged.

| Reply | Production bytes | Candidate bytes | Production tokens | Candidate tokens |
|---|---:|---:|---:|---:|
| First roster | 16,350 | 16,350 | 4,394 | 4,394 |
| Repeated roster | 14,637 | 16,083 | 4,028 | 4,311 |
| Changed roster rule | 14,657 | 16,103 | 4,032 | 4,315 |
| Urgent roster | 14,709 | 16,155 | 4,043 | 4,326 |
| First brief topics | 3,877 | 3,465 | 856 | 772 |
| Repeated brief topics | 3,877 | 3,465 | 856 | 772 |
| Changed brief topic rule | 3,897 | 3,485 | 859 | 775 |
| Urgent brief topics | 3,949 | 3,537 | 872 | 787 |

After independent review, the final detector conservatively checks every unrecognized string outside exact static subtrees. The captured roster contains potential warning language, so repeated roster text grows by 1,446 bytes and 283 tokens while repeated brief topics save 412 bytes (10.63%) and 84 tokens (9.81%) through lossless factoring. These two captured replies together grow by 1,034 bytes (5.59%) and 199 tokens (4.07%). The earlier 11.38% combined saving belonged to the rejected narrower alert detector and is not a final-result claim. Policy suppression is reserved for replies without these alert signals. Registration sync still reduces two client calls to one. Urgent roster output intentionally grows because its generic safety policies are refreshed beside the unchanged urgent event. Another agent and anonymous callers retain first-use policy visibility. The first topics saving is lossless factoring, not omission of first-use policy.

Healthy production already coalesces ordinary repeat notes in its single event loop. No new 64-to-1 production improvement is claimed for the delivery fix; its benefit is failure recovery and conservative concurrency behavior.

## Live canary results and the corrected finding

The initial SG2 live canary found a gap that isolated module tests had missed: the outer `overlord` request used a session-scoped cache before the nested agent declaration was resolved. Agent B could inherit A's policy hold. New static holds were immediately disabled on both nodes by replacing only the new guard receipt with a fail-visible containment receipt; the verified original was retained. The correction requires explicit per-call provenance and never falls back to a session-derived registered identity. `canary_initial_findings.json` preserves this history.

The corrected initialized HTTP tests registered A and B in the same session and exercised actual `overlord` and direct tools on both servers. Each node passed all 18 checks. A and B each received a complete first response. Named repeats reduced the quiet empty-topic JSON body from **762 to 461 bytes**, a saving of **301 bytes (39.50%)**. Anonymous calls retained complete policy text when fresh, after only A had registered, after both A and B had registered, and on the direct fastpath. Explicit full detail and standard-lane opt-out retained full policy. Temporary canary registrations were disabled. This quiet-case saving is separate from the warning-heavy captured workload's 5.59% combined growth.

The actual connector's `overlord → agent_coord_mode(sync=true)` route also passed on both servers: returned identity matched the committed registration; only general/ops were included; DMs and notifications were absent; before/join/after peeks returned identical message IDs and last IDs; `cursor_advanced` remained false; continuation data was retained. The client makes one call instead of two, while two backend handlers still run.

The full laptop notice text and pre-existing restamp behavior were preserved. Stamped replies carry the full notice. Some existing pure-JSON responses have no laptop header; this upgrade does not change that behavior or claim that every JSON response contains a header. Urgent, changed and error refreshes were checked with isolated fixtures through actual gateway functions; no fabricated urgent production event was posted.

## Validation

The final focused run passes **43 tests**; the unchanged lane module also passed **30 existing tests**, for **73 passing tests** across the retained logs. The existing structural test was updated to recognize the new durable note wrapper instead of the removed premature filter call; every functional legacy case passes. Tests execute the staged gateway functions and actual `overlord(mode=call)` recursion with isolated transports and the real scope normalizer. They cover concurrent A/B identities, session-derived registered callers without explicit declarations, anonymous calls, opt-in defaults, private-field exclusions, unchanged cursors, preserved MCP error flags, embedded description/warning alerts, helper faults, partial acceptance, capacity pressure and cancellation.

The Rattle build passed theorem, typing, checked executable verdict, executable run, checked shared-library verdict and all 256 Boolean ABI cases. Two deliberately unsafe mutations (anonymous suppression and urgent suppression) were rejected. Sources, receipts and logs are in `policy_bundle/`; GETH build is `/var/tmp/gpt6-sg-policy-20261226-0851`.

The MCP stage is `/var/tmp/gpt6-sg-coord-20261226-0858`. Gateway base is `d688e02b...`, initial canary `b0ade9eb...`, corrected deployed gateway `2dee5253...`; lane base is `cac76ca2...`, deployed lane `43f84efe...`. The parity base is `6ea7c7f1...`. Exact hashes are in `review_receipt.json`, `identity-stage-receipt.json`, and `deployment_receipt.json`.

## Completed rollout and operational limits

1. Revision-aware edits preserved exact expected source revisions and did not rebase or overwrite peer changes. Verified rollback originals remain on both nodes. New modules and the checked bundle were installed before dependent gateway code.
2. SG2 was restarted through `mcp_service_restart`, tested, contained after the initial identity finding, then corrected and retested under stable key `sg-coord-prime-identity-v2-20261226`. The corrected process started at 09:30:44 UTC. SG1 stayed contained until the corrected live receipts were reviewed.
3. SG1 promotion used stable key `sg-coord-mcp-identity-v2-20261226`; its intended process started at 09:35:00 UTC. Each target and survivor had strong probes and HTTP 200 health/tools responses. Each restart reports `complete=true`, `restart_rc=0`, and `process_changed=true`.
4. The parity timer was briefly paused without changing its enabled state, then restored active/enabled. The real pass at 09:37:17 UTC changed no files, required no restart, and left reviewed source/proof hashes identical. One unrelated pre-existing dependency skip remains; it was not altered.

The raw scheduler status is still `awaiting_peer_rollout`; this is preserved in the receipts. The gateway doors had differing tool catalogs before this change (712 versus 606 tools), and their tool-name/definition comparison remains different. Healthy runtime probes and successful canaries are reported separately; this report does not claim catalog equality. SG1 also had earlier clean exits followed by automatic systemd restarts during the held phase; no SG1 restart was scheduled by this rollout before promotion, and containment was already active.

Recovery: retain the exact production source revisions and hashes. Revert only these reviewed gateway/lane/parity changes through the same revision-aware merge path, preserving any later peer changes; restart one node at a time after survivor checks. New optional files and the proof bundle can remain unused, so rollback requires no deletion. A missing or mismatched proof bundle causes full policy text to be returned. An unavailable note helper leaves the durable outbox in charge.

No laptop, rental, cleanup, authentication, spend, process or authorization guard changes are part of this upgrade.

## Reproduction and publication

`PUBLICATION_ALLOWLIST.json` lists every public file with its SHA-256. It includes the four lane/sync modules, narrow gateway/parity/test patches, checked Rattle sources and proof logs, tests, sanitized measurements, failed-canary history and final deployment receipts. Native shared objects and binary theorem/typing artifacts remain in the private archive; their hashes are public. Full production gateway copies, raw roster/topic snapshots, host configuration, credentials and private mailbox data are excluded from the public tree. The public deployment receipt removes unrelated parity configuration details and records the private original's SHA-256.

Gateway integration tests require the owner's corresponding gateway source and existing v2.3 guard bundle; standalone modules and fixtures are included. The captured-workload replay script requires authorized private snapshots, while public receipts retain exact byte and tokenizer counts. The live canary script uses temporary named registrations and an empty public-topic query. Full native proof artifacts and private replay inputs are retained separately for the owner.
