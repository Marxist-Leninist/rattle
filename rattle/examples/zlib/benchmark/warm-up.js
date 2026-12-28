// SPDX-License-Identifier: Apache-2.0

import { ok } from "assert";

// Warm up on another batch so a process never codes the same file twice.
export function warmUpFiles(kind, other, size) {
  if (kind != "warm") return [];
  ok(other.length, "a warm process needs a nonempty partner batch");

  const short = other.filter(file => size(file) < (12 << 20));
  if (short.length) return short;
  return [other.reduce((a, b) => size(a) <= size(b) ? a : b)];
}
