// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "bun:test";
import { warmUpFiles } from "./warm-up.js";

const sizes = { small: (12 << 20) - 1, tiny: 1, limit: 12 << 20, large: 32 << 20 };
const size = file => sizes[file];

test("warm processes keep all files below 12 MiB in partner order", () => {
  expect(warmUpFiles("warm", ["small", "limit", "tiny"], size)).toEqual(["small", "tiny"]);
});

test("an all-large partner supplies just its smallest file", () => {
  expect(warmUpFiles("warm", ["large", "limit"], size)).toEqual(["limit"]);
  expect(warmUpFiles("warm", ["large"], size)).toEqual(["large"]);
});

test("an empty partner cannot produce a warm timing", () => {
  expect(() => warmUpFiles("warm", [], size)).toThrow("partner batch");
});

test("fresh processes skip warm-up even with an all-large partner", () => {
  expect(warmUpFiles("fresh", ["large"], size)).toEqual([]);
  expect(warmUpFiles("fresh", ["tiny"], size)).toEqual([]);
});
