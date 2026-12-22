"""Bounded, request-local exact continuation memory for Counts 13B.
Not an extension of the trained CNTFLAT1 order (eight history tokens).
No persistence, network, model mutation, or cross-request state.
"""
from collections import defaultdict
MAX_PROMPT_TOKENS = 4096
MAX_MATCH = 128
MIN_MATCH = 9
NATIVE_HISTORY = 8

class PromptMemory:
    def __init__(self, prompt):
        self.tokens = tuple(prompt)
        if len(self.tokens) > MAX_PROMPT_TOKENS:
            raise ValueError("prompt exceeds 4096 tokens")
        self.index = defaultdict(list)
        for i in range(NATIVE_HISTORY, len(self.tokens)):
            self.index[self.tokens[i-NATIVE_HISTORY:i]].append(i)

    def predict(self, history):
        """Return (token, matched_depth, support) or None; ties abstain."""
        if len(history) < MIN_MATCH:
            return None
        recent = tuple(history[-MAX_MATCH:])
        best = 0
        votes = {}
        positions = self.index.get(recent[-NATIVE_HISTORY:], ())
        # Dense/repetitive input: Z matching is linear in prompt size rather
        # than scanning 128 tokens at every candidate. Unique sentinel prevents
        # a match from crossing the pattern boundary.
        z = None
        if len(positions) > 64:
            seq = recent[::-1] + (object(),) + self.tokens[::-1]
            z = [0] * len(seq)
            lo = hi = 0
            for j in range(1, len(seq)):
                if j < hi:
                    z[j] = min(hi-j, z[j-lo])
                while j+z[j] < len(seq) and seq[z[j]] == seq[j+z[j]]:
                    z[j] += 1
                if j+z[j] > hi:
                    lo, hi = j, j+z[j]
        for i in positions:
            # Exclude overlaps with the current query suffix. The source token
            # must precede the query's matched suffix, including in the prompt.
            limit = min(len(recent), i, len(history)-i-1)
            if limit < MIN_MATCH:
                continue
            if z is not None:
                n = min(limit, z[len(recent)+1+len(self.tokens)-i])
            else:
                n = NATIVE_HISTORY
                while n < limit and self.tokens[i-n-1] == recent[-n-1]:
                    n += 1
            if n < MIN_MATCH or n < best:
                continue
            tok = self.tokens[i]
            if n > best:
                best, votes = n, {}
            votes[tok] = votes.get(tok, 0) + 1
        if len(votes) != 1:
            return None
        token, count = next(iter(votes.items()))
        return token, best, count
