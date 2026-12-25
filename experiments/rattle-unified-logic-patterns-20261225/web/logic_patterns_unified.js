/* SPDX-License-Identifier: MIT
 * ScAGI Unified Rattle Logic-Patterns & Coding-Obligation Verifier (JS Mirror)
 *
 * Exact bit-for-bit mirror of:
 *   1. 3-Atom Propositional Core (8 rows, 65,536 exhaustive pairs; exact packed-u16 SHA-256
 *      digest d56646f2fa08414494e5af8b3eff00d0522d5eab500e8bc1b795fc9e7cdfa439).
 *   2. 4-Atom Coding-Guard Extension (16 rows, 4 boolean conditions P,Q,R,S; exact ABI
 *      logic_pattern_receipt_4(p, c) = 65536 * status + countermask, malformed = 196608).
 *   3. Unified Coding-Obligation Verifiers:
 *      - verifyGuardEntailment(guardMask, obligationMask)
 *      - verifyBranchRefactorEquiv(oldMask, newMask)
 *      - verifyAuthFailClosed(admitMask, authorizedMask)
 *      - unifiedFormalVsInformalVerdict(p, c, heuristicScore)
 *
 * Strictly separates formal deductive validity (truth-table countermodels) from heuristic
 * informal-fallacy matching. A valid form can still have false premises; a heuristic score
 * can never alter a formal deductive verdict.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.RattleLogicPatterns = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const STATUS_NAMES = ['INVALID', 'VALID', 'VALID_VACUOUS', 'MALFORMED'];

  // 3-atom truth tables (bits 0..7 for (P=i%2, Q=(i>>1)%2, R=(i>>2)%2))
  const ATOM3 = { P: 0xAA, Q: 0xCC, R: 0xF0 };
  // 4-atom truth tables (bits 0..15 for (P=i%2, Q=(i>>1)%2, R=(i>>2)%2, S=(i>>3)%2))
  const ATOM4 = { P: 0xAAAA, Q: 0xCCCC, R: 0xF0F0, S: 0xFF00 };

  function isIntInRange(x, hi) {
    return typeof x === 'number' && Number.isInteger(x) && x >= 0 && x <= hi;
  }

  // Exact 3-atom ABI matching Dot's spec & Rattle logic_pattern_receipt(p, c)
  function logicPatternReceipt3(p, c) {
    if (!isIntInRange(p, 255) || !isIntInRange(c, 255)) return 768;
    const bad = p & (~c & 0xFF);
    if (bad !== 0) return bad;
    if (p === 0) return 512;
    return 256;
  }

  // Exact 4-atom coding-guard ABI matching Rattle logic_pattern_receipt_4(p, c)
  function logicPatternReceipt4(p, c) {
    if (!isIntInRange(p, 65535) || !isIntInRange(c, 65535)) return 196608;
    const bad = p & (~c & 0xFFFF);
    if (bad !== 0) return bad;
    if (p === 0) return 131072;
    return 65536;
  }

  function decodeReceipt3(rc) {
    const status = Math.floor(rc / 256);
    const counterMask = rc % 256;
    const countermodels = [];
    if (status === 0) {
      for (let i = 0; i < 8; i++) {
        if ((counterMask >> i) & 1) {
          countermodels.push({ row: i, P: !!(i & 1), Q: !!((i >> 1) & 1), R: !!((i >> 2) & 1) });
        }
      }
    }
    return { receipt: rc, status, statusName: STATUS_NAMES[status] || 'UNKNOWN', counterMask, countermodels };
  }

  function decodeReceipt4(rc, atomLabels) {
    const labels = atomLabels || ['P', 'Q', 'R', 'S'];
    const status = Math.floor(rc / 65536);
    const counterMask = rc % 65536;
    const countermodels = [];
    if (status === 0) {
      for (let i = 0; i < 16; i++) {
        if ((counterMask >> i) & 1) {
          const env = { row: i };
          env[labels[0]] = !!(i & 1);
          env[labels[1]] = !!((i >> 1) & 1);
          env[labels[2]] = !!((i >> 2) & 1);
          env[labels[3]] = !!((i >> 3) & 1);
          countermodels.push(env);
        }
      }
    }
    return { receipt: rc, status, statusName: STATUS_NAMES[status] || 'UNKNOWN', counterMask, countermodels };
  }

  // Unified coding-obligation wrappers (exact mirrors of Rattle functions)
  function verifyGuardEntailment(guardMask, obligationMask) {
    return logicPatternReceipt4(guardMask, obligationMask);
  }

  function verifyBranchRefactorEquiv(oldCondMask, newCondMask) {
    if (!isIntInRange(oldCondMask, 65535) || !isIntInRange(newCondMask, 65535)) return 196608;
    const iffMask = (~(oldCondMask ^ newCondMask)) & 0xFFFF;
    return logicPatternReceipt4(0xFFFF, iffMask);
  }

  function verifyAuthFailClosed(admitMask, authorizedMask) {
    return logicPatternReceipt4(admitMask, authorizedMask);
  }

  function unifiedFormalVsInformalVerdict(p, c, heuristicScore) {
    const rc = logicPatternReceipt3(p, c);
    const capped = isIntInRange(heuristicScore, 100) ? heuristicScore : (heuristicScore > 100 ? 100 : 0);
    // Low 10 bits: exact formal receipt (0..768); high bits (<< 10): heuristic score (0..100)
    // Formal status is strictly invariant to heuristicScore.
    return rc + capped * 1024;
  }

  // Safe recursive-descent propositional formula parser:
  // Supports: ! / ~ / NOT, & / && / AND, | / || / OR, -> / => / IMPLIES, <-> / <=> / IFF, parentheses, T/F/1/0, atoms
  function tokenizeFormula(src) {
    const s = String(src || '');
    const toks = [];
    let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (/\s/.test(ch)) { i++; continue; }
      if (ch === '(' || ch === ')') { toks.push({ t: ch, v: ch }); i++; continue; }
      if (s.startsWith('<->', i) || s.startsWith('<=>', i)) { toks.push({ t: 'IFF', v: '<->' }); i += 3; continue; }
      if (s.startsWith('->', i) || s.startsWith('=>', i)) { toks.push({ t: 'IMP', v: '->' }); i += 2; continue; }
      if (s.startsWith('&&', i) || ch === '&' || ch === '∧') { toks.push({ t: 'AND', v: '&&' }); i += s.startsWith('&&', i) ? 2 : 1; continue; }
      if (s.startsWith('||', i) || ch === '|' || ch === '∨') { toks.push({ t: 'OR', v: '||' }); i += s.startsWith('||', i) ? 2 : 1; continue; }
      if (ch === '!' || ch === '~' || ch === '¬') { toks.push({ t: 'NOT', v: '!' }); i++; continue; }
      if (/[A-Za-z0-9_]/.test(ch)) {
        let j = i;
        while (j < s.length && /[A-Za-z0-9_]/.test(s[j])) j++;
        const w = s.slice(i, j);
        const u = w.toUpperCase();
        if (u === 'NOT') toks.push({ t: 'NOT', v: '!' });
        else if (u === 'AND') toks.push({ t: 'AND', v: '&&' });
        else if (u === 'OR') toks.push({ t: 'OR', v: '||' });
        else if (u === 'IMPLIES') toks.push({ t: 'IMP', v: '->' });
        else if (u === 'IFF') toks.push({ t: 'IFF', v: '<->' });
        else if (u === 'TRUE' || u === 'T' || u === '1') toks.push({ t: 'CONST', v: 1 });
        else if (u === 'FALSE' || u === 'F' || u === '0') toks.push({ t: 'CONST', v: 0 });
        else toks.push({ t: 'ID', v: w });
        i = j;
        continue;
      }
      throw new Error(`Unexpected token '${ch}' at position ${i}`);
    }
    return toks;
  }

  function evalFormulaMask(src, varMap, fullMask) {
    const toks = tokenizeFormula(src);
    if (toks.length === 0) throw new Error('Empty formula');
    if (toks.length > 128) throw new Error('Formula exceeds 128-token bound');
    let pos = 0;
    const peek = () => toks[pos] || null;
    const take = () => toks[pos++];

    function parseIff(d) {
      if (d > 32) throw new Error('Formula nesting exceeds depth 32');
      let lhs = parseImp(d + 1);
      while (peek() && peek().t === 'IFF') {
        take();
        const rhs = parseImp(d + 1);
        lhs = (~(lhs ^ rhs)) & fullMask;
      }
      return lhs;
    }
    function parseImp(d) {
      let lhs = parseOr(d + 1);
      if (peek() && peek().t === 'IMP') {
        take();
        const rhs = parseImp(d + 1); // right-associative
        lhs = ((~lhs) | rhs) & fullMask;
      }
      return lhs;
    }
    function parseOr(d) {
      let lhs = parseAnd(d + 1);
      while (peek() && peek().t === 'OR') {
        take();
        lhs = (lhs | parseAnd(d + 1)) & fullMask;
      }
      return lhs;
    }
    function parseAnd(d) {
      let lhs = parseNot(d + 1);
      while (peek() && peek().t === 'AND') {
        take();
        lhs = (lhs & parseNot(d + 1)) & fullMask;
      }
      return lhs;
    }
    function parseNot(d) {
      if (peek() && peek().t === 'NOT') {
        take();
        return (~parseNot(d + 1)) & fullMask;
      }
      return parseAtom(d + 1);
    }
    function parseAtom(d) {
      const tk = peek();
      if (!tk) throw new Error('Unexpected end of formula');
      if (tk.t === '(') {
        take();
        const val = parseIff(d + 1);
        if (!peek() || peek().t !== ')') throw new Error('Missing closing parenthesis');
        take();
        return val;
      }
      if (tk.t === 'CONST') {
        take();
        return tk.v ? fullMask : 0;
      }
      if (tk.t === 'ID') {
        take();
        if (Object.prototype.hasOwnProperty.call(varMap, tk.v)) return varMap[tk.v];
        const up = tk.v.toUpperCase();
        if (Object.prototype.hasOwnProperty.call(varMap, up)) return varMap[up];
        throw new Error(`Unknown variable '${tk.v}'. Allowed: ${Object.keys(varMap).join(', ')}`);
      }
      throw new Error(`Unexpected token '${tk.v}'`);
    }

    const mask = parseIff(0);
    if (pos !== toks.length) throw new Error(`Unexpected trailing token '${toks[pos].v}'`);
    return mask;
  }

  function evaluatePropositional3(premisesList, conclusionExpr) {
    const premises = (premisesList || []).map(s => String(s).trim()).filter(Boolean);
    if (premises.length > 8) throw new Error('At most 8 premises supported');
    let pMask = 0xFF;
    const premiseMasks = [];
    for (const pr of premises) {
      const m = evalFormulaMask(pr, ATOM3, 0xFF);
      premiseMasks.push({ expr: pr, mask: m });
      pMask &= m;
    }
    const cMask = evalFormulaMask(conclusionExpr, ATOM3, 0xFF);
    const rc = logicPatternReceipt3(pMask, cMask);
    return {
      mode: 'propositional_3atom',
      premiseMask: pMask,
      conclusionMask: cMask,
      premiseMasks,
      conclusionExpr,
      ...decodeReceipt3(rc),
    };
  }

  function evaluateCodingObligation4(kind, exprA, exprB, atomLabels) {
    const labels = (atomLabels && atomLabels.length === 4) ? atomLabels : ['in_bounds', 'non_null', 'authed', 'locked'];
    const varMap = {
      P: ATOM4.P, Q: ATOM4.Q, R: ATOM4.R, S: ATOM4.S,
      [labels[0]]: ATOM4.P, [labels[1]]: ATOM4.Q, [labels[2]]: ATOM4.R, [labels[3]]: ATOM4.S,
    };
    const mA = evalFormulaMask(exprA, varMap, 0xFFFF);
    const mB = evalFormulaMask(exprB, varMap, 0xFFFF);
    let rc;
    if (kind === 'refactor_equiv') rc = verifyBranchRefactorEquiv(mA, mB);
    else if (kind === 'auth_fail_closed') rc = verifyAuthFailClosed(mA, mB);
    else rc = verifyGuardEntailment(mA, mB);
    return {
      mode: 'coding_4atom',
      kind,
      labels,
      maskA: mA,
      maskB: mB,
      ...decodeReceipt4(rc, labels),
    };
  }

  const PRESETS = [
    // Classic formal deductive rules & formal fallacies (3-atom)
    { id: 'mp', group: 'Formal Logic (3-Atom)', name: 'Modus Ponens (Valid)', kind: 'prop3', premises: ['P -> Q', 'P'], conclusion: 'Q', note: 'Classic valid detachment rule: receipt = 256 (VALID).' },
    { id: 'mt', group: 'Formal Logic (3-Atom)', name: 'Modus Tollens (Valid)', kind: 'prop3', premises: ['P -> Q', '!Q'], conclusion: '!P', note: 'Contrapositive elimination: receipt = 256 (VALID).' },
    { id: 'hs', group: 'Formal Logic (3-Atom)', name: 'Hypothetical Syllogism (Valid)', kind: 'prop3', premises: ['P -> Q', 'Q -> R'], conclusion: 'P -> R', note: 'Transitivity of implication across 3 atoms P, Q, R.' },
    { id: 'ds', group: 'Formal Logic (3-Atom)', name: 'Disjunctive Syllogism (Valid)', kind: 'prop3', premises: ['P || Q', '!P'], conclusion: 'Q', note: 'Elimination of false disjunct.' },
    { id: 'ac', group: 'Formal Fallacies (3-Atom)', name: 'Affirming the Consequent (Invalid)', kind: 'prop3', premises: ['P -> Q', 'Q'], conclusion: 'P', note: 'Formal fallacy! Countermodels: P=false, Q=true (receipt = 68, mask 0x44).' },
    { id: 'da', group: 'Formal Fallacies (3-Atom)', name: 'Denying the Antecedent (Invalid)', kind: 'prop3', premises: ['P -> Q', '!P'], conclusion: '!Q', note: 'Formal fallacy! Countermodels: P=false, Q=true (receipt = 68, mask 0x44).' },
    { id: 'ad', group: 'Formal Fallacies (3-Atom)', name: 'Affirming a Disjunct (Invalid)', kind: 'prop3', premises: ['P || Q', 'P'], conclusion: '!Q', note: 'Confuses inclusive OR with exclusive XOR; countermodel P=true, Q=true.' },
    { id: 'vac', group: 'Formal Edge Cases (3-Atom)', name: 'Contradictory Premises (Valid Vacuous)', kind: 'prop3', premises: ['P', '!P'], conclusion: 'Q', note: 'Ex falso quodlibet: premiseMask = 0 -> receipt = 512 (VALID_VACUOUS), flagged separately from sound validity!' },

    // Unified Coding-Obligation Verifier (4-atom)
    { id: 'code_guard_ok', group: 'Unified Coding Guards (4-Atom)', name: 'Safe Buffer Write Guard (Valid)', kind: 'guard', labels: ['in_bounds', 'non_null', 'aligned', 'init'], exprA: 'in_bounds && non_null && aligned && init', exprB: 'in_bounds && non_null', note: 'Caller preconditions strictly entail callee memory-safety obligation (receipt = 65536).' },
    { id: 'code_guard_bug', group: 'Unified Coding Guards (4-Atom)', name: 'Buggy OR-Guard Affirming Consequent (Invalid)', kind: 'guard', labels: ['in_bounds', 'non_null', 'aligned', 'init'], exprA: '(in_bounds -> non_null) && non_null', exprB: 'in_bounds', note: 'Classic coding fallacy: checking non_null does NOT prove in_bounds! Returns exact failing state rows.' },
    { id: 'code_demorgan_ok', group: 'Unified Coding Guards (4-Atom)', name: 'De Morgan Branch Refactor (Valid Equiv)', kind: 'refactor_equiv', labels: ['in_bounds', 'non_null', 'authed', 'locked'], exprA: '!(authed && locked)', exprB: '!authed || !locked', note: 'Proves refactored branch condition is bit-identical across all 16 boolean flag states.' },
    { id: 'code_demorgan_bug', group: 'Unified Coding Guards (4-Atom)', name: 'Buggy De Morgan Refactor (Invalid Equiv)', kind: 'refactor_equiv', labels: ['in_bounds', 'non_null', 'authed', 'locked'], exprA: '!(authed && locked)', exprB: '!authed && !locked', note: 'Catches common refactor bug immediately and prints the exact state rows where old != new.' },
    { id: 'code_auth_ok', group: 'Unified Coding Guards (4-Atom)', name: 'Fail-Closed Auth Gate (Valid)', kind: 'auth_fail_closed', labels: ['is_admin', 'has_token', 'mfa_ok', 'revoked'], exprA: 'has_token && mfa_ok && !revoked', exprB: 'has_token && !revoked', note: 'Every admitted request satisfies the non-revoked token policy across all 16 states.' },
    { id: 'code_auth_bypass', group: 'Unified Coding Guards (4-Atom)', name: 'Auth Bypass Bug: Revoked Admin Leak (Invalid)', kind: 'auth_fail_closed', labels: ['is_admin', 'has_token', 'mfa_ok', 'revoked'], exprA: 'is_admin || (has_token && !revoked)', exprB: 'has_token && !revoked', note: 'Catches fail-open bypass! Exact countermodels include is_admin=true, revoked=true, has_token=false.' },
  ];

  return {
    STATUS_NAMES,
    ATOM3,
    ATOM4,
    PRESETS,
    logicPatternReceipt3,
    logicPatternReceipt4,
    decodeReceipt3,
    decodeReceipt4,
    verifyGuardEntailment,
    verifyBranchRefactorEquiv,
    verifyAuthFailClosed,
    unifiedFormalVsInformalVerdict,
    evalFormulaMask,
    evaluatePropositional3,
    evaluateCodingObligation4,
  };
});
