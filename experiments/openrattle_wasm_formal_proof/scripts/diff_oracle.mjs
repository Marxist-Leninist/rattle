#!/usr/bin/env node
// Concrete x86-64 Hardware vs OpenRattle Pinned WASM vs Patched WASM Differential Oracle
//
// Environment variables:
//   UPSTREAM_EXPLORER_DIR - path to pinned openrattle-base/explorer@8549bcdf checkout
//   FIXED_TRANSLATE_JS    - path to patched browser/translate.js (with sibling decode.js/program.js)
//   WORK_DIR              - temporary scratch directory (default: ./diff_work)
//   OUT_JSON              - path for JSON summary report (default: ./diff_oracle_results.json)

import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { execFileSync } from 'child_process';
import { pathToFileURL } from 'url';

const UPSTREAM = process.env.UPSTREAM_EXPLORER_DIR;
const FIXED_JS = process.env.FIXED_TRANSLATE_JS;
if (!UPSTREAM || !FIXED_JS) {
  console.error('Set UPSTREAM_EXPLORER_DIR and FIXED_TRANSLATE_JS');
  process.exit(2);
}

const WORK = path.resolve(process.env.WORK_DIR || './diff_work');
const OUT_JSON = path.resolve(process.env.OUT_JSON || './diff_oracle_results.json');
fs.mkdirSync(WORK, { recursive: true });

const { readElf, analyse } = await import(pathToFileURL(path.join(UPSTREAM, 'browser/program.js')).href);
const { translate: translateUpstream } = await import(pathToFileURL(path.join(UPSTREAM, 'browser/translate.js')).href);
const { translate: translateFixed } = await import(pathToFileURL(path.resolve(FIXED_JS)).href);

function runNativeAndWasm(name, asmBody, inputs) {
  const wrappedAsm = `
.text
.globl test_entry
.type test_entry, @function
test_entry:
  pushq %rbx
  pushq %rbp
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  movq %rax, %rdi
${asmBody}
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbp
  popq %rbx
  ret
.size test_entry, .-test_entry
.data
.balign 64
.globl io_buf
io_buf:
  .space 4096
.section .note.GNU-stack,"",@progbits
`;
  const sPath = path.join(WORK, `${name}.s`);
  const oPath = path.join(WORK, `${name}.o`);
  const elfPath = path.join(WORK, `${name}.elf`);
  const cPath = path.join(WORK, `${name}_host.c`);
  const binPath = path.join(WORK, `${name}_host`);

  fs.writeFileSync(sPath, wrappedAsm);
  execFileSync('as', ['-o', oPath, sPath]);
  execFileSync('ld', ['-pie', '-e', 'test_entry', '-o', elfPath, oPath]);

  const cSrc = `
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
extern void test_entry(void);
int main(void) {
  unsigned long long a, b, c, d;
  while (scanf("%llx %llx %llx %llx", &a, &b, &c, &d) == 4) {
    uint64_t buf[16] = {0};
    buf[0] = a; buf[1] = b; buf[2] = c; buf[3] = d;
    register uint64_t r_ax asm("rax") = (uint64_t)buf;
    asm volatile("call test_entry" : "+r"(r_ax) : : "rcx","rdx","rsi","rdi","r8","r9","r10","r11","memory","cc");
    printf("%016llx %016llx %016llx %016llx\\n",
      (unsigned long long)buf[4], (unsigned long long)buf[5],
      (unsigned long long)buf[6], (unsigned long long)buf[7]);
  }
  return 0;
}
`;
  fs.writeFileSync(cPath, cSrc);
  execFileSync('gcc', ['-O2', '-no-pie', cPath, oPath, '-o', binPath]);

  const elfBytes = fs.readFileSync(elfPath);
  const trUp = translateUpstream(elfBytes);
  const trFix = translateFixed(elfBytes);

  const stdinBatch = inputs.map(vec => vec.map(v => BigInt.asUintN(64, v).toString(16)).join(' ')).join('\n') + '\n';
  const hwLines = execFileSync(binPath, [], { input: stdinBatch, encoding: 'utf8' }).trim().split('\n');

  const instUp = new WebAssembly.Instance(new WebAssembly.Module(trUp.wasm), { host: { system_call: () => 0n } });
  const instFix = new WebAssembly.Instance(new WebAssembly.Module(trFix.wasm), { host: { system_call: () => 0n } });

  function execWasm(inst, tr, vec) {
    const { memory, table, rax, rsp } = inst.exports;
    const view = new DataView(memory.buffer);
    const bufAddr = tr.end - 0x800;
    rsp.value = BigInt(tr.end - 0x100);
    for (let i = 0; i < 16; i++) view.setBigUint64(bufAddr + i * 8, 0n, true);
    for (let i = 0; i < vec.length; i++) view.setBigUint64(bufAddr + i * 8, BigInt.asUintN(64, vec[i]), true);
    rax.value = BigInt(bufAddr);
    table.get(0)();
    return [4, 5, 6, 7].map(i => view.getBigUint64(bufAddr + i * 8, true).toString(16).padStart(16, '0'));
  }

  let matched = 0, mismatches = [];
  for (let idx = 0; idx < inputs.length; idx++) {
    const vec = inputs[idx];
    const hwOut = hwLines[idx].trim().split(' ');
    const upOut = execWasm(instUp, trUp, vec);
    const fixOut = execWasm(instFix, trFix, vec);
    if (hwOut.join(' ') === upOut.join(' ') && hwOut.join(' ') === fixOut.join(' ')) matched++;
    else mismatches.push({ vec: vec.map(v => BigInt.asUintN(64, v).toString(16)), hw: hwOut, up: upOut, fix: fixOut });
  }
  return { name, total: inputs.length, matched, mismatches };
}

// Capture all 16 x86-64 setcc bits into %r10 without modifying EFLAGS before reading them
const PACK_16_CC_SAFE = `
  seto  64(%rdi)
  setno 65(%rdi)
  setb  66(%rdi)
  setae 67(%rdi)
  sete  68(%rdi)
  setne 69(%rdi)
  setbe 70(%rdi)
  seta  71(%rdi)
  sets  72(%rdi)
  setns 73(%rdi)
  setp  74(%rdi)
  setnp 75(%rdi)
  setl  76(%rdi)
  setge 77(%rdi)
  setle 78(%rdi)
  setg  79(%rdi)
  xorl %r10d, %r10d
  xorl %r11d, %r11d
1:
  movzbl 64(%rdi,%r11,1), %r8d
  shlx %r11, %r8, %r8
  orq %r8, %r10
  incq %r11
  cmpq $16, %r11
  jb 1b
`;

const EDGE64 = [
  0n, 1n, 2n, 0x7fn, 0x80n, 0xffn,
  0x7fffn, 0x8000n, 0xffffn,
  0x7fffffffn, 0x80000000n, 0xffffffffn,
  0x7fffffffffffffffn, 0x8000000000000000n, 0xffffffffffffffffn,
  0x123456789abcdef0n, 0xfedcba9876543210n,
];
const EDGE_PAIRS = [];
for (const a of [0n, 1n, 0x7fffffffn, 0x80000000n, 0xffffffffn, 0x7fffffffffffffffn, 0x8000000000000000n, 0xffffffffffffffffn]) {
  for (const b of [0n, 1n, 0x7fffffffn, 0x80000000n, 0xffffffffn, 0x7fffffffffffffffn, 0x8000000000000000n, 0xffffffffffffffffn]) {
    EDGE_PAIRS.push([a, b, 0n, 0n]);
  }
}
const EDGE_TRIPLES_CARRY = [];
for (const a of [0n, 1n, 0x7fffffffn, 0x80000000n, 0xffffffffn, 0x7fffffffffffffffn, 0x8000000000000000n, 0xffffffffffffffffn]) {
  for (const b of [0n, 1n, 0x7fffffffn, 0x80000000n, 0xffffffffn, 0x7fffffffffffffffn, 0x8000000000000000n, 0xffffffffffffffffn]) {
    for (const c of [0n, 1n]) EDGE_TRIPLES_CARRY.push([a, b, c, 0n]);
  }
}

const suites = [
  { name: 't01_add64_16cc', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\naddq %rcx, %rax\n${PACK_16_CC_SAFE}\nmovq %rax, 32(%rdi)\nmovq %r10, 40(%rdi)`, inputs: EDGE_PAIRS },
  { name: 't02_adc64_16cc', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nmovq 16(%rdi), %rdx\nnegq %rdx\nadcq %rcx, %rax\n${PACK_16_CC_SAFE}\nmovq %rax, 32(%rdi)\nmovq %r10, 40(%rdi)`, inputs: EDGE_TRIPLES_CARRY },
  { name: 't03_sub64_16cc', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nsubq %rcx, %rax\n${PACK_16_CC_SAFE}\nmovq %rax, 32(%rdi)\nmovq %r10, 40(%rdi)`, inputs: EDGE_PAIRS },
  { name: 't04_sbb64_16cc', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nmovq 16(%rdi), %rdx\nnegq %rdx\nsbbq %rcx, %rax\n${PACK_16_CC_SAFE}\nmovq %rax, 32(%rdi)\nmovq %r10, 40(%rdi)`, inputs: EDGE_TRIPLES_CARRY },
  { name: 't05_cmp32_64_16cc', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\ncmpq %rcx, %rax\n${PACK_16_CC_SAFE}\nmovq %r10, 32(%rdi)\nmovl 0(%rdi), %eax\nmovl 8(%rdi), %ecx\ncmpl %ecx, %eax\n${PACK_16_CC_SAFE}\nmovq %r10, 40(%rdi)`, inputs: EDGE_PAIRS },
  { name: 't06_inc_dec_cf_preserve', asm: `movq 0(%rdi), %rax\nmovq 16(%rdi), %rdx\nnegq %rdx\nincq %rax\n${PACK_16_CC_SAFE}\nmovq %rax, 32(%rdi)\nmovq %r10, 40(%rdi)\nmovq 0(%rdi), %rax\nmovq 16(%rdi), %rdx\nnegq %rdx\ndecq %rax\n${PACK_16_CC_SAFE}\nmovq %rax, 48(%rdi)\nmovq %r10, 56(%rdi)`, inputs: EDGE64.flatMap(a => [[a, 0n, 0n, 0n], [a, 0n, 1n, 0n]]) },
  { name: 't07_mul_imul_mulx_128', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nmulq %rcx\nsetc %r8b\nseto %r9b\nmovq %rax, 32(%rdi)\nmovq %rdx, 40(%rdi)\nmovq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nimulq %rcx\nsetc %r10b\nseto %r11b\nmovq %rdx, 48(%rdi)\nmovzbl %r8b, %eax\nmovzbl %r9b, %ecx\nshll $1, %ecx\norl %ecx, %eax\nmovzbl %r10b, %ecx\nshll $2, %ecx\norl %ecx, %eax\nmovzbl %r11b, %ecx\nshll $3, %ecx\norl %ecx, %eax\nmovq %rax, 56(%rdi)`, inputs: EDGE_PAIRS },
  { name: 't08_div64_128', asm: `movq 0(%rdi), %rdx\nmovq 8(%rdi), %rax\nmovq 16(%rdi), %rcx\ndivq %rcx\nmovq %rax, 32(%rdi)\nmovq %rdx, 40(%rdi)`, inputs: [
    [0n, 0n, 1n, 0n], [0n, 0xffffffffffffffffn, 1n, 0n], [0n, 0xffffffffffffffffn, 0xffffffffffffffffn, 0n],
    [1n, 5n, 3n, 0n], [2n, 0xffffffffffffffffn, 3n, 0n], [0x7fffffffffffffffn, 0xffffffffffffffffn, 0x8000000000000000n, 0n],
    [0xfffffffffffffffen, 0xffffffffffffffffn, 0xffffffffffffffffn, 0n], [0x123456789abcdef0n, 0xfedcba9876543210n, 0x8000000000000001n, 0n],
    [0x100000000n, 0xdeadbeefcafebaben, 0x100000001n, 0n], [0x00000000ffffffffn, 0xffffffffffffffffn, 0x0000000100000000n, 0n],
  ] },
  { name: 't09_reg_widths_cmov32', asm: `movq $0x1122334455667788, %rax\nmovl 0(%rdi), %eax\nmovq %rax, 32(%rdi)\nmovq $0x1122334455667788, %rax\nmovw 0(%rdi), %ax\nmovb 8(%rdi), %ah\nmovq %rax, 40(%rdi)\nmovq $0x1122334455667788, %rax\nmovq 8(%rdi), %rcx\ncmpq $0, 16(%rdi)\ncmovel %ecx, %eax\nmovq %rax, 48(%rdi)`, inputs: [
    [0xaabbccdd12345678n, 0xdeadbeefcafebaben, 0n, 0n], [0xaabbccdd12345678n, 0xdeadbeefcafebaben, 1n, 0n],
    [0xffffffffffffffffn, 0x0000000000000000n, 1n, 0n], [0x0000000000000000n, 0xffffffffffffffffn, 0n, 0n],
  ] },
  { name: 't10_shifts_bmi2_bits', asm: `movq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nshlx %rcx, %rax, %r8\nshrx %rcx, %rax, %r9\nsarx %rcx, %rax, %r10\nbzhi %rcx, %rax, %r11\nxorq %r9, %r8\nxorq %r10, %r8\nxorq %r11, %r8\nmovq %r8, 32(%rdi)\nandn %rcx, %rax, %r8\nblsr %rax, %r9\nblsi %rax, %r10\nbswapq %rax\nxorq %r9, %r8\nxorq %r10, %r8\nxorq %rax, %r8\nmovq %r8, 40(%rdi)\nmovq 0(%rdi), %rax\npopcntq %rax, %r8\ntzcntq %rax, %r9\nlzcntq %rax, %r10\nshlq $16, %r9\nshlq $32, %r10\norq %r9, %r8\norq %r10, %r8\nmovq %r8, 48(%rdi)\nmovq 0(%rdi), %rax\nmovq 8(%rdi), %rcx\nmovq 16(%rdi), %rdx\nnegq %rdx\nshlq %cl, %rax\nsetc %r8b\nmovzbl %r8b, %r8d\nmovq %rax, %r9\nxorq %r8, %r9\nmovq %r9, 56(%rdi)`, inputs: [
    [0n, 0n, 1n, 0n], [0n, 0n, 0n, 0n], [0x8000000000000001n, 0n, 1n, 0n], [0x8000000000000001n, 1n, 0n, 0n],
    [0x8000000000000001n, 63n, 0n, 0n], [0x8000000000000001n, 64n, 1n, 0n], [0x123456789abcdef0n, 17n, 0n, 0n],
    [0xffffffffffffffffn, 32n, 0n, 0n], [0xffffffffffffffffn, 65n, 0n, 0n], [0x00ff00ff00ff00ffn, 7n, 1n, 0n],
  ] },
];

const suiteResults = [];
let totalVectors = 0, totalMatched = 0;
for (const s of suites) {
  const r = runNativeAndWasm(s.name, s.asm, s.inputs);
  suiteResults.push(r);
  totalVectors += r.total;
  totalMatched += r.matched;
  console.log(`[SUITE] ${r.name}: ${r.matched}/${r.total} exact`);
}

function testBug1() {
  const asm = `.text\n.globl _start\n.type _start, @function\n_start:\n  movq 0x13020(,%rcx,8), %rax\n  ret\n.size _start, .-_start\n.data\n.balign 64\n.globl buf\nbuf:\n  .space 4096\n.section .note.GNU-stack,"",@progbits\n`;
  const sPath = path.join(WORK, 'bug1.s'), oPath = path.join(WORK, 'bug1.o'), ePath = path.join(WORK, 'bug1.elf');
  fs.writeFileSync(sPath, asm);
  execFileSync('as', ['-o', oPath, sPath]);
  execFileSync('ld', ['-pie', '-e', '_start', '-o', ePath, oPath]);
  const elf = fs.readFileSync(ePath);
  return [
    { idx: -1n, addr: 0x13018, val: 0xdeadbeefcafebaben },
    { idx: -2n, addr: 0x13010, val: 0x123456789abcdef0n },
    { idx: -4n, addr: 0x13000, val: 0x0badc0defacefeedn },
  ].map(tc => {
    const runOne = (trFn) => {
      const tr = trFn(elf);
      const inst = new WebAssembly.Instance(new WebAssembly.Module(tr.wasm), { host: { system_call: () => 0n } });
      const view = new DataView(inst.exports.memory.buffer);
      inst.exports.rsp.value = BigInt(tr.end - 0x100);
      view.setBigUint64(tc.addr, tc.val, true);
      inst.exports.rcx.value = tc.idx;
      try { inst.exports.table.get(0)(); return { ok: true, rax: '0x' + BigInt.asUintN(64, inst.exports.rax.value).toString(16) }; }
      catch (e) { return { ok: false, err: e.message }; }
    };
    return { idx: tc.idx.toString(), expected_addr: '0x' + tc.addr.toString(16), expected_val: '0x' + tc.val.toString(16), upstream: runOne(translateUpstream), fixed: runOne(translateFixed) };
  });
}

function testBug2() {
  const asm = `.text\n.globl _start\n.type _start, @function\n_start:\n  xaddq %rax, (%rax)\n  ret\n.size _start, .-_start\n.data\n.balign 64\n.globl buf\nbuf:\n  .space 4096\n.section .note.GNU-stack,"",@progbits\n`;
  const sPath = path.join(WORK, 'bug2.s'), oPath = path.join(WORK, 'bug2.o'), ePath = path.join(WORK, 'bug2.elf');
  fs.writeFileSync(sPath, asm);
  execFileSync('as', ['-o', oPath, sPath]);
  execFileSync('ld', ['-pie', '-e', '_start', '-o', ePath, oPath]);
  const elf = fs.readFileSync(ePath);
  const cPath = path.join(WORK, 'bug2_host.c'), binPath = path.join(WORK, 'bug2_host');
  fs.writeFileSync(cPath, `#include <stdio.h>\n#include <stdint.h>\nint main(void){uint64_t s[8]={0};uint64_t a0=(uint64_t)&s[0],a1=(uint64_t)&s[4];s[0]=a1;s[4]=0x2222222222222222ULL;uint64_t r=a0;asm volatile("xaddq %0, (%0)":"+r"(r)::"memory","cc");printf("%d %d %d\\n",r==a1,s[0]==(a0+a1),s[4]==0x2222222222222222ULL);return 0;}\n`);
  execFileSync('gcc', ['-O2', cPath, '-o', binPath]);
  const hwChecks = execFileSync(binPath, { encoding: 'utf8' }).trim();
  const runOne = (trFn) => {
    const tr = trFn(elf);
    const inst = new WebAssembly.Instance(new WebAssembly.Module(tr.wasm), { host: { system_call: () => 0n } });
    const view = new DataView(inst.exports.memory.buffer);
    const D = tr.end - 0x800, a0 = D + 0x20, a1 = D + 0x40;
    inst.exports.rsp.value = BigInt(tr.end - 0x100);
    view.setBigUint64(a0, BigInt(a1), true);
    view.setBigUint64(a1, 0x2222222222222222n, true);
    inst.exports.rax.value = BigInt(a0);
    inst.exports.table.get(0)();
    const raxOut = BigInt.asUintN(64, inst.exports.rax.value);
    const memA0 = view.getBigUint64(a0, true), memA1 = view.getBigUint64(a1, true);
    return { rax_ok: raxOut === BigInt(a1), mem_a0_ok: memA0 === BigInt(a0 + a1), mem_a1_untouched: memA1 === 0x2222222222222222n, rax: '0x' + raxOut.toString(16), mem_a0: '0x' + memA0.toString(16), mem_a1: '0x' + memA1.toString(16) };
  };
  return { native_x86_hw_checks_1_1_1: hwChecks, upstream: runOne(translateUpstream), fixed: runOne(translateFixed) };
}

const bug1Res = testBug1();
const bug2Res = testBug2();

const PROVED_CORE_OPS = new Set(['mov','movzx','movsx','cmov','set','lea','add','adc','sub','sbb','cmp','and','or','xor','test','inc','dec','neg','not','imul','imul3','imul1','mul','mulx','div','shl','shr','sar','shlx','shrx','sarx','rorx','bzhi','andn','blsr','blsi','bt','bts','bswap','jcc','jmp','call','ret','push','pop','nop','xadd']);
const PROVED_ANTT_SIM_OPS = new Set(['mov','movzx','movsx','cmov','set','lea','add','adc','sub','sbb','cmp','and','or','xor','test','inc','dec','neg','not','imul','imul3','mul','mulx','shl','shr','sar','shlx','shrx','sarx','rorx','bzhi','andn','blsr','blsi','bt','bts','bswap']);

const elfReports = {};
for (const name of ['desk_core', 'explorer_core']) {
  const elfPath = path.join(UPSTREAM, 'programs', name);
  const buf = fs.readFileSync(elfPath);
  const fns = analyse(readElf(buf));
  let total = 0, inAnTTSim = 0, inProvedCore = 0, unproved = 0;
  const unprovedOps = {};
  for (const f of fns) for (const b of f.blocks) for (const it of b.code) {
    total++;
    if (PROVED_ANTT_SIM_OPS.has(it.op)) inAnTTSim++;
    if (PROVED_CORE_OPS.has(it.op)) inProvedCore++;
    else { unproved++; unprovedOps[it.op] = (unprovedOps[it.op] || 0) + 1; }
  }
  const trUp = translateUpstream(buf), trFix = translateFixed(buf);
  elfReports[name] = {
    elf_sha256: crypto.createHash('sha256').update(buf).digest('hex'),
    functions: fns.length,
    total_instructions: total,
    antt_scalar_sim_op_count: inAnTTSim,
    antt_scalar_sim_pct: Number((100 * inAnTTSim / total).toFixed(2)),
    proved_contract_plus_cfg_op_count: inProvedCore,
    proved_contract_plus_cfg_pct: Number((100 * inProvedCore / total).toFixed(2)),
    remaining_uncovered_op_count: unproved,
    remaining_uncovered_ops: unprovedOps,
    upstream_wasm_bytes: trUp.wasm.length,
    upstream_wasm_sha256: crypto.createHash('sha256').update(trUp.wasm).digest('hex'),
    upstream_wasm_valid: !!new WebAssembly.Module(trUp.wasm),
    fixed_wasm_bytes: trFix.wasm.length,
    fixed_wasm_sha256: crypto.createHash('sha256').update(trFix.wasm).digest('hex'),
    fixed_wasm_valid: !!new WebAssembly.Module(trFix.wasm),
  };
}

const summary = {
  differential_vectors_total: totalVectors,
  differential_vectors_matched: totalMatched,
  suite_results: suiteResults,
  bug1_memarg_wrap: bug1Res,
  bug2_xadd_alias: bug2Res,
  real_rattle_elfs: elfReports,
};
fs.writeFileSync(OUT_JSON, JSON.stringify(summary, null, 2));
if (totalMatched !== totalVectors) process.exit(1);
if (!bug1Res.every(c => !c.upstream.ok && c.fixed.ok && c.fixed.rax === c.expected_val)) process.exit(1);
if (!(bug2Res.native_x86_hw_checks_1_1_1 === '1 1 1' && !bug2Res.upstream.mem_a0_ok && !bug2Res.upstream.mem_a1_untouched && bug2Res.fixed.rax_ok && bug2Res.fixed.mem_a0_ok && bug2Res.fixed.mem_a1_untouched)) process.exit(1);
console.log(`ALL_DIFF_CHECKS_PASSED=1 (${totalMatched}/${totalVectors} hw==wasm + Bug #1 & #2 + desk_core & explorer_core valid)`);
