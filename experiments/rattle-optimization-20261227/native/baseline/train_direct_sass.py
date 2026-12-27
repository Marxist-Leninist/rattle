#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Complete small-model training with existing Rattle-emitted sm_75 cubins.

The Rattle arm calls only CUDA driver operations and mode0/mode3/mode12 for
numerical forward, loss, backward and SGD. CPU NumPy creates fixed inputs and
independent references; it does not update the Rattle arm's weights.
"""
from pathlib import Path
import argparse
import ctypes as C
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

PINNED = {
    'mode0.cubin': '3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a',
    'mode3.cubin': '2960b9610a4597aa86b6821eaf84d4baa7e47974f4bed88e1f10753d1272aeb0',
    'mode12.cubin': 'e04c6e9f4e74410cc192c0e2adb7b6ed277df148282879cb695a121817014702',
}
CASES = [(64, 16, 4), (128, 32, 4), (256, 64, 4)]
SEEDS = [101, 202, 303]
TOLERANCES = {
    'prediction_atol': 2e-5, 'prediction_rtol': 5e-4,
    'loss_atol': 2e-5, 'loss_rtol': 5e-4,
    'gradient_atol': 2e-5, 'gradient_rtol': 5e-4,
    'parameter_atol': 2e-5, 'parameter_rtol': 5e-4,
    'final_parameter_max_abs': 2e-4,
    'final_loss_atol': 2e-5, 'final_loss_rtol': 5e-3,
    'max_final_to_initial_heldout_loss': 0.1,
    'minimum_weight_change_l2': 0.1,
    'finite_difference_max_abs': 1e-7,
    'wrong_update_min_loss_ratio': 2.0,
}
CANARY = np.float32(12345.125)
GUARD = 32


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    def serializable(value):
        if isinstance(value, float) and not math.isfinite(value):
            return 'nonfinite:' + str(value)
        if isinstance(value, dict):
            return {k:serializable(v) for k,v in value.items()}
        if isinstance(value, (list,tuple)):
            return [serializable(v) for v in value]
        return value
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(serializable(obj), indent=2, allow_nan=False) + '\n')
    temp.replace(path)


class Buffer:
    def __init__(self, driver, shape, data=None):
        self.driver, self.shape = driver, tuple(shape)
        self.size = math.prod(shape)
        self.base = C.c_uint64()
        driver.check(driver.cu.cuMemAlloc_v2(C.byref(self.base), (self.size + 2 * GUARD) * 4), 'cuMemAlloc')
        self.ptr = self.base.value + GUARD * 4
        driver.buffers.append(self)
        host = np.full(self.size + 2 * GUARD, CANARY, dtype=np.float32)
        host[GUARD:GUARD+self.size] = 0 if data is None else np.asarray(data, dtype=np.float32).reshape(-1)
        driver.check(driver.cu.cuMemcpyHtoD_v2(self.base, C.c_void_p(host.ctypes.data), host.nbytes), 'upload guarded buffer')
        driver.check(driver.cu.cuCtxSynchronize(), 'finish pageable upload before private stream')

    def upload(self, data):
        data = np.ascontiguousarray(data, dtype=np.float32).reshape(-1)
        require(data.size == self.size, 'Wrong upload shape')
        self.driver.check(self.driver.cu.cuMemcpyHtoD_v2(self.ptr, C.c_void_p(data.ctypes.data), data.nbytes), 'upload values')
        self.driver.check(self.driver.cu.cuCtxSynchronize(), 'finish pageable upload before private stream')

    def read(self):
        self.driver.sync()
        arr = np.empty(self.shape, dtype=np.float32)
        self.driver.check(self.driver.cu.cuMemcpyDtoH_v2(C.c_void_p(arr.ctypes.data), self.ptr, arr.nbytes), 'download values')
        return arr

    def canaries_ok(self):
        arr = np.empty(self.size + 2*GUARD, dtype=np.float32)
        self.driver.check(self.driver.cu.cuMemcpyDtoH_v2(C.c_void_p(arr.ctypes.data), self.base, arr.nbytes), 'download canaries')
        return bool(np.all(arr[:GUARD] == CANARY) and np.all(arr[-GUARD:] == CANARY))


class Driver:
    def __init__(self, directory):
        self.buffers, self.modules, self.kernel, self.calls = [], [], {}, {}
        self.cu = C.CDLL('libcuda.so.1')
        u64, u32, ptr = C.c_uint64, C.c_uint, C.c_void_p
        signatures = {
            'cuInit': ([u32], C.c_int),
            'cuDeviceGet': ([C.POINTER(C.c_int), C.c_int], C.c_int),
            'cuDevicePrimaryCtxRetain': ([C.POINTER(ptr), C.c_int], C.c_int),
            'cuCtxSetCurrent': ([ptr], C.c_int),
            'cuCtxSynchronize': ([], C.c_int),
            'cuDevicePrimaryCtxRelease_v2': ([C.c_int], C.c_int),
            'cuStreamCreate': ([C.POINTER(ptr), u32], C.c_int),
            'cuStreamSynchronize': ([ptr], C.c_int),
            'cuStreamDestroy_v2': ([ptr], C.c_int),
            'cuModuleLoadData': ([C.POINTER(ptr), ptr], C.c_int),
            'cuModuleGetFunction': ([C.POINTER(ptr), ptr, C.c_char_p], C.c_int),
            'cuModuleUnload': ([ptr], C.c_int),
            'cuMemAlloc_v2': ([C.POINTER(u64), C.c_size_t], C.c_int),
            'cuMemFree_v2': ([u64], C.c_int),
            'cuMemcpyHtoD_v2': ([u64, ptr, C.c_size_t], C.c_int),
            'cuMemcpyDtoH_v2': ([ptr, u64, C.c_size_t], C.c_int),
            'cuLaunchKernel': ([ptr, u32, u32, u32, u32, u32, u32, u32, ptr, C.POINTER(ptr), C.POINTER(ptr)], C.c_int),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.cu, name); fn.argtypes, fn.restype = args, result
        self.check(self.cu.cuInit(0), 'cuInit')
        self.device, self.context, self.stream = C.c_int(), ptr(), ptr()
        self.check(self.cu.cuDeviceGet(C.byref(self.device), 0), 'cuDeviceGet')
        self.check(self.cu.cuDevicePrimaryCtxRetain(C.byref(self.context), self.device), 'primary context retain')
        self.check(self.cu.cuCtxSetCurrent(self.context), 'set current context')
        self.check(self.cu.cuStreamCreate(C.byref(self.stream), 1), 'create private nonblocking stream')
        self.identities = {}
        for filename, expected in PINNED.items():
            raw = (directory / filename).read_bytes()
            require(sha(raw) == expected, 'Pinned cubin mismatch: '+filename)
            image = C.create_string_buffer(raw)
            module, fn = ptr(), ptr()
            self.check(self.cu.cuModuleLoadData(C.byref(module), C.cast(image, ptr)), 'module load '+filename)
            self.modules.append(module)
            self.check(self.cu.cuModuleGetFunction(C.byref(fn), module, b'rgpu_tensor_f32'), 'function lookup')
            mode = int(filename.removeprefix('mode').removesuffix('.cubin'))
            self.kernel[mode] = fn
            self.identities[filename] = {'sha256':sha(raw), 'bytes':len(raw)}

    def check(self, rc, message):
        if rc:
            raise RuntimeError(f'CUDA result {rc}: {message}')

    def sync(self):
        self.check(self.cu.cuStreamSynchronize(self.stream), 'stream synchronize')

    def run(self, mode, dst, x, z, a, b, n):
        require(1 <= n <= 65536, 'Invalid element count')
        if mode == 12:
            require(isinstance(a, int) and 1 <= a <= 1024, 'Invalid matvec K')
            av = C.c_uint32(a)
        else:
            require(math.isfinite(float(a)) and math.isfinite(float(b)), 'Nonfinite scalar')
            av = C.c_float(a)
        values = [C.c_uint64(dst), C.c_uint64(x), C.c_uint64(z), av, C.c_float(b), C.c_uint32(n)]
        arguments = (C.c_void_p * 6)(*[C.cast(C.byref(v), C.c_void_p) for v in values])
        self.check(self.cu.cuLaunchKernel(self.kernel[mode], (n+127)//128, 1, 1, 128, 1, 1, 0, self.stream, arguments, None), 'mode'+str(mode))
        self.calls[str(mode)] = self.calls.get(str(mode), 0) + 1

    def release_buffers(self, start):
        self.sync()
        for buf in reversed(self.buffers[start:]):
            self.check(self.cu.cuMemFree_v2(buf.base), 'free buffer')
        del self.buffers[start:]

    def check_canaries(self):
        self.sync()
        return all(buf.canaries_ok() for buf in self.buffers)

    def close(self):
        errors = []
        try:
            self.release_buffers(0)
        except Exception as exc:
            errors.append(str(exc))
        for mod in reversed(self.modules):
            rc = self.cu.cuModuleUnload(mod)
            if rc: errors.append('module unload '+str(rc))
        rc = self.cu.cuStreamDestroy_v2(self.stream)
        if rc: errors.append('stream destroy '+str(rc))
        rc = self.cu.cuDevicePrimaryCtxRelease_v2(self.device)
        if rc: errors.append('primary context release '+str(rc))
        return errors


def dataset(B, D, O, seed):
    rng = np.random.default_rng(seed)
    teacher = (rng.normal(size=(O, D)) / math.sqrt(D)).astype(np.float32)
    def make(rows):
        x = rng.normal(size=(rows, D)).astype(np.float32)
        x[:, -1] = 1.0
        y = (teacher.astype(np.float64) @ x.astype(np.float64).T + rng.normal(scale=0.02, size=(O, rows))).astype(np.float32)
        return x, y
    x, y = make(B)
    vx, vy = make(2*B)
    initial = (rng.normal(size=(O,D)) * 0.05).astype(np.float32)
    return x, y, vx, vy, initial, teacher


class NativeDataset:
    def __init__(self, driver, x, y):
        self.B, self.D, self.O = len(x), x.shape[1], y.shape[0]
        self.x = Buffer(driver, x.shape, x)
        self.xt = Buffer(driver, x.T.shape, np.ascontiguousarray(x.T))
        self.y = Buffer(driver, y.shape, y)
        self.pred = Buffer(driver, y.shape)
        self.dy = Buffer(driver, y.shape)
        self.terms = Buffer(driver, y.shape)
        self.partial = Buffer(driver, (self.O,))
        self.loss = Buffer(driver, (1,))
        self.ones = Buffer(driver, (max(self.B, self.O),), np.ones(max(self.B, self.O), np.float32))


class NativeModel:
    def __init__(self, driver, data, valid, initial, lr):
        self.driver, self.lr = driver, lr
        self.train = NativeDataset(driver, *data)
        self.valid = NativeDataset(driver, *valid)
        self.weights = [Buffer(driver, initial.shape, initial), Buffer(driver, initial.shape)]
        self.dw = Buffer(driver, initial.shape)
        self.index = 0
        self.initial = initial.copy()
        self.D, self.O = initial.shape[1], initial.shape[0]

    @property
    def weight(self):
        return self.weights[self.index]

    def reset(self):
        self.driver.sync()
        self.index = 0
        self.weights[0].upload(self.initial)

    def forward_loss(self, data):
        d = self.driver
        for j in range(self.O):
            d.run(12, data.pred.ptr+4*j*data.B, data.x.ptr, self.weight.ptr+4*j*self.D, self.D, 0.0, data.B)
        d.run(3, data.terms.ptr, data.pred.ptr, data.y.ptr, 1.0/(data.B*self.O), 0.0, data.B*self.O)
        d.run(12, data.partial.ptr, data.terms.ptr, data.ones.ptr, data.B, 0.0, self.O)
        d.run(12, data.loss.ptr, data.partial.ptr, data.ones.ptr, self.O, 0.0, 1)

    def step(self, lr=None):
        d, data = self.driver, self.train
        self.forward_loss(data)
        scale = 2.0/(data.B*self.O)
        d.run(0, data.dy.ptr, data.pred.ptr, data.y.ptr, scale, -scale, data.B*self.O)
        for j in range(self.O):
            d.run(12, self.dw.ptr+4*j*self.D, data.xt.ptr, data.dy.ptr+4*j*data.B, data.B, 0.0, self.D)
        next_index = 1-self.index
        d.run(0, self.weights[next_index].ptr, self.weight.ptr, self.dw.ptr, 1.0, -(self.lr if lr is None else lr), self.O*self.D)
        self.index = next_index
        d.sync()

    def evaluate(self):
        self.forward_loss(self.train)
        self.forward_loss(self.valid)
        self.driver.sync()
        return {'train_loss':float(self.train.loss.read()[0]), 'heldout_loss':float(self.valid.loss.read()[0])}


class TorchModel:
    def __init__(self, data, valid, initial, lr, manual=False):
        self.x = torch.tensor(data[0], device='cuda', dtype=torch.float32)
        self.y = torch.tensor(data[1], device='cuda', dtype=torch.float32)
        self.vx = torch.tensor(valid[0], device='cuda', dtype=torch.float32)
        self.vy = torch.tensor(valid[1], device='cuda', dtype=torch.float32)
        self.initial = torch.tensor(initial, device='cuda', dtype=torch.float32)
        self.manual, self.lr = manual, lr
        self.w = torch.nn.Parameter(self.initial.clone(), requires_grad=not manual)
        self.opt = None if manual else torch.optim.SGD([self.w], lr=lr, foreach=False)
        self.loss, self.pred, self.grad = None, None, None

    def reset(self):
        with torch.no_grad(): self.w.copy_(self.initial)
        if not self.manual: self.opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

    def step(self):
        if self.manual:
            with torch.no_grad():
                self.pred = self.w @ self.x.T
                error = self.pred - self.y
                self.loss = error.square().mean()
                dy = error * (2.0/error.numel())
                self.grad = dy @ self.x
                self.w.add_(self.grad, alpha=-self.lr)
        else:
            self.opt.zero_grad(set_to_none=True)
            self.pred = self.w @ self.x.T
            self.loss = (self.pred-self.y).square().mean()
            self.loss.backward()
            self.grad = self.w.grad
            self.opt.step()
        torch.cuda.synchronize()

    def evaluate(self):
        with torch.no_grad():
            train = ((self.w @ self.x.T)-self.y).square().mean().item()
            held = ((self.w @ self.vx.T)-self.vy).square().mean().item()
        return {'train_loss':train, 'heldout_loss':held}

    def weight_cpu(self):
        return self.w.detach().cpu().numpy().copy()


def finite_diff_reference(x, y, initial):
    x, y, w = x.astype(np.float64), y.astype(np.float64), initial.astype(np.float64)
    pred = w @ x.T
    grad = (2.0/y.size)*(pred-y) @ x
    differences = []
    for j, k in [(0,0),(0,w.shape[1]-1),(w.shape[0]-1,0),(w.shape[0]-1,w.shape[1]-1),(1,w.shape[1]//2)]:
        plus, minus = w.copy(), w.copy(); plus[j,k] += 1e-5; minus[j,k] -= 1e-5
        fd = (np.mean((plus @ x.T-y)**2)-np.mean((minus @ x.T-y)**2))/(2e-5)
        differences.append(abs(float(fd-grad[j,k])))
    return {'max_abs_difference':max(differences), 'sampled_parameters':len(differences), 'epsilon':1e-5,
            'passed':max(differences) <= TOLERANCES['finite_difference_max_abs']}


def compare(a, b, category):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    atol, rtol = TOLERANCES[category+'_atol'], TOLERANCES[category+'_rtol']
    finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
    passed = finite and bool(np.all(np.abs(a-b) <= atol+rtol*np.abs(b)))
    return {'max_abs_error':float(np.max(np.abs(a-b))), 'atol':atol, 'rtol':rtol, 'passed':passed}


def qualification(native, standard, manual):
    native.reset(); standard.reset(); manual.reset()
    native.step(); standard.step(); manual.step()
    got = {'prediction':native.train.pred.read(), 'loss':native.train.loss.read(), 'gradient':native.dw.read(), 'parameter':native.weight.read()}
    result = {}
    for name, arm in [('torch_autograd',standard), ('torch_manual',manual)]:
        reference = {'prediction':arm.pred.detach().cpu().numpy(), 'loss':np.array([arm.loss.item()]), 'gradient':arm.grad.detach().cpu().numpy(), 'parameter':arm.weight_cpu()}
        result[name] = {category:compare(got[category], reference[category], category) for category in got}
    result['passed'] = all(v['passed'] for arm in result.values() if isinstance(arm,dict) for v in arm.values())
    result['canaries_ok'] = native.driver.check_canaries()
    result['passed'] = result['passed'] and result['canaries_ok']
    return result


def train_arm(arm, steps):
    arm.reset()
    curve = [{'step':0, **arm.evaluate()}]
    for step in range(1, steps+1):
        arm.step()
        if step % 32 == 0 or step == steps:
            metrics = arm.evaluate()
            require(all(math.isfinite(v) for v in metrics.values()), 'Nonfinite training metric')
            curve.append({'step':step, **metrics})
    final_weight = arm.weight.read() if isinstance(arm, NativeModel) else arm.weight_cpu()
    return curve, final_weight


def run_timing(arms, repeats, steps):
    names = list(arms)
    samples = {name:[] for name in names}
    orders = []
    for repeat in range(repeats):
        order = names[repeat % len(names):] + names[:repeat % len(names)]
        if repeat % 2: order = list(reversed(order))
        orders.append(order)
        for name in order:
            arm = arms[name]
            arm.reset()
            for _ in range(5): arm.step()
            arm.reset()
            elapsed = []
            for _ in range(steps):
                start = time.perf_counter_ns()
                arm.step()
                elapsed.append((time.perf_counter_ns()-start)/1e6)
            samples[name].append({'step_ms':elapsed, 'mean_ms':statistics.mean(elapsed), 'median_ms':statistics.median(elapsed)})
    return {'block_order':orders, 'samples':samples, 'summary':{name:{
        'median_block_mean_ms':statistics.median([b['mean_ms'] for b in blocks]),
        'block_mean_mad_ms':statistics.median(abs(b['mean_ms']-statistics.median([q['mean_ms'] for q in blocks])) for b in blocks),
        'min_block_mean_ms':min(b['mean_ms'] for b in blocks),
        'max_block_mean_ms':max(b['mean_ms'] for b in blocks)} for name,blocks in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cubins', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=192)
    parser.add_argument('--timing-repeats', type=int, default=7)
    parser.add_argument('--timing-steps', type=int, default=10)
    args = parser.parse_args()
    require(args.steps >= 32 and args.timing_repeats >= 3 and args.timing_steps >= 5, 'Insufficient declared test budget')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f: f.write('{}\n')
    model_dir = args.output.parent / (args.output.stem + '_models')
    model_dir.mkdir(exist_ok=False)
    report = {'schema':'rattle.direct-sass.end-to-end-training.v1', 'status':'running', 'started_at_unix':time.time(),
        'harness_sha256':sha(Path(__file__).read_bytes()), 'tolerances_preregistered':TOLERANCES,
        'cases_declared':[{'B':b,'D_including_bias':d,'outputs':o} for b,d,o in CASES], 'seeds':SEEDS,
        'steps':args.steps, 'timing_repeats':args.timing_repeats, 'timing_steps_per_block':args.timing_steps,
        'model':'One affine linear layer, implemented with a fixed ones input column; noisy multi-output regression',
        'objective':'mean squared error over all batch-output entries', 'optimizer':'plain SGD, lr=0.4, no momentum/weight decay',
        'math_attribution':{'rattle_direct_sass':{'forward':'mode12 sequential FP32 FFMA matvec, one call per output',
            'loss':'mode3 squared difference and mode12 two-stage GPU reduction', 'backward':'mode0 dY and mode12 X-transpose matvec',
            'optimizer':'mode0 device-resident ping-pong SGD', 'torch_numerical_ops':False,
            'host_preparation':'NumPy generates fixed data, initial weights and input transpose before training; no host dW or weight update'},
            'pytorch_autograd':'FP32 matmul + MSE autograd + torch.optim.SGD, eager',
            'pytorch_manual':'FP32 matmul + explicit analytical dY/dW + in-place SGD, eager; no autograd'},
        'timing_scope':'Synchronized host wall-clock per complete repeated full-batch step, including forward, GPU loss reduction, backward and SGD. Data generation/upload, X transpose preparation, kernel load, evaluation and initial-state reset excluded equally. Rattle uses preallocated buffers; Torch uses eager tensor allocations. No CUDA Graph capture.',
        'proof_scope':'Reuses exact existing Rattle-emitted cubins. This composition has empirical qualification, not a new whole-training, CUDA-driver or GPU-hardware theorem.',
        'runs':[], 'timings':[], 'cleanup_errors':[]}
    driver = None
    try:
        driver = Driver(args.cubins)
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        report['environment'] = {'torch':torch.__version__, 'numpy':np.__version__, 'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(0), 'compute_capability':list(torch.cuda.get_device_capability(0)), 'python':sys.version, 'tf32':False}
        require(tuple(report['environment']['compute_capability']) == (7,5), 'Pinned cubins require sm_75 for this qualification')
        report['cubins'] = driver.identities
        save(args.output,report)
        for B,D,O in CASES:
            for seed in SEEDS:
                checkpoint = len(driver.buffers)
                x,y,vx,vy,initial,teacher = dataset(B,D,O,seed)
                native = NativeModel(driver,(x,y),(vx,vy),initial,0.4)
                standard = TorchModel((x,y),(vx,vy),initial,0.4)
                manual = TorchModel((x,y),(vx,vy),initial,0.4,manual=True)
                arms = {'rattle_direct_sass':native,'pytorch_autograd':standard,'pytorch_manual':manual}
                record = {'B':B,'D_including_bias':D,'outputs':O,'seed':seed,
                    'data_sha256':sha(x.tobytes()+y.tobytes()+vx.tobytes()+vy.tobytes()+initial.tobytes()),
                    'initial_weights_nonzero':bool(np.any(initial != 0)),
                    'one_step':qualification(native,standard,manual),
                    'finite_difference':finite_diff_reference(x,y,initial), 'training':{}}
                report['runs'].append(record)
                require(record['one_step']['passed'], 'One-step numerical qualification failed')
                require(record['finite_difference']['passed'], 'Finite-difference reference failed')
                final_weights = {}
                for name,arm in arms.items():
                    curve,weights = train_arm(arm,args.steps)
                    final_weights[name] = weights
                    change = float(np.linalg.norm(weights.astype(np.float64)-initial))
                    ratio = curve[-1]['heldout_loss']/curve[0]['heldout_loss']
                    record['training'][name] = {'curve':curve, 'weight_change_l2':change, 'final_to_initial_heldout_loss':ratio,
                        'learned':ratio<TOLERANCES['max_final_to_initial_heldout_loss'] and change>TOLERANCES['minimum_weight_change_l2']}
                    require(record['training'][name]['learned'], name+' failed the declared learning gate')
                record['final_parameter_comparison'] = {name:float(np.max(np.abs(final_weights['rattle_direct_sass']-w))) for name,w in final_weights.items() if name!='rattle_direct_sass'}
                require(all(v<=TOLERANCES['final_parameter_max_abs'] for v in record['final_parameter_comparison'].values()), 'Final parameter divergence')
                reference_loss = record['training']['pytorch_autograd']['curve'][-1]['heldout_loss']
                for name in ['rattle_direct_sass','pytorch_manual']:
                    difference=abs(record['training'][name]['curve'][-1]['heldout_loss']-reference_loss)
                    require(difference <= TOLERANCES['final_loss_atol']+TOLERANCES['final_loss_rtol']*abs(reference_loss), 'Final heldout loss divergence')
                require(all(bool(np.all(np.isfinite(w))) for w in final_weights.values()), 'Nonfinite learned weights')
                record['final_weights_sha256'] = {name:sha(np.ascontiguousarray(w).tobytes()) for name,w in final_weights.items()}
                model_path = model_dir / f'linear-B{B}-D{D}-O{O}-seed{seed}.npz'
                np.savez_compressed(model_path, **final_weights,
                    architecture=np.array([D,O],dtype=np.int64), seed=np.array(seed,dtype=np.int64),
                    final_bias_input_column=np.array(D-1,dtype=np.int64),
                    metadata=np.array(json.dumps({'objective':'MSE','optimizer':'SGD','lr':0.4,'steps':args.steps,'training_batch':B})))
                record['saved_model']={'path':str(model_path),'sha256':sha(model_path.read_bytes()),'bytes':model_path.stat().st_size}
                native.forward_loss(native.valid); driver.sync()
                before_save_load = native.valid.pred.read()
                native.weight.upload(initial)
                with np.load(model_path,allow_pickle=False) as loaded:
                    native.weight.upload(loaded['rattle_direct_sass'])
                native.forward_loss(native.valid); driver.sync()
                after_save_load = native.valid.pred.read()
                record['save_load_prediction_bitwise_equal']=bool(np.array_equal(before_save_load,after_save_load))
                require(record['save_load_prediction_bitwise_equal'], 'Saved model replay mismatch')
                if B==CASES[0][0] and seed==SEEDS[0]:
                    native.reset(); initial_bad=native.evaluate()['train_loss']
                    for _ in range(8): native.step(lr=-0.4)
                    final_bad=native.evaluate()['train_loss']
                    record['wrong_update_sign_control']={'steps':8,'initial_loss':initial_bad,'final_loss':final_bad,'ratio':final_bad/initial_bad,'detected':final_bad/initial_bad>TOLERANCES['wrong_update_min_loss_ratio']}
                    require(record['wrong_update_sign_control']['detected'], 'Wrong update sign was not detected')
                if seed==SEEDS[0]:
                    timing=run_timing(arms,args.timing_repeats,args.timing_steps)
                    report['timings'].append({'B':B,'D_including_bias':D,'outputs':O,**timing})
                record['canaries_ok']=driver.check_canaries()
                require(record['canaries_ok'], 'Guard canary corruption')
                record['status']='passed'
                save(args.output,report)
                driver.release_buffers(checkpoint)
                del native,standard,manual,arms
                print(json.dumps({'case':[B,D,O],'seed':seed,'status':'passed','heldout':{k:v['curve'][-1]['heldout_loss'] for k,v in record['training'].items()}}),flush=True)
        indices=[]
        for name in ['rattle_direct_sass','pytorch_autograd','pytorch_manual']:
            ratios=[t['summary']['pytorch_autograd']['median_block_mean_ms']/t['summary'][name]['median_block_mean_ms'] for t in report['timings']]
            indices.append({'implementation':name,'index':100*math.exp(statistics.mean(math.log(r) for r in ratios)),'per_case_speed_factors':ratios})
        report['combined_full_step_index']={'formula':'100 * geometric_mean(pytorch_autograd_full_step_ms / implementation_full_step_ms), equal weight across the three declared shapes','reference':'pytorch_autograd = 100','ranking_best_to_worst':sorted(indices,key=lambda x:-x['index'])}
        report['native_launch_counts']=driver.calls
        report['status']='passed'
    except BaseException as exc:
        report['status']='failed'
        report['error']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
        raise
    finally:
        if driver is not None:
            report['native_launch_counts']=driver.calls
            report['cleanup_errors']=driver.close()
            if report['cleanup_errors']: report['status']='failed'
        report['finished_at_unix']=time.time()
        save(args.output,report)
    print(json.dumps({'status':report['status'],'combined_full_step_index':report['combined_full_step_index']}),flush=True)
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
