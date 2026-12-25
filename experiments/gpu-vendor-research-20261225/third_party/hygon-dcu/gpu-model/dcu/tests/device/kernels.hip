// The kernels of the listings of the model (`../asm`), written as a program of HIP writes them, for the compiler of
// DTK: what the compiler makes of these, run on the card, is held to the lines the model allows the kernel
// (`Examples.Checked`), as the listings are by hand. Each kernel is launched as the listing is, with one block of 128
// threads (`own`: 64), and takes the address of the word 0 of the model's memory as its one argument; the places are
// those of the launches of `Checked`. The lanes at work in a launch of the model are kept: `two` is the lanes 0 and 1
// of each wave and `solo` the lane 0, which is where a `threadIdx.x` test stands.
//
// Two things stand where the listing has none. The share of the model starts at 0, and the share of a block on the card
// holds what the block before left, so a kernel that counts in the share sets it to 0 first and comes to a barrier.
// And the reads and writes of `sb` and `own` are volatile, so that the compiler keeps their order: the order of a
// wave's own store and load is what the two are about.
#include <hip/hip_runtime.h>

// `vadd`, for the lanes 0 and 1 of each wave: `c[i] = a[i] + b[i]`, at `a = 0`, `b = 200` and `c = 100`.
extern "C" __global__ void vadd(unsigned* mem) {
  if (threadIdx.x % 64 < 2) {
    unsigned i = threadIdx.x;
    mem[100 + i] = mem[i] + mem[200 + i];
  }
}

// The store-buffering test for the lane 0 of each wave `w`: it writes 1 to the word `w`, reads the word `1 - w`, and
// writes what it read to the word `2 + w`.
extern "C" __global__ void sb(unsigned* mem) {
  if (threadIdx.x % 64 == 0) {
    unsigned w = threadIdx.x / 64;
    volatile unsigned* x = mem;
    x[w] = 1;
    x[2 + w] = x[1 - w];
  }
}

// The share's sum: the lane 0 of the wave `w` brings the word `300 + w` to the share's word `w`; after a barrier the
// lane 0 of the wave 0 puts their sum at the word 500.
extern "C" __global__ void lds_sum(unsigned* mem) {
  __shared__ unsigned share[2];
  if (threadIdx.x % 64 == 0) {
    unsigned w = threadIdx.x / 64;
    share[w] = mem[300 + w];
  }
  __syncthreads();
  if (threadIdx.x < 64) mem[500] = share[0] + share[1];
}

// The atomic count in the share: the lane 0 of each wave adds 1 to the share's word 0, they come to a barrier, and
// the lane 0 of the wave 0 reports the word to the word 600.
extern "C" __global__ void count(unsigned* mem) {
  __shared__ unsigned share;
  if (threadIdx.x == 0) share = 0;
  __syncthreads();
  if (threadIdx.x % 64 == 0) atomicAdd(&share, 1u);
  __syncthreads();
  if (threadIdx.x < 64) mem[600] = share;
}

// The same without the barrier after the count: the wave 0 may report 1 or 2.
extern "C" __global__ void count_racy(unsigned* mem) {
  __shared__ unsigned share;
  if (threadIdx.x == 0) share = 0;
  __syncthreads();
  if (threadIdx.x % 64 == 0) atomicAdd(&share, 1u);
  if (threadIdx.x < 64) mem[600] = share;
}

// A store with no fence to show it: the lane 0 writes 1 to the word 0.
extern "C" __global__ void plain(unsigned* mem) {
  if (threadIdx.x == 0) mem[0] = 1;
}

// What the atomic answers: the lane 0 of the wave `w` adds 1 to the share's word 0 and puts what it found at the
// word `10 + w`.
extern "C" __global__ void fetch(unsigned* mem) {
  __shared__ unsigned share;
  if (threadIdx.x == 0) share = 0;
  __syncthreads();
  if (threadIdx.x % 64 == 0) mem[10 + threadIdx.x / 64] = atomicAdd(&share, 1u);
}

// The count again, reported by the wave whose number is less than 1, which is the wave 0, at the word 800.
extern "C" __global__ void least(unsigned* mem) {
  __shared__ unsigned share;
  if (threadIdx.x == 0) share = 0;
  __syncthreads();
  if (threadIdx.x % 64 == 0) atomicAdd(&share, 1u);
  __syncthreads();
  if (threadIdx.x < 64) mem[800] = share;
}

// Two barriers in a row: the wave `w` writes `w` to the share's word `w`; after a barrier it copies the share's word
// `1 - w` to the word `2 + w`; after another the lane 0 of the wave 0 reports the words 2 and 3 at the words 800 and
// 801.
extern "C" __global__ void twice(unsigned* mem) {
  __shared__ unsigned share[4];
  if (threadIdx.x % 64 == 0) share[threadIdx.x / 64] = threadIdx.x / 64;
  __syncthreads();
  if (threadIdx.x % 64 == 0) {
    unsigned w = threadIdx.x / 64;
    share[2 + w] = share[1 - w];
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    mem[800] = share[2];
    mem[801] = share[3];
  }
}

// The count in the share's word 1, past an offset of four bytes: the lane 0 of each wave adds 1 there; after a
// barrier the lane 0 of the wave 0 reports the words 0 and 1 of the share at the words 800 and 801.
extern "C" __global__ void offset(unsigned* mem) {
  __shared__ unsigned share[2];
  if (threadIdx.x == 0) {
    share[0] = 0;
    share[1] = 0;
  }
  __syncthreads();
  if (threadIdx.x % 64 == 0) atomicAdd(&share[1], 1u);
  __syncthreads();
  if (threadIdx.x < 64) {
    mem[800] = share[0];
    mem[801] = share[1];
  }
}

// What a wave wrote, read back by the wave: the lanes 0 and 1 each write their number to the word 0, read the word 0,
// and write what they read to the word `1 + their number`.
extern "C" __global__ void own(unsigned* mem) {
  if (threadIdx.x < 2) {
    volatile unsigned* x = mem;
    x[0] = threadIdx.x;
    unsigned r = x[0];
    x[1 + threadIdx.x] = r;
  }
}
