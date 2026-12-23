# PPMd var.H

This is the text compressor behind 7-Zip's PPMd method, ported to ordinary Rust that both Rattle and rustc build. It is a library, [`src`](src/lib.rs), and a program over it, [`tool`](tool/src/main.rs), that packs a file into a `.7z` archive and unpacks such an archive. It has no `unsafe` code and needs only the standard library.

It is here because it makes text much smaller than [the zlib example](../zlib/README.md) can. It is also far slower, and unlike that example, **it is tested but not proved**.

## Size

These are bytes after packing, each file by itself. The first is 100,000,000 bytes of titles and abstracts from PubMed, with the articles' numbers: its update files from `pubmed26n1769` on. `enwik8` is 100 MB of Wikipedia, and the others are from the [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia): programs, an X-ray picture and a star catalogue.

|  | abstracts | enwik8 | mozilla | x-ray | sao |
| --- | ---: | ---: | ---: | ---: | ---: |
| Not packed | 100,000,000 | 100,000,000 | 51,220,480 | 8,474,240 | 7,251,944 |
| The zlib example, level 6 | 34,455,056 | 36,302,195 | 18,692,151 | 5,792,691 | 5,378,357 |
| The zlib example, level 10 | 33,479,603 | 35,213,654 | 18,273,290 | 5,759,725 | 5,250,140 |
| zstd -3 | 32,813,113 | 35,487,156 | 18,504,723 | 6,086,275 | 5,551,154 |
| zstd -19 | 23,652,361 | 26,954,629 | 15,113,892 | 5,155,749 | 5,000,512 |
| bzip2 -9 | 25,709,150 | 29,008,758 | 17,914,392 | 4,051,112 | 4,940,524 |
| brotli, quality 11 | 22,878,353 | 25,742,001 | 13,872,265 | 4,682,753 | 4,586,092 |
| xz -6 | 23,330,656 | 26,375,764 | 13,503,600 | 4,489,912 | 4,415,072 |
| xz -9e | 19,014,408 | 24,831,648 | 13,376,240 | 4,491,264 | 4,425,664 |
| **PPMd**, order 6, 16 MB | 21,267,099 | 24,849,782 | 16,455,234 | 4,039,167 | 4,778,548 |
| **PPMd**, order 8, 64 MB | 19,891,386 | 23,576,778 | 16,030,186 | 3,901,973 | 4,777,610 |
| **PPMd**, order 8, 256 MB | 18,354,088 | 22,074,444 | 16,023,869 | 3,850,886 | 4,774,461 |

With 256 MB, the files are 45, 37, 12, 33 and 9% smaller than with the zlib example's best level. PPMd is for text, though. On `mozilla`, zstd -19, xz and brotli did better, and on `sao`, xz and brotli. On the abstracts, `xz -9e`, which looks back 64 MB, beat PPMd with 64 MB, but not with 256 MB.

`zstd --ultra -22 --long` isn't here, as the machine had too little memory free for it. bzip3 and zpaq weren't tried.

## Speed

This is MB of the unpacked file for each second of processor time, on one core of a busy server with a 2.1 GHz Skylake Xeon. Other programs shared the machine, so the numbers are rough. They count all that a program does, with starting it and its reading and writing. A run of up to 12 seconds is the best of three, and a longer one was done once. Memory is the most that the process had, for the first file.

|  | abstracts, pack | unpack | enwik8, pack | unpack | mozilla, pack | unpack | Memory, pack | unpack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The zlib example, level 6 | 51 | 238 | 51 | 244 | 58 | 223 | 130 MB | 129 MB |
| The zlib example, level 10 | 18 | 256 | 19 | 217 | 18 | 223 | 130 MB | 128 MB |
| zstd -3 | 61 | 152 | 61 | 152 | 75 | 197 | 42 MB | 6 MB |
| zstd -19 | 0.50 | 135 | 0.55 | 112 | 0.93 | 155 | 187 MB | 12 MB |
| bzip2 -9 | 5.9 | 8.5 | 6.7 | 9.1 | 6.9 | 12 | 8 MB | 5 MB |
| brotli, quality 11 | 0.20 | 87 | 0.19 | 84 | 0.17 | 88 | 334 MB | 239 MB |
| xz -6 | 0.61 | 37 | 0.68 | 35 | 1.0 | 24 | 95 MB | 10 MB |
| xz -9e | 0.44 | 45 | 0.45 | 35 | 0.89 | 32 | 673 MB | 66 MB |
| **PPMd**, order 6, 16 MB | 3.6 | 3.7 | 2.9 | 2.9 | 2.2 | 2.2 | 19 MB | 40 MB |
| **PPMd**, order 8, 64 MB | 2.4 | 2.3 | 2.2 | 1.9 | 1.6 | 1.7 | 77 MB | 96 MB |
| **PPMd**, order 8, 256 MB | 2.3 | 2.2 | 1.9 | 1.8 | 1.4 | 1.6 | 312 MB | 330 MB |
| The same with rustc's build, 64 MB | 2.4 | 2.5 | 2.1 | 1.9 | 1.8 | 1.8 | 78 MB | 97 MB |
| The same with pyppmd 1.3.3, 64 MB | 2.5 | 1.6 | 2.4 | 1.4 | 2.4 | 1.5 | 210 MB | 290 MB |

Unpacking takes about as long as packing, since both build the same model. The programs of the zlib example keep the whole file in memory. So did brotli and pyppmd here, which ran in Python. The versions were zstd 1.5.5, bzip2 1.0.8, xz 5.4.5 with one thread, and brotli 1.2.0 with a window of 16 MB.

PPMd was slowest on the two files that aren't in this table: 0.7 to 0.9 MB/s each way with 64 MB. There, `xz -6` packed at 0.9 and unpacked at 12 to 13.

[pyppmd](https://pypi.org/project/pyppmd/) wraps 7-Zip's C code. To save cache misses, this port lays the model out in another way: the contexts lie apart from the lists of symbols, those of one length side by side, and each has its most likely symbol in it. What that gives depends on the machine and the data:

- On that server, rustc's build unpacked the three files 1.2 to 1.5 times as fast as pyppmd, and took 6 to 34% longer to pack them. On `x-ray`, it was only 1.0 to 1.1 times and 28 to 45%. For text in blocks of 64 KB to 4 MB, it was 1.7 to 2.1 times and 3 to 34%, with one `Model` for all of them. pyppmd makes a new one for each. When the port did too, with blocks of 64 KB, it unpacked only 1.1 to 1.2 times as fast and took about twice as long to pack.
- On a desktop with an i5-3330, which is from 2012 and has no AVX2, it unpacked only 1.3 times as fast: 7.5 against 5.7 MB/s, for 50 MB of PubMed data, one stream after another, with order 6 and 64 MB. That was rustc's build too, since Rattle's code needs AVX2.

This doesn't show that the port is faster than the C code. There is no comparison with that by itself, and pyppmd unpacks in a thread of its own, which may cost it some of the time.

## Use

```rust
let packed = ppmd::compress(text, 8, 64 << 20)?;
let text = ppmd::decompress(&packed, size, 8, 64 << 20)?;
```

The two numbers are the order, which is how many bytes of context to predict from, and the memory for the model. A stream records neither, nor how long the data was, so keep all three beside it. For many streams, or for one in parts, there is [`Model`](src/third_party/lzma_sdk/model.rs).

```sh
bazel build //examples/ppmd/tool:ppmd7z   # or: cargo build --release --workspace
ppmd7z pack notes.txt notes.7z            # order 8 and 64 MB
ppmd7z pack notes.txt smaller.7z 16 256   # order 16 and 256 MB
ppmd7z unpack notes.7z back.txt
```

The program is then `bazel-bin/examples/ppmd/tool/ppmd7z` in the folder `rattle`, or `target/release/ppmd7z` here. It never writes over a file.

An archive has one file, with its name and checksum. The program reads an archive of one file that was packed with PPMd alone, as 7-Zip and libarchive write it, unless its header is compressed or encrypted, or it needs more than 3,221,174,772 bytes for the model. 7-Zip leaves the header of one file plain, and allows up to 4,294,967,259. While the program unpacks, it keeps the packed data in memory.

More memory makes a large file smaller. On text, a model takes about 1.2 times the memory that it is given, and it is never more than 2.5 times, but for 100 KB. The first model in a process takes it only as it fills up. A later one of less than 24 MB can take 2.5 times at once, as its memory was used before and has to be cleared.

An archive says how much memory its model needs, and `unpack` goes by that. So a small one can take a lot: one of 38 KB took 191 MB. `ulimit -v` can stop that. The program then says that there isn't enough memory. Rattle's build reserves 256 MB of address space before it does anything, though, so with a limit below about 267 MB it crashes without a message.

## Tests

```sh
bazel test //examples/ppmd/...            # or: cargo run --example tests | diff - tests/expected.txt
pip install pyppmd && tests/against_pyppmd.py target/debug/examples/tests 600
```

[The first](tests/src/main.rs) checks round trips, streams in parts, wrong settings, and streams that are cut or damaged, on data that it makes up. It also prints the checksums of 63 streams, and pyppmd writes the same ones. [The second](tests/against_pyppmd.py) makes random cases, and compares each stream and what is read from it with pyppmd, also after damage.

On the code as it is here, all of this passed, both with Rattle's build and with rustc's that checks for overflow:

- **The first program**: the 63 streams, 1,995 round trips, 14 streams in 319 parts, 8 wrong settings, 1,165 cut streams and 280 damaged ones.
- **The second**, for 12 minutes with each build: 7,820 random cases with 497 MB of data. Each stream was the same as pyppmd's, and each gave the data back from the other's. There were as many damaged streams, and none made the program panic. For 5,131 of them, what it read before it stopped was compared with what pyppmd reads, and it was the same.
- **[`tool/run.sh`](tool/run.sh)**, which packs and unpacks files, and tries wrong arguments and archives that are cut or damaged. Here, rustc's was the release build.

These were done by hand:

- **7-Zip** 19.00 and 24.09 for Windows packed 55 files that were made up, 40 of them of 37 bytes with names of 1 to 40 characters and the others of up to 20 MB, with orders from 2 to 32 and up to 256 MB. The port made the same streams, byte for byte, and both builds unpacked the archives. The other way, both unpacked 57 archives from the port, except that 19.00, a 32-bit program, had no room for the one with 3071 MB.
- libarchive 3.7.2 read the archives of both builds, which are the same, and both read libarchive's. That was for 8 files, with 5 settings each.
- Of 800 damaged archives, the program refused 796. In the other 4, only the minor version of the format had changed, which it ignores.
- A file of 5 GB gave an archive that libarchive reads. A stream of 2.3 GB was the same as pyppmd's, and it read back right. Both were only zeros. No more than 100 MB of real data was packed at once.
- With 1,600 limits on its memory, all of them enough to start it, which takes 267 MB for Rattle's build and 4 MB for rustc's, each build did its work or said that there isn't enough, both to pack and to unpack.

What wasn't tested or proved:

- **Nothing is proved.** The targets say `proved = False`, and there is no verdict. To prove even that there is no undefined behavior, Rattle first has to prove its standard library, which takes more memory than there was. What speaks for the code are the tests and `#![forbid(unsafe_code)]`, which rustc checks. The second counts only for rustc's build, since Rattle [guarantees nothing for an unproved one](../../docs/GUIDE.md), even of safe code.
- The `BUILD.bazel` files haven't been run. The compiler was called directly, with `build --unproved -O3 --whole-program`.
- The port was only run on Linux, with x86-64 processors.

## Credits

The codec, [`src/third_party/lzma_sdk`](src/third_party/lzma_sdk), is a port of `Ppmd7.c`, `Ppmd7Dec.c` and `Ppmd7Enc.c` from Igor Pavlov's [LZMA SDK](https://www.7-zip.org/sdk.html), which are based on Dmitry Shkarin's PPMd var.H of 2001. Both authors put their code in the public domain. The archive format follows the SDK's `7zFormat.txt`. The rest is under the repository's [license](../../../LICENSE), Apache-2.0, and so are the changes to the codec. Nothing here comes from pyppmd, which was only run.
