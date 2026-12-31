# Lossless weight differences

Use this example when a sender and a receiver already have identical copies of a previous file. It accepts two nonempty files of the same even size, up to 1 GiB per file. It treats each adjacent pair of bytes as one little-endian word. It does not round or cast model values.

The sender subtracts the previous word modulo 65,536, maps signed differences near zero to short unsigned codes, separates high and low bytes, and compresses each 1 MiB chunk. An unchanged chunk needs only a header. An incompressible chunk travels in its original form. The receiver checks lengths and sequence numbers, caps decompression and verifies the complete source and target digests.

Callers must supply digests obtained from a trusted manifest, keep the output private until decode succeeds, and discard the temporary output on any error. Authentication, atomic publication, generation ordering and memory admission belong to the calling service. This library does no I/O beyond the streams it is given.

~~~python
import weight_delta as wd

def transfer(prior, target, old_copy, temporary, size, prior_sha, target_sha):
    packets = wd.encode(prior, target, size, prior_sha, target_sha)
    return wd.decode(wd.Reader(packets), old_copy, temporary, size, prior_sha, target_sha)
~~~

Use independent, freshly opened readers for the two copies of the previous file. Run the following in this directory.

~~~sh
python3 -B test_delta.py
cargo-rattle prove --no-cache
python3 -B controls.py rebuilt
~~~

The Python check exhausts 65,536 differences with six starting patterns. It also checks 24 streams and rejects 37 invalid cases. Rattle checks six arithmetic contracts including reconstruction from the magnitude and sign. The equivalence of the actual byte implementation and the mathematical representation is a separate executable test. The controls verify that six type-correct changes break their proof obligations.
