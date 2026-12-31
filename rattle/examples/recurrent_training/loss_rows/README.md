# Loss row indexing

A chunk holds up to 512 rows with 128,815 classes. Each valid row subtracts one at its target. An ignored row can use column zero and subtract zero. This avoids constructing a variable-size list of active row indices.

The contracts check the destination column, decrement, per-column effect, flattened bound, disjoint writes on distinct rows and the gate index for a two-visit gradient window. An invalid positive class ID must still be rejected before constructing the inputs. Valid targets fall within the vocabulary.

~~~sh
python3 -B check_rows.py
cargo-rattle prove --no-cache
python3 -B controls.py rebuilt
~~~

The Python test covers boundary rows and every vocabulary column. The Rattle controls use one deliberately wrong program per checked function. The tests do not measure device throughput. A fixed-shape expression can still be slower on a particular GPU.
