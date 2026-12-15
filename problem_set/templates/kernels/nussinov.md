title: an RNA folding score table
args: seq:i32*, table:i32*, N:i64, complement_sum:i64, pair_bonus:i64
symbol: nussinov_fp64
pyname: nussinov
pyargs: N seq table complement_sum pair_bonus
outputs: table
tolerance: All outputs are integers and must match exactly.
precision: Narrower integers inside the kernel are allowed if the result stays exact for every allowed input. The output stays Int32.
forbidden: No common GPU library provides this one.
---
Fill the part of the N x N table above the diagonal. For `i = N-1 .. 0`, and for `j = i+1 .. N-1`, `table[i,j]` becomes the maximum of:

    table[i,j]                                  its input value
    table[i,j-1]
    table[i+1,j]
    table[i+1,j-1] + match(i,j)                 match is 0 when j = i+1
    table[i,k] + table[k+1,j]                   for every k with i < k < j

`match(i,j)` is `pair_bonus` when `seq[i] + seq[j] == complement_sum`, and 0 otherwise.

- Values on the right are final values whenever the loop order above has already computed them.
- `seq` has N values from 0 to 3. `table` starts at zero. Entries on and below the diagonal must not change.
- `complement_sum` is 3 and `pair_bonus` is 1, but read them from the arguments.

**Maximum size:** N = 4020.
