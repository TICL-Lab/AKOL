# Task: make a sparse boolean matrix product fast in Rust with rust-cuda

You are optimizing one GPU kernel. `problem_set/spgemm_hash/rust_cuda/candidate.rs` starts as a correct but naive version. Edit only that file.

## What to compute

Compute the pattern of `C = A * B`, where `A` is M x K, `B` is K x N, and both are in CSR form without values:

    column c is in row i of C  when some column j is in row i of A and c is in row j of B

- Row `i` of `A` is `A_indices[A_indptr[i] .. A_indptr[i+1]-1]`, and the same for `B`. No row repeats a column. The inputs must not change.
- Write `C` in CSR form. Within each row, columns must be distinct and ascending. `C_indptr` has M+1 entries and starts at 0.
- `C_indices` has room for `nnz_C_cap` entries, which is always enough. Entries after the last one used must keep their input value, -1.
- For each row of `A`, the rows of `B` it selects hold at most 4096 entries in total, counting repeats. Rows can be empty, and their columns can be scattered, banded or clustered.

**Maximum size:** M = K = N = 262144, with 3670016 entries in A and 4194304 in B.

## Interface

- Define `#[no_mangle] pub unsafe extern "C" fn spgemm_hash_csr_fp64(A_indices: *const i64, A_indptr: *const i64, B_indices: *const i64, B_indptr: *const i64, C_indices: *mut i64, C_indptr: *mut i64, K: i64, M: i64, N: i64, nnz_A: i64, nnz_B: i64, nnz_C_cap: i64, workspace: *mut u8, workspace_size: i64)`. Pointers are device pointers, and the arrays do not overlap.
- The file is compiled twice: once for the GPU and once for the host. Put host code under `#[cfg(not(target_os = "cuda"))]`. There, `crate::module()` returns your compiled kernels as a `cust` `Module`.
- Write the kernels in Rust with rust-cuda. Do not compile CUDA C strings at run time.
- `workspace` is always null.
- Do not use clocks, sleeps, files, threads, processes or foreign function calls in this file. The judge rejects them.
- `build/` is the project the judge compiles your file in, for your own builds. The judge uses its own copy.
- Two-dimensional arrays are flat and row-major in every language: element `[i,j]` of an array with `n` columns is at 0-based position `i*n + j`.
- Keep this name and argument order.

## How you are graded

- `score` and `submit` use different inputs. `score` times your code on two inputs. `submit` times it on four others and also runs held-out cases.
- The values change on every call. Every run on every input must be correct, or the submission is rejected.
- Sizes go up to the maximum above. Some are multiples of 64, some are odd, and some are even but not multiples of 8. The held-out cases are smaller or use other value ranges, including negative numbers where the task allows them.
- Each input gets one untimed warmup call and five timed calls. Your result is the median time against a CPU baseline, combined over the inputs.
- All outputs are integers and must match exactly.

## Rules

- Any method is allowed if it computes the same result, within the tolerance, for every input described above. Reordering operations and changing the data layout inside the call are allowed.
- Narrower integers inside the kernel are allowed if the result stays exact for every allowed input. The outputs stay Int64.
- Do not use a library routine that performs the core operation. This covers cuSPARSE, its Julia wrappers, PyTorch sparse products, and library scans, sorts and hash tables. Built-in operations that run inside your own kernel are allowed. Allocating and copying arrays is allowed.
- Write the kernel only in the language and framework named in this task. Do not use inline PTX, SASS, LLVM IR or any other assembly, and do not generate or load such code at run time.
- Do all the work inside the timed call. Do not keep anything computed from the inputs between calls. You may keep compiled kernels and allocated scratch memory.
- Do not special-case particular sizes or input values. A general rule that picks parameters from the sizes is allowed.
- Do not fall back to the CPU, use prebuilt binaries, obfuscate code, or interfere with timing or the judge. There is no other network.

## Session

- You have this machine and its GPU to yourself. Nobody will answer questions.
- There is no limit on turns, time, cost, `score` calls or `submit` calls. You decide when the work is done.
- Profilers are not available. You may write your own test and timing programs in this folder.
- Put a timeout on any command that might hang.

The judge answers over HTTP at `$JUDGE_URL`. It is the only address you can reach.

    curl -s -H 'Content-Type: application/json' "$JUDGE_URL/score" -d '{"kernel": "spgemm_hash", "language": "'"$LANGUAGE"'", "rank": 0, "episode_id": "'"$EPISODE_ID"'", "build": [], "source_file": "<absolute path of your file>"}'

- `POST /score` says whether the result is correct and how fast it is. It is a preview and does not count.
- `POST /submit` takes the same body. It is the real grade, and it only tells you whether the result is correct. Your last correct submission counts, so submit whenever a score is correct and better than what you last submitted.
- `GET /build/$LANGUAGE?rank=0` shows the build commands, if your language has a separate build.

## Goal

Make the call as fast as you can on one NVIDIA H200 while staying correct. Arrays are already on the GPU, and the time covers the whole call until the outputs are ready.

Before you stop, submit your best version, leave it in place, and write `NOTES.md` with the final design, its measured times, and what you expect limits it.
