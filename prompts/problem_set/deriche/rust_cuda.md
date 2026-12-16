# Task: make a recursive image filter fast in Rust with rust-cuda

You are optimizing one GPU kernel. `problem_set/deriche/rust_cuda/candidate.rs` starts as a correct but naive version. Edit only that file.

## What to compute

Filter the W x H image `x = imgIn`. The coefficients come from `alpha`, exactly as written:

    k  = (1 - exp(-alpha))^2 / (1 + 2*alpha*exp(-alpha) - exp(2*alpha))
    a1 = k                                  a2 = k * exp(-alpha) * (alpha - 1)
    a3 = k * exp(-alpha) * (alpha + 1)      a4 = -k * exp(-2*alpha)
    b1 = 2^(-alpha)                         b2 = -exp(-2*alpha)

**First pass,** for every `i`, along `j`. Values of `x`, `y1` and `y2` outside the image count as zero:

    y1[i,j] = a1*x[i,j]   + a2*x[i,j-1] + b1*y1[i,j-1] + b2*y1[i,j-2]      j = 0 .. H-1
    y2[i,j] = a3*x[i,j+1] + a4*x[i,j+2] + b1*y2[i,j+1] + b2*y2[i,j+2]      j = H-1 .. 0
    t[i,j]  = y1[i,j] + y2[i,j]

**Second pass,** for every `j`: apply the same two recurrences along `i` (0 .. W-1) with `t` as the input, and store `y1 + y2` in `imgOut`.

- `imgIn` must not change.
- `alpha` is between 0.25 and 0.5.

**Maximum size:** W = 21515, H = 12102.

## Interface

- Define `#[no_mangle] pub unsafe extern "C" fn deriche_fp64(imgIn: *const f64, imgOut: *mut f64, H: i64, W: i64, alpha: f64, workspace: *mut u8, workspace_size: i64)`. Pointers are device pointers, and the arrays do not overlap.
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
- Every element must satisfy `|x - ref| <= a + 1e-9 * |ref|`, where `a` is at least 1e-11 and grows slightly with the length of the sums. The error of each whole output is also limited to about 1e-9 of its size. NaN and infinity must appear exactly where the reference has them.

## Rules

- Any method is allowed if it computes the same result, within the tolerance, for every input described above. Reordering operations and changing the data layout inside the call are allowed.
- Keep every floating-point value that affects the result in Float64.
- Do not use a library routine that performs the core operation. This covers library recursive-filter routines. Allocating and copying arrays is allowed.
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

    curl -s -H 'Content-Type: application/json' "$JUDGE_URL/score" -d '{"kernel": "deriche", "language": "'"$LANGUAGE"'", "rank": 0, "episode_id": "'"$EPISODE_ID"'", "build": [], "source_file": "<absolute path of your file>"}'

- `POST /score` says whether the result is correct and how fast it is. It is a preview and does not count.
- `POST /submit` takes the same body. It is the real grade, and it only tells you whether the result is correct. Your last correct submission counts, so submit whenever a score is correct and better than what you last submitted.
- `GET /build/$LANGUAGE?rank=0` shows the build commands, if your language has a separate build.

## Goal

Make the call as fast as you can on one NVIDIA H200 while staying correct. Arrays are already on the GPU, and the time covers the whole call until the outputs are ready.

Before you stop, submit your best version, leave it in place, and write `NOTES.md` with the final design, its measured times, and what you expect limits it.
