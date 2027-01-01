# How firstdiff works

## Recording

`firstdiff` starts your command with a folder of its own at the front of `PYTHONPATH`. Python loads `sitecustomize.py` from there, which waits for `import torch` and then switches on a [`TorchDispatchMode`](https://docs.pytorch.org/docs/stable/torch.overrides.html). PyTorch calls that mode for every operation, below autograd, so gradients and optimizer steps are seen too.

Each operation becomes one line of JSON:

- its name, its plain arguments, and where in your code it was called;
- for the backward pass, where the *forward* operation was called, found through autograd's sequence numbers;
- for each input, which earlier operation last wrote that memory, and its shape and strides;
- for each output, a fingerprint and a sketch;
- for random operations, a fingerprint of the generator's state and its seed.

Some details that matter:

- **Views are not operations.** `view`, `transpose` and friends don't change numbers. They are noted as part of an input's layout, which is how "same numbers, different order" is recognised.
- **Unwritten memory is ignored.** `torch.empty` returns whatever was there. It is tracked until something has filled it.
- **Memory shared with NumPy is checked again at each use,** because it can change without PyTorch knowing.
- **Addresses are never confused.** The recorder holds a weak reference to each block of memory, so an address can't be handed to another tensor unnoticed.

## Fingerprint and sketch

The **fingerprint** multiplies each element's bits by a fixed odd 64-bit number that depends on its position, and adds everything up modulo 2^64. It changes when any bit or the order changes.

The **sketch** of a tensor `x` is 16 numbers `s_k = sum(sign_k(i) * x[i])`, where each `sign_k` is a fixed pattern of +1 and -1. Since this is linear, `s(x) - s(y) = s(x - y)`, and the average of the squares of those 16 numbers is an unbiased estimate of `|x - y|^2`. The tests check that the estimate is within a third of the truth at least 90% of the time.

So from two small files, made on different days or machines, you can tell a rounding difference from a real one.

## Pairing

The two lists of operations are walked together. When names and output shapes agree, the operations are a pair. When they don't, the nearest place where the next six operations agree again is found, and what was skipped belongs to one run only. Where values differ, a short search looks for the same results nearby in another order. Leftovers that come from the same line of code are paired last, which handles blocks of code that moved.

## Which mismatch matters

Take the first pair with different values, and you will often be wrong: a rewrite of attention has different intermediate values and the same result. So the recordings are treated as a graph. Going backwards from the end:

- a pair with equal results is fine, whatever fed it;
- a pair with different results matters if nothing used it, or if something that matters used it;
- an operation that only one run has matters if something that matters used it, unless the other run also produced that exact tensor.

The first operation that matters, in the order the program ran, is the answer.

## Rounding

For one command run twice, any difference counts. For two different programs, differences up to 1e-5 are ignored (`--tol`). Training magnifies rounding: Adam divides by very small numbers in its first steps, so 2e-07 can become 1e-04 in a single operation. When an operation's output differs by more than the limit but its inputs already differed a little, that is called drift, and the search goes on past it for a sudden jump. If there is none, the answer is that the runs drift apart through rounding.
