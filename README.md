# firstdiff

**Find the exact line where two PyTorch runs stop matching.**

Same seed, different loss. A refactor that should have changed nothing. An upgrade that moved your numbers. `firstdiff` runs both versions, compares every tensor operation, and shows you the first one that differs. You don't change your code.

![firstdiff pointing at a reshape in nanoGPT](docs/demo.svg)

That is [nanoGPT](https://github.com/karpathy/nanoGPT) with one line "tidied up". Nothing crashes, and after 600 steps of a small run the validation loss is 2.282, against 2.287 before. You would not see this mistake in the loss curve.

```
pip install git+https://github.com/shubhonism/firstdiff
```

It has no dependencies. It uses the PyTorch your program already has (2.6 or newer, Python 3.10 or newer).

## Use it

**Is my training repeatable?** Runs the command twice.

```
firstdiff python train.py
```

**Did my edit change the numbers?** Compares a commit with the files you have now. Useful after a refactor, whoever or whatever wrote it.

```
firstdiff --git HEAD python train.py
```

**Do these two programs compute the same thing?** Two scripts, two flags, or two environments with different PyTorch versions.

```
firstdiff python train.py --attn eager --vs python train.py --attn sdpa
firstdiff old-env/bin/python train.py --vs new-env/bin/python train.py
```

**Different machines?** Record on each one, then compare the folders.

```
firstdiff record run-a python train.py
firstdiff compare run-a run-b
```

Training for hours? `--ops 20000` stops each run after 20,000 operations. `--json` is for scripts, CI and coding agents. The exit status is 0 if the runs match, 1 if they differ and 2 if something went wrong.

## What it tells you

It names the line, the layer and the operation, and says why they differ:

| It says | Typical cause |
|---|---|
| The random number generator was in a different state | another seed, or one extra draw somewhere. It names the line that drew it |
| These values came from outside PyTorch | NumPy or Python random numbers without a seed, file order, set order, time |
| Same input, different settings | `dim`, `eps`, learning rate, a mask that is off by one |
| The same numbers were read in a different order | `reshape` where you needed `transpose` |
| An input is a different tensor | two variables swapped |
| One run does this and the other does not | a missing residual, an extra scale |
| Same input, different result | an operation that isn't repeatable, or that changed between versions |
| The runs drift apart through rounding | nothing to fix: the same maths in another order |

A rewrite that gives the same numbers passes. Replace hand-written attention with `scaled_dot_product_attention`, `view` with `reshape`, or add logging, and it reports a match, because it follows the data instead of comparing logs line by line.

## Does it work?

I changed one thing at a time in two small training programs, a language model and an image model, and checked whether `firstdiff` named the line I had marked as the cause. "Harmless" means a rewrite that it should let pass.

| | Real differences found | Harmless rewrites passed |
|---|---|---|
| First set, used while building it | 30 of 30 | 12 of 12 |
| Second set, written afterwards: first try | 18 of 21 | 8 of 9 |
| Second set, after fixing what it showed | 20 of 21 | 9 of 9 |
| PyTorch's own `DebugMode.check_hash_mismatches`, both sets | 24 of 51 | 0 of 21 |

The built-in checker is made for something narrower: two runs with exactly the same operations. When the operations differ, it stops with an error, which is why no rewrite passes. Where it did find a difference, it named an operation and not a line. It is what you want for looking inside `torch.compile`, which `firstdiff` does not do.

Every case is in [`bench/`](bench), and `python bench/run.py --builtin` runs the first set again. Add `--heldout` for the second.

On code I didn't write:

- **nanoGPT, unmodified, run twice:** 9,086 operations, all equal. The printed losses are the same with and without the recorder.
- **nanoGPT with `flash` attention on and off:** a match, with rounding differences from 2e-07.
- **Llama from `transformers` 5.27 with random weights, `eager` and `sdpa` attention:** a match.
- **PyTorch 2.6 and 2.16, same program and seed:** they split at the first dropout. The generator is in the same state, but `bernoulli_` turns it into a different mask on my machine, so a seed does not carry over.

## How it works

1. **Record.** A small hook is loaded into your program when it imports torch. It sees each operation as PyTorch runs it, the backward pass and the optimizer included.
2. **Summarise.** For each result it stores a 64-bit fingerprint of the exact bits, and a *sketch*: 16 sums of the elements under fixed patterns of plus and minus signs. Subtracting two sketches gives the sketch of the difference, so the size of a difference can be estimated without storing any tensor. A recording takes about 500 bytes per operation.
3. **Pair up.** Operations of the two runs are matched, allowing for some that only one run has.
4. **Follow the data.** A mismatch counts only if it reaches something both runs share, such as a weight or a printed number. The first one that counts is the answer.

More in [docs/how-it-works.md](docs/how-it-works.md).

## Limits

- **I have only tested it on the CPU.** It is written to work on CUDA and Apple GPUs, but nobody has tried. Reports are welcome, good or bad.
- It slows a run down: in two nanoGPT sizes on a 4-core machine, a recorded run took 2.4 to 2.7 times as long as a plain one.
- It can't see inside `torch.compile` regions, custom kernels or data loader workers. It compares what comes out of them. Before PyTorch versions that let a recorder ignore compiled code (2.6 is one), compiled code runs uncompiled while it is being recorded.
- Work done in Python threads that you start yourself is not recorded.
- Sizes of differences are estimates, usually within a third of the true value. Whether two results are equal is not an estimate.
- "First" means first in the order the program ran. That is nearly always the cause, but the cause can be something that left no trace earlier.
- With `--git`, a project installed in editable mode may import your current files in both runs. `firstdiff` warns when it sees that.

## Credit

The idea of comparing training runs operation by operation, and the evidence that it turns days of debugging into minutes, is from **OpGuard** (Zhou et al., [OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/zhou-ziming)), which does it inside a production training system. I found no public code for it, and this is not an implementation of it: the sketches, the matching of programs with different operations, and the explanations are made for a single command on an ordinary script. PyTorch's [DebugMode](https://docs.pytorch.org/tutorials/recipes/debug_mode_tutorial.html) showed that the hook was practical. The sketch is from Alon, Matias and Szegedy (1996).

Written with the help of an AI assistant. MIT licence.
