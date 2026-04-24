# Runners

A `Runner` executes batches of evaluations. The engine emits candidate
genomes; the runner decides *where* evaluation happens.

## Built-ins

- `SerialRunner` — in-process, one genome at a time. Default for tests and
  debugging.
- `ProcessPoolRunner` — local multi-process parallelism via
  `concurrent.futures.ProcessPoolExecutor`.
- `ModalRunner` — fans out to Modal for remote GPU evaluation.

## Contract

Runners implement the `Runner` protocol in `nagme.runners.base`. A runner
takes a list of `(genome, EvaluatorContext)` and returns fitness scores in
the same order.

## Choosing a runner

- Smoke test: `SerialRunner`.
- Laptop sweep: `ProcessPoolRunner(workers=N)`.
- Real GPU training: `ModalRunner` (requires `pip install 'nagme[modal]'`).

See the [API reference](../api/runners.md).
