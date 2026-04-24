"""SpectralProxyFitness — short-training proxy using hidden-state spectral norm.

Lifted from nagme/integrations/openmythos.py + IMPLEMENTATION_PLAN.md §A4.
Trains a model for num_steps, records the spectral norm of the hidden-state
Gram matrix at each step, aborts early if it blows up. Returns:

    score = -spectral_max  (lower spectral_max = better generalization proxy)
    metadata = {spectral_max_history, aborted, final_loss, batch_size_used}

The negative sign is so MAP-Elites' "maximize fitness" rule selects stable
(low spectral_max) architectures.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nagme.core import FitnessResult

try:  # lazy torch import — evaluator class still constructible without torch
    import torch
    from torch.utils.data import DataLoader

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


class SpectralProxyFitness:
    """Short-training proxy evaluator.

    Contract:
      * Score = -spectral_max over all observed steps (so higher is better).
      * On CUDA OOM, halves batch_size once and retries; reports batch_size_used.
      * Aborts if spectral_max exceeds abort_threshold; still returns a valid
        FitnessResult with metadata.aborted=True.
      * Never raises from evaluate() when called via as_fitness_fn (Searcher
        path). Direct calls may raise for debugging.
    """

    def __init__(
        self,
        model_factory: Callable[[Any], Any],
        dataset_factory: Callable[[], Any],
        num_steps: int = 500,
        abort_threshold: float = 50.0,
        device: str = "cuda",
        learning_rate: float = 1e-3,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError(
                "SpectralProxyFitness requires torch. Install with "
                "`pip install 'nagme[vision]'` or `pip install torch`."
            )
        self._model_factory = model_factory
        self._dataset_factory = dataset_factory
        self._num_steps = num_steps
        self._abort_threshold = abort_threshold
        self._device = device
        self._lr = learning_rate

    def setup(self) -> None:
        return None

    def evaluate(self, genome: Any) -> FitnessResult:
        model = self._model_factory(genome).to(self._device)
        dataloader = self._dataset_factory()
        return self._run(model, dataloader, genome, batch_size=None)

    def _run(
        self,
        model: Any,
        dataloader: Any,
        genome: Any,
        batch_size: int | None,
    ) -> FitnessResult:
        optimizer = torch.optim.Adam(model.parameters(), lr=self._lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        spectral_history: list[float] = []
        aborted = False
        final_loss = float("nan")

        data_iter = iter(dataloader)
        try:
            for _step in range(self._num_steps):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    x, y = next(data_iter)

                x, y = x.to(self._device), y.to(self._device)
                optimizer.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                optimizer.step()
                final_loss = float(loss.detach())

                with torch.no_grad():
                    # Spectral norm of Gram matrix of logits; a cheap proxy.
                    gram = logits.detach().T @ logits.detach()
                    sv = torch.linalg.svdvals(gram)
                    spectral_max = float(sv.max())
                spectral_history.append(spectral_max)

                if spectral_max > self._abort_threshold:
                    aborted = True
                    break
        except RuntimeError as exc:  # CUDA OOM path
            if "out of memory" in str(exc).lower() and batch_size is None:
                # One retry at halved batch size.
                if self._device.startswith("cuda"):
                    torch.cuda.empty_cache()
                new_bs = max(1, dataloader.batch_size // 2)
                new_loader = DataLoader(
                    dataloader.dataset,
                    batch_size=new_bs,
                    shuffle=True,
                )
                return self._run(model, new_loader, genome, batch_size=new_bs)
            raise

        spectral_max_overall = max(spectral_history) if spectral_history else float("inf")
        return FitnessResult(
            score=-spectral_max_overall,
            metadata={
                "arch_id": genome.arch_id,
                "spectral_max_history": spectral_history,
                "aborted": aborted,
                "final_loss": final_loss,
                "batch_size_used": batch_size if batch_size is not None else dataloader.batch_size,
                "num_steps_completed": len(spectral_history),
            },
        )

    def teardown(self) -> None:
        if _HAS_TORCH and self._device.startswith("cuda"):
            torch.cuda.empty_cache()
