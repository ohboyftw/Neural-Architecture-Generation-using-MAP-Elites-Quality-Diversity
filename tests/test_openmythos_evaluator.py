"""Factory: openmythos_spectral_evaluator wraps SpectralProxyFitness with
OpenMythos-specific model_factory + dataset_factory defaults.

Full OpenMythos tests require the package to be installed; this test only
verifies the factory returns an Evaluator-conformant object given stub
factories (so it runs in CI without OpenMythos).
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from nagme.core import Evaluator
from nagme.integrations.openmythos import openmythos_spectral_evaluator


def test_openmythos_spectral_evaluator_is_evaluator():
    def stub_model(genome):
        import torch

        return torch.nn.Linear(8, 2)

    def stub_dataset():
        import torch

        x = torch.randn(32, 8)
        y = torch.randint(0, 2, (32,))
        ds = torch.utils.data.TensorDataset(x, y)
        return torch.utils.data.DataLoader(ds, batch_size=8)

    ev = openmythos_spectral_evaluator(
        model_factory=stub_model,
        dataset_factory=stub_dataset,
        num_steps=3,
        device="cpu",
    )
    assert isinstance(ev, Evaluator)
