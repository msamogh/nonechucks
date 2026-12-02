import sys
import types
import unittest
import unittest.mock as mock

import torch
import torch.utils.data as data


def _import_nonechucks():
    try:
        import nonechucks

        return nonechucks
    except (RuntimeError, ImportError):
        six_stub = types.ModuleType("torch._six")
        six_stub.string_classes = (str, bytes)
        orig_version = torch.__version__
        try:
            torch.__version__ = "1.2.0"
            with mock.patch.dict(sys.modules, {"torch._six": six_stub}):
                import nonechucks

                return nonechucks
        finally:
            torch.__version__ = orig_version


nc = _import_nonechucks()


class SafeDataLoaderSamplerReplacementTest(unittest.TestCase):
    def test_random_sampler_accepts_generator_kwarg(self):
        dataset = nc.SafeDataset(data.TensorDataset(torch.arange(0, 6)))
        generator = torch.Generator().manual_seed(42)

        nc.SafeDataLoader._replace_default_samplers()
        try:
            sampler = data.dataloader.RandomSampler(dataset, generator=generator)
        finally:
            nc.SafeDataLoader._restore_default_samplers()

        self.assertIsInstance(sampler, nc.SafeSampler)
        self.assertIsInstance(sampler.sampler, data.RandomSampler)
        self.assertIs(sampler.sampler.generator, generator)

    def test_sequential_sampler_replacement(self):
        dataset = nc.SafeDataset(data.TensorDataset(torch.arange(0, 4)))

        nc.SafeDataLoader._replace_default_samplers()
        try:
            sampler = data.dataloader.SequentialSampler(dataset)
        finally:
            nc.SafeDataLoader._restore_default_samplers()

        self.assertIsInstance(sampler, nc.SafeSampler)
        self.assertIsInstance(sampler.sampler, data.SequentialSampler)


if __name__ == "__main__":
    unittest.main()
