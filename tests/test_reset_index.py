import sys
import types
import unittest
import unittest.mock as mock

import torch
import torch.utils.data as data


def _import_safe_dataset():
    try:
        from nonechucks.dataset import SafeDataset

        return SafeDataset
    except (RuntimeError, ImportError):
        six_stub = types.ModuleType("torch._six")
        six_stub.string_classes = (str, bytes)
        orig_version = torch.__version__
        try:
            torch.__version__ = "1.2.0"
            with mock.patch.dict(sys.modules, {"torch._six": six_stub}):
                from nonechucks.dataset import SafeDataset

                return SafeDataset
        finally:
            torch.__version__ = orig_version


SafeDataset = _import_safe_dataset()


class _ListDataset(data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        if isinstance(item, Exception):
            raise item
        return item


class ResetIndexTest(unittest.TestCase):
    def test_reset_index_creates_distinct_lists(self):
        dataset = SafeDataset(_ListDataset([10, ValueError("bad"), 20]))
        dataset._reset_index()

        self.assertIsNot(dataset._safe_indices, dataset._unsafe_indices)
        self.assertEqual(dataset._safe_indices, [])
        self.assertEqual(dataset._unsafe_indices, [])

        self.assertEqual(dataset._safe_get_item(0), 10)
        self.assertEqual(dataset._safe_indices, [0])
        self.assertEqual(dataset._unsafe_indices, [])
        self.assertEqual(dataset.num_samples_examined, 1)
        self.assertFalse(dataset.is_index_built)

        self.assertIsNone(dataset._safe_get_item(1))
        self.assertEqual(dataset._safe_indices, [0])
        self.assertEqual(dataset._unsafe_indices, [1])
        self.assertEqual(dataset.num_samples_examined, 2)
        self.assertFalse(dataset.is_index_built)

        self.assertEqual(dataset._safe_get_item(2), 20)
        self.assertEqual(dataset._safe_indices, [0, 2])
        self.assertEqual(dataset._unsafe_indices, [1])
        self.assertEqual(dataset.num_samples_examined, 3)
        self.assertTrue(dataset.is_index_built)


if __name__ == "__main__":
    unittest.main()
