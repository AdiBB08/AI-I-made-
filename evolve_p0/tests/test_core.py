import tempfile
import unittest
from pathlib import Path
import torch
from core.data import batch, load_split
from core.memory import MemoryBudget
from core.models import MLP, GRU, bigram_bits


class CoreTests(unittest.TestCase):
    def test_batch_is_shifted_by_one(self):
        data = torch.arange(200, dtype=torch.uint8)
        x, y = batch(data, 4, 16, torch.Generator().manual_seed(0), "cpu")
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_split_separates_whole_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = []
            for i in range(20):
                files.append(root / f"f{i}.py")
                files[-1].write_bytes(bytes([65 + i]) * 100)
            files.append(root / "kopie.py")
            files[-1].write_bytes(b"A" * 100)
            kw = dict(train_bytes=1000, test_bytes=300, root=root, files=files)
            tr, te, tr_names, te_names = load_split(**kw)
            self.assertFalse(set(tr_names) & set(te_names))
            self.assertFalse(set(tr.tolist()) & set(te.tolist()))
            self.assertEqual(te_names, load_split(**kw)[3])

    def test_models_do_not_see_future(self):
        x = torch.randint(0, 256, (2, 32))
        changed = x.clone()
        changed[:, 20:] = (changed[:, 20:] + 1) % 256
        for cls in (MLP, GRU):
            m = cls().eval()
            self.assertEqual(m(x).shape, (2, 32, 256))
            torch.testing.assert_close(m(x)[:, :20], m(changed)[:, :20])

    def test_bigram_learns_pattern(self):
        data = torch.tensor([1, 2] * 5000, dtype=torch.uint8)
        self.assertLess(bigram_bits(data, data), 0.1)

    def test_ram_budget_stops(self):
        with self.assertRaises(MemoryError):
            MemoryBudget(ram_gb=0.001).check()


if __name__ == "__main__":
    unittest.main()
