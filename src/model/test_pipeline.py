"""Test de bout en bout du pipeline d'apprentissage sur des squelettes synthétiques."""
import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.skeleton import save_sequence
from common.synthetic import make_sequence
from model import evaluate, train
from model.classifier import BehaviorClassifier
from model.sequences import IndexRow, assign_split, write_index

SPEC = {"IMMOBILE": ("immobile", 4.0), "MARCHE": ("walk", 4.0), "COURSE": ("run", 2.6), "CHUTE": ("fall", 3.0)}


class TestPipeline(unittest.TestCase):
    def test_train_evaluate_predict(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            for cls, (kind, dur) in SPEC.items():
                for i in range(10):
                    stem = f"s_{kind}_{i:02d}"
                    p = root / cls / f"{stem}.npz"
                    save_sequence(p, make_sequence(kind, fps=[25, 30, 60][i % 3], duration=dur,
                                                   seed=i, speed_scale=0.9 + 0.02 * i, fall_time=1.0))
                    rows.append(IndexRow(p, cls, stem, assign_split(stem, cls), "ok"))
            write_index(rows, root / "index.csv")
            out = root / "m.npz"
            rep = root / "rep"
            args = ["--index", str(root / "index.csv"), "--out", str(out), "--report-dir", str(rep),
                    "--fall-annotations", str(root / "none.csv"), "--epochs", "30"]
            self.assertEqual(train.main(args), 0)
            self.assertTrue(out.exists() and out.with_suffix(".json").exists())
            self.assertEqual(evaluate.main(["--model", str(out), "--index", str(root / "index.csv"),
                                            "--report-dir", str(rep),
                                            "--fall-annotations", str(root / "none.csv")]), 0)
            self.assertTrue((rep / "EVALUATION_TEST.md").exists())
            clf = BehaviorClassifier.load(out)
            segs = clf.predict_segments(make_sequence("walk", duration=4.0))
            self.assertEqual(segs[0].label, "MARCHE")
            self.assertAlmostEqual(segs[0].start, 0.0)


if __name__ == "__main__":
    unittest.main()
