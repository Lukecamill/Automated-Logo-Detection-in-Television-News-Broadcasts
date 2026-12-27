"""Verify RF-DETR winner metadata without starting a training loop."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipeline.rfdetr import selected_checkpoint_epoch


@unittest.skipUnless(find_spec("torch"), "Install PyTorch for RF-DETR checkpoint fixtures")
class SelectedCheckpointTests(unittest.TestCase):
    def setUp(self):
        from torch import save, tensor

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.winner = self.folder / "checkpoint_best_total.pth"
        self.source = self.folder / "checkpoint_best_ema.pth"
        self.save = save
        self.tensor = tensor

    def write_pair(self, epoch, *, winner_weight=1.0, winner_step=10, winner_source="ema"):
        self.save({"model": {"weight": self.tensor([1.0])}, "epoch": epoch, "global_step": 10}, self.source)
        self.save(
            {"model": {"weight": self.tensor([winner_weight])}, "global_step": winner_step,
             "best_total_source": winner_source},
            self.winner,
        )

    def test_winner_must_match_ema_source(self):
        for overrides in ({"winner_weight": 2.0}, {"winner_step": 11}, {"winner_source": "regular"}):
            with self.subTest(overrides=overrides):
                self.write_pair(epoch=1, **overrides)
                with self.assertRaisesRegex(ValueError, "EMA source|promoted from the EMA checkpoint"):
                    selected_checkpoint_epoch(self.winner, {0: 0.1, 1: 0.2})

    def test_positive_ap_requires_the_saved_epoch_to_be_a_validation_maximum(self):
        self.write_pair(epoch=0)
        self.assertEqual(selected_checkpoint_epoch(self.winner, {0: 0.2, 1: 0.2}), 0)
        with self.assertRaisesRegex(ValueError, "highest validation"):
            selected_checkpoint_epoch(self.winner, {0: 0.1, 1: 0.2})

    def test_zero_ap_requires_an_end_of_fit_epoch(self):
        self.write_pair(epoch=2)
        self.assertEqual(selected_checkpoint_epoch(self.winner, {0: 0.0, 1: 0.0}), 1)
        with self.assertRaisesRegex(ValueError, "final validation epoch"):
            selected_checkpoint_epoch(self.winner, {0: 0.0, 1: 0.0, 2: 0.0})

    @unittest.skipUnless(find_spec("rfdetr"), "Install RF-DETR to exercise its native checkpoint callback")
    def test_native_ema_checkpoint_promotion(self):
        from pytorch_lightning.trainer.states import TrainerFn
        from rfdetr.training.callbacks.best_model import BestModelCallback
        from torch import load

        for ap_values, expected_epoch, source_epoch in (
            ([0.1, 0.3, 0.2], 1, 1),
            ([0.0, 0.0, 0.0], 2, 3),
        ):
            with self.subTest(ap_values=ap_values):
                callback = BestModelCallback(
                    output_dir=str(self.folder), monitor_ema="val/ema_mAP_50_95",
                    evaluates_base_model=False, run_test=False,
                )
                trainer = SimpleNamespace(
                    fast_dev_run=False, state=SimpleNamespace(fn=TrainerFn.FITTING),
                    sanity_checking=False, is_global_zero=True, callbacks=[callback],
                )
                module = SimpleNamespace()
                with (
                    patch.object(callback, "_get_ema_model_state_dict",
                                 side_effect=lambda trainer, _: {"weight": self.tensor([trainer.global_step])}),
                    patch.object(callback, "_resolve_model_description",
                                 return_value=({"class_names": ["Logo"]}, "RFDETRSmall", {})),
                ):
                    for epoch, ap in enumerate(ap_values):
                        trainer.current_epoch = epoch
                        trainer.global_step = (epoch + 1) * 10
                        trainer.callback_metrics = {"val/ema_mAP_50_95": self.tensor(ap)}
                        callback.on_validation_end(trainer, module)

                    # Lightning increments current_epoch before on_fit_end.
                    trainer.current_epoch += 1
                    self.assertEqual(callback._promote_best_total(trainer, module, self.winner), (True, True))

                self.assertNotIn("epoch", load(self.winner, map_location="cpu", weights_only=True))
                self.assertEqual(load(self.source, map_location="cpu", weights_only=True)["epoch"], source_epoch)
                self.assertEqual(selected_checkpoint_epoch(self.winner, dict(enumerate(ap_values))), expected_epoch)
