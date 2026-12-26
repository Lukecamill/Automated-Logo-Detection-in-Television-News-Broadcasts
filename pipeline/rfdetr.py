"""Verify RF-DETR 1.14.0's EMA winner against the run's validation history."""

from collections.abc import Mapping
from pathlib import Path


def selected_checkpoint_epoch(checkpoint: Path, validation_ap: Mapping[int, float]) -> int:
    """Return the zero-based validation epoch for the promoted EMA weights."""
    import torch

    if not validation_ap or any(not 0 <= ap <= 1 for ap in validation_ap.values()):
        raise ValueError("Expected finite validation AP50–95 scores between 0 and 1.")

    winner = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if winner.get("best_total_source") != "ema":
        raise ValueError("Expected an RF-DETR winner promoted from the EMA checkpoint.")
    source_path = checkpoint.with_name("checkpoint_best_ema.pth")
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    winner_weights, source_weights = winner["model"], source["model"]
    if (
        "global_step" not in winner or winner["global_step"] != source.get("global_step")
        or winner_weights.keys() != source_weights.keys()
        or any(
            weight.dtype != source_weights[name].dtype or not torch.equal(weight, source_weights[name])
            for name, weight in winner_weights.items()
        )
    ):
        raise ValueError("The final checkpoint and its EMA source have different weights or training steps.")

    # RF-DETR strips the top-level epoch from the promoted checkpoint, not its source.
    epoch = source["epoch"]
    peak = max(validation_ap.values())
    if peak == 0:
        # All-zero AP never passes the strict improvement check. RF-DETR saves
        # final EMA weights in on_fit_end, after Lightning advances the counter.
        last_validation_epoch = max(validation_ap)
        if epoch != last_validation_epoch + 1:
            raise ValueError("The all-zero AP checkpoint does not match the final validation epoch.")
        return last_validation_epoch

    if validation_ap.get(epoch) != peak:
        raise ValueError("The selected checkpoint does not match the highest validation AP50–95.")
    return epoch
