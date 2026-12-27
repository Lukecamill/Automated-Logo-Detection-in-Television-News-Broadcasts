"""Training-only colour jitter for the RF-DETR 1.14.0 torchvision pipeline."""

from rfdetr.datasets._torchvision import Compose
from rfdetr.datasets.transforms import Normalize
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from torchvision.transforms import ColorJitter, RandomApply


class _ImageColourJitter:
    def __init__(self, *, p, **jitter_options):
        self.transform = RandomApply([ColorJitter(**jitter_options)], p=p)

    def __call__(self, image, target):
        return self.transform(image), target


class ColourAugmentedDataModule(RFDETRDataModule):
    """Keep the native resize and add the colour transform before normalization."""

    def __init__(self, model_config, train_config, *, colour_jitter):
        super().__init__(model_config, train_config)
        if train_config.aug_config != {} or train_config.augmentation_backend != "cpu":
            raise ValueError("Colour augmentation requires the unchanged RF-DETR CPU recipe with aug_config={}.")
        self.colour_transform = _ImageColourJitter(**colour_jitter)

    def setup(self, stage):
        super().setup(stage)
        if stage != "fit":
            return
        pipeline = self._dataset_train._transforms
        if not isinstance(pipeline, Compose) or not pipeline.transforms or not isinstance(
            pipeline.transforms[-1], Normalize
        ):
            raise RuntimeError("The training dataset did not use RF-DETR's torchvision preprocessing.")
        if self.colour_transform not in pipeline.transforms:
            pipeline.transforms.insert(-1, self.colour_transform)


def train_with_colour_jitter(model, *, colour_jitter, class_names, **training_options):
    """Use RF-DETR's trainer with a custom data module for this recipe only."""
    from rfdetr.detr._training import (
        _prepare_run_config,
        _resolve_resumed_optimizer_settings,
        _save_training_config,
    )

    config, accelerator, devices = _prepare_run_config(model, **training_options)
    if config.resume:
        config = _resolve_resumed_optimizer_settings(config)
    model._align_num_classes_from_dataset(config.dataset_dir)
    _save_training_config(config, model.model_config, class_names)
    module = RFDETRModelModule(model.model_config, config)
    data = ColourAugmentedDataModule(model.model_config, config, colour_jitter=colour_jitter)
    trainer_options = {"accelerator": accelerator}
    if devices is not None:
        trainer_options["devices"] = devices
    trainer = build_trainer(config, model.model_config, **trainer_options)
    trainer.fit(module, data, ckpt_path=config.resume or None)
