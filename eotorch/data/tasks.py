from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import segmentation_models_pytorch as smp
import torch
from matplotlib import pyplot as plt
from torch import Tensor, nn
from torchgeo.datasets import RGBBandsMissingError
from torchgeo.datasets.utils import array_to_tensor
from torchgeo.models import FCN, get_weight
from torchgeo.tasks import PixelwiseRegression, SemanticSegmentation
from torchgeo.tasks import utils as torchgeo_task_utils
from torchmetrics import Accuracy, F1Score, JaccardIndex, MeanMetric, MetricCollection
from torchmetrics.wrappers import ClasswiseWrapper
from torchvision.models._api import WeightsEnum

from eotorch.data.datamodules import normalize_image
from eotorch.models import MODEL_MAPPING
from eotorch.models.loss import BetaGaussianNLLLoss, segmentation_loss
from eotorch.models.xception import XceptionSDB
from eotorch.utils import get_init_args

if TYPE_CHECKING:
    import lightning as L
    from lightning.pytorch import LightningDataModule
    from matplotlib.figure import Figure
    from torch.utils.data import DataLoader

#: Losses for which the model predicts a variance along with the mean
VARIANCE_LOSSES = ("gaussian_nll", "beta_nll")


def create_model(
    model: str,
    in_channels: int,
    out_channels: int,
    backbone: str = "resnet50",
    weights: WeightsEnum | str | bool | None = None,
    num_filters: int | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    """Create one of the eotorch models, TorchGeo's FCN, or any smp model by name.

    Args:
        model: Name of an eotorch model (see eotorch.models.MODEL_MAPPING), "fcn", or an
            architecture of `smp.create_model
            <https://smp.readthedocs.io/en/latest/models.html>`__, e.g. "unet",
            "unetplusplus", "deeplabv3plus", "upernet", "segformer" or "dpt".
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        backbone: Encoder of smp models.
        weights: For eotorch models, a state dict of the whole model or the path to one.
            For smp models, True for ImageNet weights, or a TorchGeo weight enum, its
            name, or the path to a checkpoint, to initialize the encoder with.
        num_filters: Number of filters for models with that parameter. Defaults to
            the model's own default.
        model_kwargs: Additional keyword arguments for the model,
            e.g. ``{"decoder_channels": [128, 64, 32, 16, 8]}`` for "unet".
    """
    model_kwargs = model_kwargs or {}

    if model in MODEL_MAPPING:
        model_cls = MODEL_MAPPING[model]
        if num_filters is not None and "num_filters" in get_init_args(model_cls):
            model_kwargs = {"num_filters": num_filters, **model_kwargs}
        net = model_cls(
            in_channels=in_channels, num_classes=out_channels, **model_kwargs
        )
        if weights is True:
            raise ValueError(f"No pretrained weights available for model {model}.")
        if weights:
            if isinstance(weights, (str, Path)):
                weights = torch.load(weights, weights_only=True)
            net.load_state_dict(weights)
        return net

    if model == "fcn":
        return FCN(in_channels, out_channels, num_filters=num_filters or 64)

    net = smp.create_model(
        model,
        encoder_name=backbone,
        encoder_weights="imagenet" if weights is True else None,
        in_channels=in_channels,
        classes=out_channels,
        **model_kwargs,
    )
    if weights and weights is not True:
        if isinstance(weights, WeightsEnum):
            state_dict = weights.get_state_dict(progress=True)
        elif os.path.exists(weights):
            _, state_dict = torchgeo_task_utils.extract_backbone(weights)
        else:
            state_dict = get_weight(weights).get_state_dict(progress=True)
        net.encoder.load_state_dict(state_dict)
    return net


def _full_checkpoint_load_kwargs(task_cls: type) -> dict[str, Any]:
    """Keyword arguments for ``load_from_checkpoint`` to unpickle a whole eotorch checkpoint.

    Lightning >= 2.6 loads checkpoints with ``weights_only=True`` by default,
    which would ignore parameters like CRS, so ``weights_only=False`` is passed where 
    Lightning supports it.
    """
    parameters = inspect.signature(task_cls.load_from_checkpoint).parameters
    return {"weights_only": False} if "weights_only" in parameters else {}


class _TaskMixin:
    """Functionality shared by SegmentationTask and RegressionTask."""

    #: Number of output channels of the model
    num_outputs: int
    #: Preprocessing of input images during training, set by predict_on_tif_file
    input_bands: list[int] | None = None
    input_mean: list[float] | None = None
    input_std: list[float] | None = None

    def configure_models(self) -> None:
        self.model = create_model(
            self.hparams["model"],
            in_channels=self.hparams["in_channels"],
            out_channels=self.num_outputs,
            backbone=self.hparams["backbone"],
            weights=self.weights,
            num_filters=self.hparams["num_filters"],
            model_kwargs=self._model_kwargs(),
        )
        for part in ("backbone", "decoder"):
            if not self.hparams[f"freeze_{part}"]:
                continue
            module = getattr(
                self.model, "encoder" if part == "backbone" else part, None
            )
            if module is None:
                raise ValueError(
                    f"Model {self.hparams['model']} has no {part} to freeze."
                )
            for param in module.parameters():
                param.requires_grad = False

    def _model_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for the model, passed on to create_model."""
        return self.hparams["model_kwargs"] or {}

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.hparams["lr"], weight_decay=1e-4
        )
        config = dict(
            self.hparams["lr_scheduler"]
            or {
                "type": "ReduceLROnPlateau",
                "patience": 10,
                "min_lr": 1e-6,
                "factor": 0.2,
            }
        )
        monitor = config.pop("monitor", self.monitor)
        scheduler_type = config.pop("type")
        scheduler_cls = getattr(torch.optim.lr_scheduler, scheduler_type, None)
        if scheduler_cls is None:
            raise ValueError(
                f"Scheduler {scheduler_type} not found in torch.optim.lr_scheduler"
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler_cls(optimizer, **config),
                "monitor": monitor,
            },
        }

    def _log_figure(self, batch_idx: int, sample: dict[str, Tensor]) -> None:
        """Log a plot of a validation sample and its prediction to TensorBoard."""
        datamodule = getattr(self.trainer, "datamodule", None)
        experiment = getattr(self.logger, "experiment", None)
        if batch_idx >= 10 or not hasattr(datamodule, "plot"):
            return
        if not hasattr(experiment, "add_figure"):
            return

        fig: Figure | None = None
        try:
            fig = datamodule.plot({k: v.detach().cpu() for k, v in sample.items()})
        except RGBBandsMissingError:
            pass
        if fig:
            experiment.add_figure(
                f"image/{batch_idx}", fig, global_step=self.global_step
            )
            plt.close()

    def _prepare_input(self, batch: Tensor | np.ndarray) -> Tensor:
        """Select and normalize the bands of raw images, as done during training."""
        if isinstance(batch, np.ndarray):
            batch = array_to_tensor(batch)
        batch = batch.float().to(self.device)
        if self.input_bands is not None:
            batch = batch[:, self.input_bands]
        if self.input_mean is not None:
            batch = normalize_image(batch, self.input_mean, self.input_std)
        return batch

    def _set_input_preprocessing(self, datamodule_params: dict[str, Any]) -> None:
        dataset_args = datamodule_params.get("dataset_args", {})
        all_bands = list(dataset_args.get("all_image_bands") or [])
        bands = list(dataset_args.get("bands_to_return") or [])
        if all_bands and bands and bands != all_bands:
            self.input_bands = [all_bands.index(band) for band in bands]
        self.input_mean = datamodule_params.get("mean")
        self.input_std = datamodule_params.get("std")

    def _inference_settings(self, dataset_args: dict[str, Any]) -> dict[str, Any]:
        """Keyword arguments for predict_on_tif_generic, given the saved dataset args."""
        raise NotImplementedError

    @classmethod
    def predict_on_tif_file(
        cls,
        tif_file_path: str | Path,
        checkpoint_path: str | Path,
        out_file_path: str | Path | None = None,
        batch_size: int = 8,
        patch_size: int | None = None,
        show_results: bool = False,
        ax: plt.Axes | None = None,
        progress_bar: bool = True,
        blend: bool = False,
        save_probabilities: bool = False,
        **kwargs: Any,
    ) -> Path:
        """
        Use a trained model to predict on a TIF file, patch by patch.

        The bands of the file are selected and normalized as during training, based on
        the data module parameters saved in the checkpoint.

        Args:
            tif_file_path: Path to the input TIF file.
            checkpoint_path: Path to the model checkpoint.
            out_file_path: Output path. Writes to a "predictions" subfolder if None.
            batch_size: Number of patches to predict at once.
            patch_size: Size of the patches. Read from the checkpoint by default.
            show_results: If True, plot the prediction.
            ax: Matplotlib Axes to plot on if show_results is True.
            progress_bar: If True, show a progress bar.
            blend: If True, average overlapping patch predictions, weighted towards the
                center of each patch, instead of only keeping the center of each patch.
                This avoids visible seams between patches.
            save_probabilities: If True, also write the class probabilities of a
                segmentation model as float32 to
                "<out_file_path stem>_probabilities.tif", with one band per class.
            **kwargs: Passed on to eotorch.inference.inference.predict_on_tif_generic,
                e.g. class_mapping to override the one saved in the checkpoint.

        Returns:
            The path to the produced TIF file, or the plot if show_results is True.
        """
        from eotorch.inference.inference import predict_on_tif_generic

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        module = cls.load_from_checkpoint(
            checkpoint_path, map_location=device, **_full_checkpoint_load_kwargs(cls)
        ).eval()
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        datamodule_params = checkpoint.get("datamodule_hyper_parameters") or {}

        patch_size = patch_size or datamodule_params.get("patch_size")
        if not patch_size:
            raise ValueError(
                "No patch_size found in the checkpoint, please provide it as an argument."
            )

        module._set_input_preprocessing(datamodule_params)
        dataset_args = datamodule_params.get("dataset_args", {})
        if "class_mapping" in kwargs:
            dataset_args = {**dataset_args, "class_mapping": kwargs["class_mapping"]}
        settings = module._inference_settings(dataset_args)
        return predict_on_tif_generic(
            tif_file_path=tif_file_path,
            patch_size=patch_size,
            batch_size=batch_size,
            out_file_path=out_file_path,
            show_results=show_results,
            ax=ax,
            progress_bar=progress_bar,
            blend=blend,
            save_probabilities=save_probabilities,
            **{**settings, **kwargs},
        )


class SegmentationTask(_TaskMixin, SemanticSegmentation):
    #: Label of the first class in the label files of the training data, set when
    #: predicting. Predicted class indices are shifted by it.
    label_offset = 0

    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        model: str = "deepresunet",
        backbone: str = "resnet50",
        weights: WeightsEnum | str | bool | None = None,
        task: str = "multiclass",
        num_filters: int | None = None,
        loss: str | dict[str, float] = "ce",
        loss_kwargs: dict[str, dict[str, Any]] | None = None,
        class_weights: Tensor | list[float] | None = None,
        pos_weight: Tensor | float | None = None,
        ignore_index: int | None = -1,
        lr: float = 1e-3,
        freeze_backbone: bool = False,
        freeze_decoder: bool = False,
        model_kwargs: dict[str, Any] | None = None,
        lr_scheduler: dict[str, Any] | None = None,
        class_names: list[str] | None = None,
    ):
        """
        Semantic segmentation, based on TorchGeo's SemanticSegmentation task.

        Args:
            num_classes: Number of classes. Use 1 for binary segmentation.
            in_channels: Number of input channels.
            model: Model name, see :func:`create_model`.
            backbone: Encoder of smp models.
            weights: Initial weights, see :func:`create_model`.
            task: One of "binary", "multiclass" or "multilabel".
            num_filters: Number of filters for models with that parameter.
            loss: Loss name, or a dict of loss names and weights to combine,
                see :func:`eotorch.models.loss.segmentation_loss`.
            loss_kwargs: Extra keyword arguments per loss name.
            class_weights: Weight of each class in the "ce" loss.
            pos_weight: Weight of positive examples in the "bce" loss.
            ignore_index: Label value to ignore in the loss and metrics. Patches
                containing only this value are skipped. The default of -1 is the
                value of unlabelled pixels in eotorch datasets (the nodata_value of
                the label files).
            lr: Learning rate.
            freeze_backbone: Whether to freeze the encoder of the model.
            freeze_decoder: Whether to freeze the decoder of the model.
            model_kwargs: Additional keyword arguments for the model.
            lr_scheduler: Learning rate scheduler configuration: the name of a scheduler
                in torch.optim.lr_scheduler as "type", optionally the metric to
                "monitor", and the arguments of the scheduler. The default is
                {"type": "ReduceLROnPlateau", "patience": 10, "min_lr": 1e-6, "factor": 0.2}.
                Another example: {"type": "CosineAnnealingLR", "T_max": 100, "eta_min": 1e-6}
            class_names: Class names, used for the names of the per-class metrics.
        """
        self.weights = weights
        self.num_outputs = num_classes
        super().__init__(
            model=model,
            backbone=backbone,
            weights=weights,
            in_channels=in_channels,
            task=task,
            num_classes=num_classes,
            num_labels=num_classes,
            labels=class_names,
            num_filters=num_filters,
            pos_weight=pos_weight,
            loss=loss,
            class_weights=class_weights,
            ignore_index=ignore_index,
            lr=lr,
            freeze_backbone=freeze_backbone,
            freeze_decoder=freeze_decoder,
        )

    def configure_losses(self) -> None:
        self.criterion = segmentation_loss(
            self.hparams["loss"],
            task=self.hparams["task"],
            num_classes=self.hparams["num_classes"],
            ignore_index=self.hparams["ignore_index"],
            class_weights=self.hparams["class_weights"],
            pos_weight=self.hparams["pos_weight"],
            loss_kwargs=self.hparams["loss_kwargs"],
        )

    def configure_metrics(self) -> None:
        """Initialize the metrics, named consistently with TerraTorch.

        * mIoU, F1_Score, Accuracy: averaged over classes (macro)
        * Pixel_Accuracy: averaged over pixels (micro)
        * IoU_<class>, Class_Accuracy_<class>, Class_F1_<class>: per class
          (not for binary segmentation)
        """
        task = self.hparams["task"]
        num_classes = self.hparams["num_classes"]
        args = {
            "task": task,
            "num_classes": num_classes,
            "num_labels": num_classes,
            "ignore_index": self.hparams["ignore_index"],
        }
        metrics = {
            "mIoU": JaccardIndex(**args, average="macro"),
            "F1_Score": F1Score(**args, average="macro"),
            "Accuracy": Accuracy(**args, average="macro"),
            "Pixel_Accuracy": Accuracy(**args, average="micro"),
        }
        if task != "binary":
            labels = self.hparams["class_names"] or [str(i) for i in range(num_classes)]
            for name, metric_cls, prefix in [
                ("IoU", JaccardIndex, "IoU_"),
                ("Class_Accuracy", Accuracy, "Class_Accuracy_"),
                ("Class_F1", F1Score, "Class_F1_"),
            ]:
                metrics[name] = ClasswiseWrapper(
                    metric_cls(**args, average=None), labels=labels, prefix=prefix
                )
        metrics = MetricCollection(metrics, compute_groups=False)
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def _step(self, batch: dict[str, Tensor], stage: str) -> tuple:
        x, y = batch["image"], batch["mask"]
        if y.ndim == 4:
            y = y.squeeze(1)

        ignore_index = self.hparams["ignore_index"]
        if ignore_index is not None:
            labelled = (y != ignore_index).flatten(1).any(1)
            if not labelled.any():
                return None, x, y, None
            x, y = x[labelled], y[labelled]

        # (B, C, H, W) logits, or (B, H, W) for binary segmentation
        y_hat = self(x).squeeze(1)
        target = y if self.hparams["task"] == "multiclass" else y.float()
        loss = self.criterion(y_hat, target)
        self.log(
            f"{stage}_loss",
            loss,
            batch_size=x.shape[0],
            prog_bar=stage == "train",
            on_epoch=True,
        )
        getattr(self, f"{stage}_metrics").update(y_hat, y)
        return loss, x, y, y_hat

    def _hard_predictions(self, y_hat: Tensor) -> Tensor:
        if self.hparams["task"] == "multiclass":
            return y_hat.argmax(dim=1)
        return (y_hat > 0).long()

    def training_step(
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        return self._step(batch, "train")[0]

    def validation_step(
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        loss, x, y, y_hat = self._step(batch, "val")
        if loss is not None:
            sample = {
                "image": x[0],
                "mask": y[0].unsqueeze(0),
                "prediction": self._hard_predictions(y_hat)[0],
            }
            self._log_figure(batch_idx, sample)

    def test_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        self._step(batch, "test")

    @torch.inference_mode()
    def predict_probabilities(self, batch: Tensor | np.ndarray) -> Tensor:
        """Class probabilities (B, C, H, W) for a batch of images."""
        y_hat = self(self._prepare_input(batch))
        if self.hparams["task"] == "multiclass":
            return y_hat.softmax(dim=1)
        return y_hat.sigmoid()

    def classes_from_probabilities(self, probs: np.ndarray) -> np.ndarray:
        """Class indices (..., H, W) from probabilities (..., C, H, W).

        For multilabel segmentation, one binary map (..., L, H, W) per label.
        """
        if self.hparams["task"] == "multiclass":
            classes = probs.argmax(axis=-3)
        else:
            classes = probs > 0.5
            if self.hparams["task"] == "binary":
                classes = classes[..., 0, :, :]
        classes = classes.astype("uint8")
        return classes + self.label_offset

    def predict_class(self, batch: Tensor | np.ndarray) -> np.ndarray:
        """Class indices (B, H, W) for a batch of images, or (B, L, H, W) for multilabel."""
        probs = self.predict_probabilities(batch).cpu().numpy()
        return self.classes_from_probabilities(probs)

    def _inference_settings(self, dataset_args: dict[str, Any]) -> dict[str, Any]:
        if "label_offset" in dataset_args:
            self.label_offset = dataset_args["label_offset"]
            nodata = dataset_args.get("nodata_value")
        else:
            # Checkpoints from before nodata_value replaced reduce_zero_label
            reduce_zero_label = dataset_args.get("reduce_zero_label", False)
            self.label_offset = 1 if reduce_zero_label else 0
            nodata = 0 if reduce_zero_label else None
        if nodata is not None and not 0 <= nodata <= 255:
            nodata = None  # does not fit into the uint8 predictions
        count = self.num_outputs if self.hparams["task"] == "multilabel" else 1
        return {
            "prediction_func": self.predict_probabilities,
            "postprocess": self.classes_from_probabilities,
            "class_mapping": dataset_args.get("class_mapping"),
            "count": count,
            # Predictions use the labels of the files, including their nodata value
            "nodata": nodata,
        }


class RegressionTask(_TaskMixin, PixelwiseRegression):
    #: Factor by which the predicted variances are multiplied at inference, see
    #: :meth:`calibrate_variance`. Saved in and restored from checkpoints.
    variance_scale: float = 1.0

    def __init__(
        self,
        in_channels: int,
        num_outputs: int = 1,
        model: str = "deepresunet",
        backbone: str = "resnet50",
        weights: WeightsEnum | str | bool | None = None,
        num_filters: int | None = None,
        loss: str = "mse",
        lr: float = 1e-3,
        freeze_backbone: bool = False,
        freeze_decoder: bool = False,
        model_kwargs: dict[str, Any] | None = None,
        lr_scheduler: dict[str, Any] | None = None,
        output_names: list[str] | None = None,
        loss_kwargs: dict[str, Any] | None = None,
    ):
        """
        Pixelwise regression, based on TorchGeo's PixelwiseRegression task.

        Pixels where the target is NaN are left out of the loss and metrics, e.g. for
        sparse labels. Regression datasets of eotorch read pixels without a target
        as NaN.

        With ``loss="gaussian_nll"`` or ``loss="beta_nll"``, the model predicts a
        variance (uncertainty) per pixel along with the mean. "gaussian_nll" is the
        Gaussian negative log likelihood (:class:`torch.nn.GaussianNLLLoss`), and
        "beta_nll" weights it per pixel by the predicted variance ** beta
        (:class:`eotorch.models.loss.BetaGaussianNLLLoss`, beta = 0.5 by default), which
        keeps badly fit pixels from being ignored and the variances from collapsing.
        The model must return a ``(mean, variance, ...)`` tuple; "xception" is set to do
        so automatically (``returns="variances_exp"``) unless ``returns`` is given in
        ``model_kwargs``.

        The metrics are computed on the mean. Models with a variance also log the
        Gaussian NLL (``<stage>_nll``) and the mean of (target - mean)² / variance
        (``<stage>_variance_ratio``): about 1 if the variances are calibrated, above 1
        if they are too small. :meth:`calibrate_variance` corrects the variances by this
        factor after training.

        Args:
            in_channels: Number of input channels.
            num_outputs: Number of values to predict per pixel.
            model: Model name, see :func:`create_model`.
            backbone: Encoder of smp models.
            weights: Initial weights, see :func:`create_model`.
            num_filters: Number of filters for models with that parameter.
            loss: One of "mse", "mae", "huber", "smoothl1", "gaussian_nll" or
                "beta_nll".
            lr: Learning rate.
            freeze_backbone: Whether to freeze the encoder of the model.
            freeze_decoder: Whether to freeze the decoder of the model.
            model_kwargs: Additional keyword arguments for the model.
            lr_scheduler: Learning rate scheduler configuration, see SegmentationTask.
                E.g. ``{"type": "ReduceLROnPlateau", "monitor": "val_RMSE",
                "patience": 10, "factor": 0.2, "min_lr": 1e-6}`` to lower the learning
                rate when the error of the mean stops improving, instead of the loss.
            output_names: Names of the outputs, used for the metrics if num_outputs > 1.
            loss_kwargs: Keyword arguments for the loss, e.g. ``{"beta": 0.5}`` for
                "beta_nll".
        """
        self.weights = weights
        self.num_outputs = num_outputs
        super().__init__(
            model=model,
            backbone=backbone,
            weights=weights,
            in_channels=in_channels,
            num_outputs=num_outputs,
            labels=output_names,
            num_filters=num_filters,
            loss=loss,
            lr=lr,
            freeze_backbone=freeze_backbone,
            freeze_decoder=freeze_decoder,
        )

    @property
    def predicts_variance(self) -> bool:
        """Whether the model predicts a variance along with the mean."""
        return self.hparams["loss"] in VARIANCE_LOSSES

    def _model_kwargs(self) -> dict[str, Any]:
        kwargs = super()._model_kwargs()
        model_cls = MODEL_MAPPING.get(self.hparams["model"])
        if (
            self.predicts_variance
            and model_cls is not None
            and issubclass(model_cls, XceptionSDB)
            and "returns" not in kwargs
        ):
            kwargs = {**kwargs, "returns": "variances_exp"}
        return kwargs

    def configure_losses(self) -> None:
        losses = {
            "mse": nn.MSELoss,
            "mae": nn.L1Loss,
            "huber": nn.HuberLoss,
            "smoothl1": nn.SmoothL1Loss,
            "gaussian_nll": nn.GaussianNLLLoss,
            "beta_nll": BetaGaussianNLLLoss,
        }
        if self.hparams["loss"] not in losses:
            raise ValueError(f"Unknown loss: {self.hparams['loss']}")
        # Checkpoints from before loss_kwargs don't have it
        loss_kwargs = self.hparams.get("loss_kwargs") or {}
        self.criterion = losses[self.hparams["loss"]](**loss_kwargs)

    def configure_metrics(self) -> None:
        super().configure_metrics()
        # Mean of (target - mean)² / variance over the labelled pixels, for models
        # with a variance
        self.train_variance_ratio = MeanMetric()
        self.val_variance_ratio = MeanMetric()
        self.test_variance_ratio = MeanMetric()

    def _split_output(
        self, output: Tensor | tuple[Tensor, ...]
    ) -> tuple[Tensor, Tensor | None]:
        """Mean and variance maps of a model output; the variance is None if not used."""
        if not self.predicts_variance:
            if isinstance(output, (tuple, list)):
                output = output[0]
            return output, None
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise ValueError(
                f'loss="{self.hparams["loss"]}" requires a model that returns '
                "(mean, variance), "
                f"but {type(self.model).__name__} returned a single tensor."
            )
        return output[0], output[1]

    def _valid_pixels(self, y_hat: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Pixels as rows of (N, num_outputs), without those where the target is NaN."""
        y_hat = y_hat.movedim(1, -1).flatten(0, -2)
        y = y.movedim(1, -1).flatten(0, -2)
        valid = y.isfinite().all(dim=-1)
        y_hat, y = y_hat[valid], y[valid]
        # Metrics for a single output expect a vector
        return y_hat.squeeze(-1), y.squeeze(-1)

    def _step(self, batch: dict[str, Tensor], stage: str) -> tuple:
        x, y = batch["image"], batch["mask"]
        if y.ndim == 3:
            y = y.unsqueeze(1)
        y_hat_map, variance_map = self._split_output(self(x))
        y_hat, y_valid = self._valid_pixels(y_hat_map, y)
        if not len(y_valid):
            return None, x, y, y_hat_map

        if variance_map is None:
            loss = self.criterion(y_hat, y_valid.float())
        else:
            variance, _ = self._valid_pixels(variance_map, y)
            loss = self.criterion(y_hat, y_valid.float(), variance)
            self._log_variance_metrics(stage, y_hat, y_valid, variance, x.shape[0])
        self.log(
            f"{stage}_loss",
            loss,
            batch_size=x.shape[0],
            prog_bar=stage == "train",
            on_epoch=True,
        )
        getattr(self, f"{stage}_metrics").update(y_hat, y_valid)
        return loss, x, y, y_hat_map

    def _log_variance_metrics(
        self, stage: str, y_hat: Tensor, y: Tensor, variance: Tensor, batch_size: int
    ) -> None:
        """Log the Gaussian NLL and the variance ratio of the labelled pixels."""
        y_hat, y = y_hat.detach().float(), y.float()
        variance = variance.detach().float().clamp(min=1e-6)
        nll = nn.functional.gaussian_nll_loss(y_hat, y, variance)
        self.log(
            f"{stage}_nll", nll, batch_size=batch_size, on_step=False, on_epoch=True
        )
        ratio = getattr(self, f"{stage}_variance_ratio")
        # Averaged over all labelled pixels of the epoch, not per batch
        ratio.update((y_hat - y) ** 2 / variance)
        self.log(
            f"{stage}_variance_ratio",
            ratio,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
        )

    def calibrate_variance(
        self,
        trainer: L.Trainer,
        datamodule: LightningDataModule | None = None,
        dataloaders: DataLoader | None = None,
    ) -> float:
        """Fit the factor by which the predicted variances are multiplied at inference.

        Networks trained with a Gaussian NLL tend to predict too small variances on new
        data, as they fit the training data better than they generalize. σ scaling
        (Laves et al., "Well-calibrated regression uncertainty in medical imaging with
        deep learning", MIDL 2020) multiplies all variances by the single factor that
        minimizes the Gaussian NLL on held-out data: the mean of
        (target - mean)² / variance over its labelled pixels. The predicted means don't
        change.

        Runs ``trainer.validate`` on the validation data of ``datamodule`` (or on
        ``dataloaders``) and sets :attr:`variance_scale`. The factor is applied by
        :meth:`predict_value` and :meth:`predict_on_tif_file`, and saved with the
        checkpoints written afterwards, e.g. with
        ``trainer.save_checkpoint(path, weights_only=True)``. Training and validation
        metrics always use the uncalibrated variances. Calibrate again after
        fine-tuning the model.

        Args:
            trainer: Trainer to run the validation with.
            datamodule: Data module whose validation data is used. Pass it rather than
                only its dataloaders, as it also normalizes the images.
            dataloaders: Dataloaders to use instead of those of a data module.

        Returns:
            The variance factor (σ is multiplied by its square root).
        """
        if not self.predicts_variance:
            raise ValueError(
                f'The model doesn\'t predict a variance (loss="{self.hparams["loss"]}").'
            )
        results = trainer.validate(
            self, datamodule=datamodule, dataloaders=dataloaders, verbose=False
        )
        # Several dataloaders get a "/dataloader_idx_<i>" suffix; use the first one
        ratio = next(
            value
            for key, value in results[0].items()
            if key.startswith("val_variance_ratio")
        )
        self.variance_scale = float(ratio)
        return self.variance_scale

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        super().on_save_checkpoint(checkpoint)
        checkpoint["variance_scale"] = self.variance_scale

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        super().on_load_checkpoint(checkpoint)
        self.variance_scale = float(checkpoint.get("variance_scale", 1.0))

    def training_step(
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        return self._step(batch, "train")[0]

    def validation_step(
        self, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        loss, x, y, y_hat = self._step(batch, "val")
        if loss is not None and self.num_outputs == 1:
            sample = {"image": x[0], "mask": y[0, 0], "prediction": y_hat[0, 0]}
            self._log_figure(batch_idx, sample)

    def test_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        self._step(batch, "test")

    @torch.inference_mode()
    def predict_value(self, batch: Tensor | np.ndarray) -> np.ndarray:
        """Predicted values (B, num_outputs, H, W) for a batch of images.

        For models with a variance, the predicted variances follow the values:
        (B, 2 * num_outputs, H, W). They are multiplied by :attr:`variance_scale`.
        """
        mean, variance = self._split_output(self(self._prepare_input(batch)))
        if variance is not None:
            mean = torch.cat([mean, variance * self.variance_scale], dim=1)
        return mean.float().cpu().numpy()

    def _inference_settings(self, dataset_args: dict[str, Any]) -> dict[str, Any]:
        bands_per_output = 2 if self.predicts_variance else 1
        return {
            "prediction_func": self.predict_value,
            "dtype": "float32",
            "count": bands_per_output * self.num_outputs,
            "nodata": np.nan,
        }
