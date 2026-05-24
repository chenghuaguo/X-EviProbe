import logging
from copy import deepcopy

import torch.distributions as D
import torch.nn.functional as F
from jaxtyping import Float, Shaped, jaxtyped
from torch import Tensor
from typeguard import typechecked

from graph_uq.config.trainer import LossFunctionType, TrainerConfig
from graph_uq.data.data import Data
from graph_uq.logging.logger import Logger
from graph_uq.metric import DatasetSplit, Metric, MetricName
from graph_uq.model.prediction import Prediction
from graph_uq.model.egnn import EGNN
from graph_uq.trainer.sgd import SGDTrainer
from graph_uq.trainer.loss import entropy_regularization, uce_loss
import torch_geometric.nn as tgnn
import time


class EGNNTrainer(SGDTrainer):
    """Trainer that trains a EGNN."""

    def __init__(self, config: TrainerConfig):
        super().__init__(config)
        self.entropy_regularization_loss_weight = config[
            "entropy_regularization_loss_weight"
        ]
        self.teacher_config = deepcopy(config["teacher"])

    @jaxtyped(typechecker=typechecked)
    def uce_loss(
        self,
        batch: Data,
        prediction: Prediction,
        epoch_idx: int,
        which: DatasetSplit,
        loss_weights: Float[Tensor, "mask_size"] | None = None,
    ) -> Float[Tensor, ""]:
        """Computes the uncertainty cross entropy loss (UCE loss)"""
        alpha = prediction.alpha
        assert alpha is not None and alpha.size(0) == 1
        alpha = alpha.mean(0)
        mask = batch.get_mask(which) & (batch.y < prediction.num_classes)
        uce = uce_loss(alpha[mask], batch.y[mask])
        if loss_weights is not None:
            uce *= loss_weights
        return uce.mean()

    @jaxtyped(typechecker=typechecked)
    def entropy_regularization(
        self,
        batch: Data,
        prediction: Prediction,
        which: DatasetSplit,
        loss_weights: Float[Tensor, "mask_size"] | None = None,
        approximate: bool = True,
    ) -> Float[Tensor, ""]:
        """Computes the regularizer for the entropy of the outputted distribution."""
        mask = batch.get_mask(which) & (batch.y < prediction.num_classes)
        alpha = prediction.alpha
        assert alpha is not None and alpha.size(0) == 1
        alpha = alpha.mean(0)
        reg = entropy_regularization(alpha[mask], approximate=approximate)
        if loss_weights is not None:
            reg *= loss_weights
        return reg.mean()
    
    @jaxtyped(typechecker=typechecked)
    def loss(
        self,
        batch: Data,
        prediction: Prediction,
        epoch_idx: int,
        which: str,
        loss_weights: Float[Tensor, "mask_size"] | None = None,
        approximate: bool = True,
    ) -> dict[Metric, float | int | Shaped[Tensor, ""]]:
        """Computes the entire training objective, i.e. UCE loss and entropy regularization."""
        uce_loss = self.uce_loss(
            batch, prediction, epoch_idx, which, loss_weights=loss_weights
        )
        entropy_reg = self.entropy_regularization(
            batch, prediction, which, loss_weights=loss_weights, approximate=approximate
        )

        total_loss = uce_loss + self.entropy_regularization_loss_weight * entropy_reg
        return {
            Metric(
                name=MetricName.LOSS, dataset_split=which, propagated=True
            ): total_loss,
            Metric(
                name=MetricName.UCE_LOSS, dataset_split=which, propagated=True
            ): uce_loss,
            Metric(
                name=MetricName.ENTROPY_REGULARIZATION_LOSS,
                dataset_split=which,
                propagated=True,
            ): entropy_reg,
        }

    @jaxtyped(typechecker=typechecked)
    def fit(
        self, model: EGNN, data: Data, logger: Logger
    ) -> dict[Metric, list[float | int | Shaped[Tensor, ""]]]:
        """Performs training with potentiall a teacher model.

        Args:
            model (EGNN): The model to train
            data (Data): The data to train on

        Returns:
            dict[Metric, list[float | int | Shaped[Tensor, '']]]: The metrics
        """
        
        metrics = {}
        start_time = time.time()
        assert (model.teacher is None and self.teacher_config is None) or (
            model.teacher is not None and self.teacher_config is not None
        ), "Either both or none of model.teacher and teacher must be specified"
        if self.teacher_config is not None:
            assert model.teacher is not None
            from graph_uq.trainer.build import get_trainer

            trainer = get_trainer(self.teacher_config)
            if self.verbose:
                logging.info("Training teacher model")
            metrics |= {
                k + Metric(teacher="teacher"): v
                for k, v in trainer.fit(model.teacher, data, logger).items()
            }

        if self.verbose:
            logging.info("Training student model")
        metrics |= super().fit(model, data, logger)
        end_time = time.time()
        logger.log_value(key='Train_time', value=round(end_time - start_time, 2))
        return metrics
