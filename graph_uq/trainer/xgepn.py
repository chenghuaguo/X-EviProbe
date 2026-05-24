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
from graph_uq.model.gepn import GEPN
from graph_uq.trainer.sgd import SGDTrainer
from graph_uq.trainer.loss import entropy_regularization, uce_loss
import torch
import time

class XGEPNTrainer(SGDTrainer):
    """Trainer that trains a SGNN."""

    def __init__(self, config: TrainerConfig):
        super().__init__(config)
        # self.kl_divergence_loss_weight = config["kl_divergence_loss_weight"]
        self.teacher_config = deepcopy(config["teacher"])
        self.entropy_regularization_loss_weight = config[
            "entropy_regularization_loss_weight"
        ]
        self.ice_mse_loss_weight = config["ice_mse_loss_weight"]
        self.s_in = config["s_in"]
        self.pcl_loss_weight = config["pcl_loss_weight"]
        self.probability_reg_weight = config["probability_reg_weight"]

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


    @jaxtyped(typechecker=typechecked)  # apply to all nodes
    def ice_mse(
        self,
        batch: Data,
        prediction: Prediction,
        epoch_idx: int,
        which: DatasetSplit,
        loss_weights: Float[Tensor, "mask_size"] | None = None,
    ) -> Float[Tensor, ""]:
        """Compute the MSE loss between the predicted alpha and projected alpha by the teacher's probability"""
        projected_evidence = prediction.alpha
        evidence_loss = F.mse_loss(prediction.alpha_prior, projected_evidence, reduction="none")
        return evidence_loss.mean()

    @jaxtyped(typechecker=typechecked)  # apply to all nodes
    def pcl(
        self,
        batch: Data,
        prediction: Prediction,
        epoch_idx: int,
        which: DatasetSplit,
        loss_weights: Float[Tensor, "mask_size"] | None = None,
    ) -> Float[Tensor, ""]:
        predicted_labels = prediction.teacher_probabilities.mean(0).max(dim=-1)[1].long()
        conf = prediction.teacher_probabilities[
            torch.arange(prediction.teacher_probabilities.size(0)),
            torch.arange(prediction.teacher_probabilities.size(1)),
            predicted_labels,
        ]
        ratio = (1 - conf) / conf
        total_evidence = prediction.alpha.sum(dim=-1)
        num_classes = prediction.num_classes
        pcl_reg = (
            F.relu(self.s_in - total_evidence) ** 2
            + ratio * F.relu(total_evidence - num_classes) ** 2
        )
        return pcl_reg.mean()

    @jaxtyped(typechecker=typechecked)
    def loss(
        self,
        batch: Data,
        prediction: Prediction,
        epoch_idx: int,
        which: DatasetSplit,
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
        # probability_reg = self.probability_kl(
        #     batch, prediction, epoch_idx, which, loss_weights=loss_weights
        # )
        total_loss = uce_loss + self.entropy_regularization_loss_weight * entropy_reg 
        if self.ice_mse_loss_weight is not None:
            evidence_loss = self.ice_mse(
                batch, prediction, epoch_idx, which, loss_weights=loss_weights
            )
            total_loss += self.ice_mse_loss_weight * evidence_loss

        if self.pcl_loss_weight is not None:
            pcl_loss = self.pcl(
                batch, prediction, epoch_idx, which, loss_weights=loss_weights
            )
            total_loss += self.pcl_loss_weight * pcl_loss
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
            Metric(
                name=MetricName.EVIDENCE_MSE_LOSS,
                dataset_split=which,
                propagated=self.train_with_propagated_prediction,
            ): evidence_loss,
            Metric(
                name=MetricName.PCONF_LOSS,
                dataset_split=which,
                propagated=self.train_with_propagated_prediction,
            ): pcl_loss,
        }

    @jaxtyped(typechecker=typechecked)
    def fit(
        self, model: GEPN, data: Data, logger: Logger, cache_args: dict = None, **kwargs
    ) -> dict[Metric, list[float | int | Shaped[Tensor, ""]]]:
        """Performs training with potentiall a teacher model.

        Args:
            model (ONE): The model to train
            data (Data): The data to train on
            cache_args (dict): Cache arguments for teacher model caching (optional)

        Returns:
            dict[Metric, list[float | int | Shaped[Tensor, '']]]: The metrics
        """
        metrics = {}

        assert (model.teacher is None and self.teacher_config is None) or (
            model.teacher is not None and self.teacher_config is not None
        ), "Either both or none of model.teacher and teacher must be specified"
        if self.teacher_config is not None:
            assert model.teacher is not None
            from graph_uq.trainer.build import get_trainer
            from graph_uq.util.cache import (
                get_teacher_cache_dir,
                get_cache_filename,
                load_teacher_model,
                save_teacher_model,
            )

            # Teacher Caching Logic
            teacher_loaded = False
            if cache_args is not None:
                cache_dir = get_teacher_cache_dir(
                    cache_args["cache_base_dir"],
                    cache_args["dataset_name"],
                )
                cache_filename = get_cache_filename(
                    cache_args["teacher_name"],
                    cache_args["cache_components"],
                )
                
                # Try to load cached teacher model
                teacher_loaded = load_teacher_model(
                    model.teacher,
                    cache_dir,
                    cache_filename,
                    verbose=self.verbose,
                )
            
            # Train teacher if not loaded from cache
            if not teacher_loaded:
                trainer = get_trainer(self.teacher_config)
                if self.verbose:
                    logging.info("Training teacher model")
                metrics |= {
                    k + Metric(teacher="teacher"): v
                    for k, v in trainer.fit(model.teacher, data, logger).items()
                }
                
                # Save the trained teacher if caching is enabled
                if cache_args is not None:
                    save_teacher_model(
                        model.teacher,
                        cache_dir,
                        cache_filename,
                        verbose=self.verbose,
                    )
        
        # Check trainable parameters in the student model (excluding teacher and gdk_prior)
        student_trainable_params = sum(
            p.numel() for name, p in model.named_parameters() 
            if p.requires_grad and not (name.startswith('teacher.') or name.startswith('gdk_prior.'))
        )
        
        # For XGEPN, we skip student training as requested (Post-hoc method)
        if self.verbose:
            logging.info("Skipping student model training for XGEPN (Post-hoc mode)")
        
        # Transfer to device and set to eval mode
        model.eval()
        from graph_uq.config.data import DatasetSplit
        
        epoch_metrics = {}
        
        with torch.no_grad():
            # Ensure teacher is in eval mode
            if model.teacher is not None:
                model.teacher.eval()
                
            prediction: Prediction = model.predict(data, num_samples=1)
            
            # Compute metrics on all dataset splits
            metrics_dict = self.any_steps(
                [split for split in DatasetSplit],
                data,
                prediction,
                epoch_idx=0,
            )
            
            for name, value in metrics_dict.items():
                epoch_metrics[name] = [value]
        
        metrics |= epoch_metrics
        logger.log_value(key='Train_time', value=0)
        return metrics

        # Original training logic for student model with trainable parameters
        # if self.verbose:
        #     logging.info(f"Training student model (trainable parameters: {student_trainable_params})")
        
        # start_time = time.time()
        # metrics |= super().fit(model, data, logger)
        # end_time = time.time()
        # logger.log_value(key='Train_time', value=round(end_time - start_time, 2))
        # return metrics
