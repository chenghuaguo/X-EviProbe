from typing import Any, Dict

import torch
from jaxtyping import Float, jaxtyped
from torch import Tensor
from typeguard import typechecked

from graph_uq.config.uncertainty import UncertaintyModelType
from graph_uq.data import Data
from graph_uq.metric import Metric
from graph_uq.model.base import BaseModel
from graph_uq.model.prediction import Prediction
from graph_uq.uncertainty.base import BaseUncertaintyModel


class UncertaintyPropModelEviEvidence(BaseUncertaintyModel):
    """Uncertainty model that relates to evidence"""

    uncertainty_model_type: UncertaintyModelType = UncertaintyModelType.EVIDENCE_EVI_PROP

    def __init__(self, 
                *args,
                add_self_loops: bool = False,
                alpha: float = 1e-2,
                num_iterations: int = 2,
                diffusion: Dict[str, Any] = {},
                **kwargs,
                ):
        super().__init__(diffusion=diffusion)
        self.add_self_loops = add_self_loops
        self.alpha = alpha
        self.num_iterations = num_iterations
        
    @jaxtyped(typechecker=typechecked)
    def __call__(
        self, data: Data, model: BaseModel, prediction: Prediction
    ) -> dict[Metric, Float[Tensor, " num_nodes"]]:
        """Computes the total evidence for a sample (the sum of evidences for all classes)

        Args:
            data (Data): The data for which to make uncertainty estimates
            model (BaseModel): The model for which to make uncertainty estimates
            prediction (Prediction): The prediction of the model on the data. For most estimators, this should be used instead using `model` and `data` directly.

        Returns:
            dict[Metric, Float[Tensor, 'num_nodes']]: The uncertainty estimates
        """
        uncertainties = {}
        for propagated in (True, False):
            evidence = prediction.get_evidence(propagated=propagated)

            if evidence is not None:
                #vacuity = data.num_classes/evidence.sum(-1).mean(0)
                vacuity = evidence.sum(-1).mean(0)
                diffused_vacuity = data.label_propagation_diffusion(
                        vacuity.unsqueeze(-1),
                        self.num_iterations,
                        alpha=self.alpha,
                        add_self_loops=False,
                    )[-1].squeeze(-1)
                uncertainties[
                    Metric(
                        propagated=propagated,
                        uncertainty_model_type=self.uncertainty_model_type,
                    )
                #] = diffused_vacuity
                ] = data.num_classes / diffused_vacuity
                #] = data.num_classes / vacuity
        return uncertainties
