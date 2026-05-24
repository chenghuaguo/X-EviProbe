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


class UncertaintyPropModelDissonance(BaseUncertaintyModel):
    """Uncertainty model that relates to evidence"""

    uncertainty_model_type: UncertaintyModelType = UncertaintyModelType.DISSONANCE_PROP

    def __init__(self, 
                *args,
                add_self_loops: bool = False,
                alpha: float = 0.5,
                num_iterations: int = 2,
                diffusion: Dict[str, Any] = {},
                **kwargs,
                ):
        super().__init__(diffusion=diffusion)
        self.add_self_loops = add_self_loops
        self.alpha = alpha
        print(self.alpha)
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
            probabilities = prediction.get_probabilities(propagated=propagated)
            logits = prediction.get_logits(propagated=propagated)
            if evidence is not None:
                vacuity = data.num_classes/evidence.sum(-1).mean(0)
                diffused_vacuity = data.label_propagation_diffusion(
                        vacuity.unsqueeze(-1),
                        self.num_iterations,
                        alpha=self.alpha,
                        add_self_loops=False,
                    )[-1].squeeze(-1)
                
                final_prob = (1 - diffused_vacuity.unsqueeze(-1)) * probabilities.mean(0) + diffused_vacuity.unsqueeze(-1) / data.num_classes
                #u_agg = data.num_classes/ diffused_vacuity.unsqueeze(-1)
                #final_prob = (1 - u_agg) * probabilities.mean(0) + u_agg / data.num_classes

                uncertainties[
                    Metric(
                        propagated=propagated,
                        uncertainty_model_type=self.uncertainty_model_type,
                    )
                ] = -final_prob.max(-1).values
        return uncertainties

