    

from abc import abstractmethod
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int, jaxtyped
from torch import Tensor
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import dropout_edge
from typeguard import typechecked
import numpy as np
from sklearn.linear_model import LogisticRegression

from graph_uq.config.model import Activation, ModelConfig, KernelType
from graph_uq.data.data import Data
from graph_uq.experiment import experiment
from graph_uq.model.base import BaseModel
from graph_uq.model.nn import Linear
from graph_uq.model.prediction import Prediction
from graph_uq.util import apply_to_optional_tensors


import torch_geometric.nn as tgnn

class XGEPN(BaseModel):
    @typechecked
    def __init__(self, config: ModelConfig, data: Data):
        from graph_uq.model.build import get_model

        super().__init__(config)
        self.dropout = config["dropout"]
        if config["teacher"] is not None:
            self.teacher = get_model(config["teacher"], data)
        else:
            self.teacher = None
        if config["gdk_prior"] is not None:
            self.gdk_prior = get_model(config["gdk_prior"], data)
        else:
            self.gdk_prior = None
        assert config["backbone"] is not None

        self.cached = config["cached"]
        
        # Store training data embeddings and labels for similarity-based evidence
        self.train_data = data
        self.cached_train_embeddings = None
        self.cached_train_labels = None
        self.cached_train_pred_labels = None
        self.cached_val_embeddings = None
        self.cached_val_labels = None
        self.cached_val_pred_labels = None
        
        # Kernel configuration
        self.kernel_type = config.get("kernel_type", KernelType.GAUSSIAN)
        self.gaussian_bandwidth = config.get("gaussian_bandwidth", 1)
        self.laplace_scale = config.get("laplace_scale", 3.0)
        self.polynomial_degree = config.get("polynomial_degree", 2)
        self.polynomial_coef = config.get("polynomial_coef", 1.0)
        self.sigmoid_scale = config.get("sigmoid_scale", 1.0)
        self.sigmoid_shift = config.get("sigmoid_shift", 0.0)
        
        # Evidence coefficient for base_evidence
        self.base_evidence_coef = config.get("base_evidence_coef", 1.0)
        
        # Evidence coefficient for negative_evidence_col
        self.negative_evidence_col_coef = config.get("negative_evidence_col_coef", 1.0)
        
        # Evidence coefficient for boundary bound
        self.boundary_bound_coef = config.get("boundary_bound_coef", 1.0)
        
        # Temperature scaling coefficients (Evidence-Driven Dynamic Temperature Scaling)
        self.temp_risk_lambda1 = config.get("temp_risk_lambda1", 1.0) # lambda1
        self.temp_missing_lambda2 = config.get("temp_missing_lambda2", 1.0) # lambda2

        # TopK parameter
        self.topk_k = config.get("topk_k", 3)
        
        self.optimized_weights = None

        self._build_evidence_propagation(config)
        self.reset_cache()

    @typechecked
    def _build_evidence_propagation(self, config):
        self.evidence_propagation = tgnn.APPNP(
            K=config["num_diffusion_steps"],
            alpha=config["alpha"],
            add_self_loops=config["add_self_loops"],
            cached=False,
        )


    @property
    def prediction_changes_at_eval(self) -> bool:
        return (
            self.dropout > 0
            or (self.teacher is not None and self.teacher.prediction_changes_at_eval)
            or (self.gdk_prior is not None and self.gdk_prior.prediction_changes_at_eval)
        )


    def rational_rectifier(self, x: Tensor) -> Tensor:
        """
        Rational Rectifier Activation.
        Maps (-inf, inf) -> (0, inf).
        
        Args:
            x: Input logits
        """

        return torch.where(x >= 0, x + 1, 1.0 / (1.0 - x))

    def reset_cache(self):
        super().reset_cache()
        self.cached_prior_evidence = self.register_buffer("cached_prior_evidence", None)
        self.cached_teacher_probabilities = self.register_buffer(
            "cached_teacher_probabilities", None
        )
        self.cached_teacher_logits = self.register_buffer("cached_teacher_logits", None)
        self.cached_teacher_embeddings = self.register_buffer("cached_teacher_embeddings", None)
        self.cached_confusion_density = self.register_buffer("cached_confusion_density", None)
        # if self.gdk_prior is not None:
        #     self.gdk_prior.reset_cache()
        if self.teacher is not None:
            self.teacher.reset_cache()
        # self.backbone.reset_cache()

    @jaxtyped(typechecker=typechecked)
    def get_teacher_probabilities(
        self, batch: Data
    ) -> Float[Tensor, "num_samples num_nodes num_classes"] | None:
        """Gets the probabilities of the teacher network if used.

        Args:
            batch (Data): The batch of data.

        Returns:
            Float['num_samples num_nodes num_classes'] | None: The teacher probabilities.
        """
        if self.cached_teacher_probabilities is None and self.teacher is not None:
            self.teacher.eval()
            # Note: We don't use torch.no_grad() here to allow gradient flow
            with torch.no_grad():
                teacher_prediction: Prediction = self.teacher(batch)
                teacher_probabilities = teacher_prediction.get_probabilities(
                    propagated=True
                )
            # Detach and enable gradients for evidence computation
            teacher_probabilities = teacher_probabilities.detach().requires_grad_(True)
            if self.cached:
                self.cached_teacher_probabilities = teacher_probabilities
        else:
            teacher_probabilities = self.cached_teacher_probabilities

        return teacher_probabilities
    
    @jaxtyped(typechecker=typechecked)
    def get_teacher_logits(
        self, batch: Data
    ) -> Float[Tensor, "num_samples num_nodes num_classes"] | None:
        """Gets the logits of the teacher network if used.

        Args:
            batch (Data): The batch of data.

        Returns:
            Float['num_samples num_nodes num_classes'] | None: The teacher logits.
        """
        if self.cached_teacher_logits is None and self.teacher is not None:
            self.teacher.eval()
            # Note: We don't use torch.no_grad() here to allow gradient flow
            with torch.no_grad():
                teacher_prediction: Prediction = self.teacher(batch)
                teacher_logits = teacher_prediction.get_logits(
                    propagated=True
                )
            # Detach and enable gradients for evidence computation
            teacher_logits = teacher_logits.detach().requires_grad_(True)
            if self.cached:
                self.cached_teacher_logits = teacher_logits
        else:
            teacher_logits = self.cached_teacher_logits

        return teacher_logits


    def get_evidence_prior(
        self, batch: Data
    ) -> Float[Tensor, "num_samples num_nodes num_classes"] | None:
        """Gets the evidence prior if used.

        Args:
            batch (Data): The batch of data.

        Returns:
            Float['num_samples num_nodes num_classes'] | None: The evidence prior.
        """
        if self.cached_prior_evidence is None and self.gdk_prior is not None:
            with torch.no_grad():
                self.gdk_prior.eval()
                prior_prediction: Prediction = self.gdk_prior(batch)
                prior_evidence = prior_prediction.alpha
                if self.cached:
                    self.cached_prior_evidence = prior_evidence
        else:
            prior_evidence = self.cached_prior_evidence
        return prior_evidence

    @jaxtyped(typechecker=typechecked)
    def get_pretrained_embedding(
        self, batch: Data
    ) -> Float[Tensor, "num_samples num_nodes embedding_dim"] | None:
        """Gets the embeddings from the teacher network's backbone (not logits).

        Args:
            batch (Data): The batch of data.

        Returns:
            Float['num_samples num_nodes embedding_dim'] | None: The teacher embeddings.
        """

        if self.cached_teacher_embeddings is None and self.teacher is not None:
            self.teacher.eval()
            # Note: We don't use torch.no_grad() here to allow gradient flow for similarity computation
            with torch.no_grad():
                teacher_prediction: Prediction = self.teacher(batch)
                # Get embeddings from the backbone (before final classification layer)
                # Use layer=-2 to get the penultimate layer embeddings, not the logits (layer=-1)
                teacher_embeddings = teacher_prediction.get_embeddings(propagated=True, layer=-2)
            # Detach and enable gradients for similarity-based evidence computation
            teacher_embeddings = teacher_embeddings.detach().requires_grad_(True)
            if self.cached:
                self.cached_teacher_embeddings = teacher_embeddings
        else:
            teacher_embeddings = self.cached_teacher_embeddings

        return teacher_embeddings

    @typechecked
    def _get_train_embeddings(self) -> Tuple[Tensor, Tensor, Tensor]:

        if self.cached_train_embeddings is None:
            with torch.no_grad():
                self.teacher.eval()
                train_data = self.train_data
                train_prediction: Prediction = self.teacher(train_data)
                # Use layer=-2 to get the penultimate layer embeddings, not the logits (layer=-1)
                train_embeddings = train_prediction.get_embeddings(propagated=True, layer=-2)
                #train_embeddings = train_prediction.get_embeddings(propagated=True)  # [num_samples, num_nodes, embedding_dim]
                
                # Get logits for prediction labels
                train_logits = train_prediction.get_logits(propagated=True)  # [num_samples, num_nodes, num_classes]


                train_mask = train_data.train_mask
                

                self.cached_train_embeddings = train_embeddings[0, train_mask, :]  # [num_train_nodes, embedding_dim]
                self.cached_train_labels = train_data.y[train_mask]  # [num_train_nodes]

                train_pred_labels = train_logits[0, train_mask, :].argmax(dim=-1)
                self.cached_train_pred_labels = train_pred_labels
        
        return self.cached_train_embeddings, self.cached_train_labels, self.cached_train_pred_labels

    @typechecked
    def _get_val_embeddings_and_labels(self) -> Tuple[Tensor, Tensor, Tensor]:

        if self.cached_val_embeddings is None:
            val_data = self.train_data
            assert hasattr(val_data, 'val_mask') and val_data.val_mask is not None, \
                "Data must have val_mask for computing confusion matrix"
            val_mask = val_data.val_mask
            

            val_labels = val_data.y[val_mask]  # [num_val_nodes]


            with torch.no_grad():
                self.teacher.eval()
                

                if hasattr(self.teacher, 'reset_cache'):
                    self.teacher.reset_cache()
                
                val_prediction: Prediction = self.teacher(val_data)
                # Use layer=-2 to get the penultimate layer embeddings, not the logits (layer=-1)
                val_embeddings = val_prediction.get_embeddings(propagated=True, layer=-2)
                #val_embeddings = val_prediction.get_embeddings(propagated=True)  # [num_samples, num_nodes, embedding_dim]
                val_embeddings = val_embeddings[0, val_mask, :]  # [num_val_nodes, embedding_dim]
                
                # Get logits for prediction labels
                val_logits = val_prediction.get_logits(propagated=True)  # [num_samples, num_nodes, num_classes]
                val_pred_labels = val_logits[0, val_mask, :].argmax(dim=-1)  # [num_val_nodes]
            

            self.cached_val_embeddings = val_embeddings
            self.cached_val_labels = val_labels
            self.cached_val_pred_labels = val_pred_labels
        
        return self.cached_val_embeddings, self.cached_val_labels, self.cached_val_pred_labels

    @typechecked
    def _compute_adaptive_bandwidth(
        self, reference_embeddings: Tensor, k: int = 1, percentile: float = 50.0
    ) -> Dict[str, float]:
        num_ref = reference_embeddings.shape[0]
        
        if num_ref < k + 1:
            return {
                'gaussian_bandwidth': self.gaussian_bandwidth,
                'laplace_scale': self.laplace_scale
            }
        
        if self.kernel_type == KernelType.LAPLACE:
            p_norm = 1  
        else:
            p_norm = 2  
        
        distances = torch.cdist(reference_embeddings, reference_embeddings, p=p_norm)
        
        distances = distances + torch.eye(num_ref, device=distances.device) * 1e10
        
        knn_distances, _ = torch.topk(distances, k=k, dim=1, largest=False)
        knn_k_distances = knn_distances[:, -1]  
        
        knn_distances_np = knn_k_distances.cpu().numpy()
        adaptive_bandwidth = float(np.percentile(knn_distances_np, percentile))


        

        adaptive_bandwidth = max(adaptive_bandwidth, 0.01)
        
        adaptive_params = {
            'gaussian_bandwidth': adaptive_bandwidth,
            'laplace_scale': adaptive_bandwidth,
            'mean_knn_distance': float(knn_k_distances.mean().item()),
            'median_knn_distance': adaptive_bandwidth,
            'std_knn_distance': float(knn_k_distances.std().item()),
            'distance_metric': f'L{p_norm}'
        }
        
        print(f"Adaptive bandwidth computed (using L{p_norm} distance): "
              f"gaussian={adaptive_bandwidth:.4f}, laplace={adaptive_bandwidth:.4f}, "
              f"mean={adaptive_params['mean_knn_distance']:.4f}")
        
        return adaptive_params
    
    def _compute_kernel_similarity(
        self, 
        query_embedding: Tensor, 
        reference_embeddings: Tensor,
        adaptive_bandwidth: float = None,
        adaptive_laplace_scale: float = None
    ) -> Tensor:
        if query_embedding.dim() == 1:
            query_embedding = query_embedding.unsqueeze(0)
        
        distances = torch.cdist(query_embedding, reference_embeddings, p=1)  # [num_samples, num_ref]
        
        
        kernel_type = self.kernel_type

        if kernel_type == KernelType.T_DISTRIBUTION:
            similarities = 1.0 / (1.0 + distances)
        
        if kernel_type == KernelType.GAUSSIAN or kernel_type == KernelType.RBF:
            effective_bandwidth = adaptive_bandwidth if adaptive_bandwidth is not None else self.gaussian_bandwidth
            bandwidth_sq = effective_bandwidth ** 2
            similarities = torch.exp(-distances ** 2 / (2 * bandwidth_sq))

            
        elif kernel_type == KernelType.LAPLACE:
            effective_scale = adaptive_laplace_scale if adaptive_laplace_scale is not None else self.laplace_scale
            similarities = torch.exp(-distances / effective_scale)
            
        elif kernel_type == KernelType.POLYNOMIAL:
            dot_products = torch.mm(query_embedding, reference_embeddings.T)  # [num_samples, num_ref]
            similarities = (self.polynomial_coef + dot_products) ** self.polynomial_degree
            
        elif kernel_type == KernelType.SIGMOID:

            dot_products = torch.mm(query_embedding, reference_embeddings.T)  # [num_samples, num_ref]
            similarities = torch.tanh(self.sigmoid_scale * dot_products + self.sigmoid_shift)
            similarities = (similarities + 1) / 2
            
        elif kernel_type == KernelType.LINEAR:
            dot_products = torch.mm(query_embedding, reference_embeddings.T)  # [num_samples, num_ref]
            query_norms = torch.norm(query_embedding, dim=1, keepdim=True)  # [num_samples, 1]
            ref_norms = torch.norm(reference_embeddings, dim=1, keepdim=True)  # [num_ref, 1]
            similarities = dot_products / (query_norms * ref_norms.T + 1e-8)
            
        elif kernel_type == KernelType.EXPONENTIAL:
            similarities = torch.exp(-distances)
            
        elif kernel_type == KernelType.COSINE:
            query_normalized = F.normalize(query_embedding, p=2, dim=1)  # [num_samples, num_classes]
            ref_normalized = F.normalize(reference_embeddings, p=2, dim=1)  # [num_ref, num_classes]
            similarities = torch.mm(query_normalized, ref_normalized.T)  # [num_samples, num_ref]
            
        else:
            raise ValueError(f"Unknown kernel type: {kernel_type}")
        

        return similarities

    @typechecked
    def _compute_confusion_density_per_node(
        self, query_embedding: Tensor
    ) -> Tensor:
        if self.teacher is None:
            num_classes = self.train_data.num_classes_train
            zeros = torch.zeros(num_classes, num_classes, dtype=query_embedding.dtype, device=query_embedding.device)
            return zeros, zeros
        
        val_embeddings, val_labels, val_pred_labels = self._get_val_embeddings_and_labels()
        
        num_classes = self.train_data.num_classes_train

        self._val_adaptive_params_cache = self._compute_adaptive_bandwidth(
            val_embeddings, 
            k=1,
            percentile=1.0
        )
        adaptive_bandwidth = self._val_adaptive_params_cache['gaussian_bandwidth']
        adaptive_laplace_scale = self._val_adaptive_params_cache['laplace_scale']
        
        similarities = self._compute_kernel_similarity(
            query_embedding, 
            val_embeddings,
            adaptive_bandwidth=adaptive_bandwidth,
            adaptive_laplace_scale=adaptive_laplace_scale
        )  # [1, num_val_nodes]
        similarities = similarities.squeeze(0)  # [num_val_nodes]
        
        confusion_density = torch.zeros(num_classes, num_classes,
                                       device=query_embedding.device,
                                       dtype=query_embedding.dtype)
        
        for true_class in range(num_classes):
            for pred_class in range(num_classes):
                mask = (val_labels == true_class) & (val_pred_labels == pred_class)
                
                sample_count = mask.sum().item()
                
                if sample_count > 0:
                    mask_similarities = similarities[mask]
                    
                    k = min(self.topk_k, mask_similarities.shape[0])  
                    topk_vals = torch.topk(mask_similarities, k, largest=True)[0]  # [k]
                    confusion_density[true_class, pred_class] = topk_vals.mean()
                else:
                    confusion_density[true_class, pred_class] = 0.0
        
        return confusion_density



    @typechecked
    def _compute_similarity_evidence(
        self, query_embeddings: Tensor
    ) -> Tensor:

        train_embeddings, train_labels, train_pred_labels = self._get_train_embeddings()
        
        num_samples, num_nodes, embedding_dim = query_embeddings.shape
        num_classes = int(self.train_data.num_classes_train)
        
        # Flatten query for vectorized computation: [Total_Queries, embedding_dim]
        total_queries = num_samples * num_nodes
        query_flat = query_embeddings.reshape(-1, embedding_dim)
        

        # Pre-allocate output tensors
        # Use simple zeros, reshape later
        base_evidence_flat = torch.zeros(
            total_queries, num_classes, 
            device=query_embeddings.device, 
            dtype=query_embeddings.dtype
        )
        negative_evidence_col_flat = torch.zeros_like(base_evidence_flat)
        negative_evidence_boundary_flat = torch.zeros_like(base_evidence_flat)
        negative_evidence_col_global_flat = torch.zeros_like(base_evidence_flat)
        misclassification_evidence_global_flat = torch.zeros_like(base_evidence_flat)
        
        BATCH_SIZE = 4096  # Adjusted for high-performance device

        val_embeddings, val_labels, val_pred_labels = self._get_val_embeddings_and_labels()
        

        # ===== 4. Global Density Evidence =====
        _ref_device = query_flat.device
        all_ref_embeddings = torch.cat([train_embeddings, val_embeddings], dim=0).to(_ref_device)
        all_ref_labels = torch.cat([train_labels, val_labels], dim=0).to(_ref_device)
        all_ref_pred_labels = torch.cat([train_pred_labels, val_pred_labels], dim=0).to(_ref_device)

        adaptive_params = self._compute_adaptive_bandwidth(
            all_ref_embeddings, 
            k=1,  
            percentile=50  
        )
        adaptive_bandwidth = adaptive_params['gaussian_bandwidth']
        adaptive_laplace_scale = adaptive_params['laplace_scale']

        global_evidence_flat = torch.zeros_like(base_evidence_flat)
        
        for start_idx in range(0, total_queries, BATCH_SIZE):
            end_idx = min(start_idx + BATCH_SIZE, total_queries)
            query_batch = query_flat[start_idx:end_idx]

            
            # Compute similarity against ALL train + val samples
            global_sims = self._compute_kernel_similarity(
                query_batch, 
                all_ref_embeddings,
                adaptive_bandwidth=adaptive_bandwidth,
                adaptive_laplace_scale=adaptive_laplace_scale
            )
            
            # Top-K
            k = min(self.topk_k, global_sims.shape[1])
            topk_vals = torch.topk(global_sims, k, dim=1, largest=True)[0]
            avg_sim = topk_vals.mean(dim=1, keepdim=True) # [batch, 1]
            
            # Store (broadcasting happens automatically)
            global_evidence_flat[start_idx:end_idx] = avg_sim

            # ===== New: Global Col Negative Evidence =====
            for pred_class in range(num_classes):
                misclassified_mask = (all_ref_labels != pred_class) & (all_ref_pred_labels == pred_class)
                
                if misclassified_mask.sum() > 0:
                    misclassified_sims = global_sims[:, misclassified_mask]
                    k = min(self.topk_k, misclassified_sims.shape[1])
                    topk_vals = torch.topk(misclassified_sims, k, dim=1, largest=True)[0]
                    negative_evidence_col_global_flat[start_idx:end_idx, pred_class] = topk_vals.mean(dim=1)

            # ===== New: Global Misclassification Evidence (Class-Agnostic) =====
            misclassified_mask_all = (all_ref_labels != all_ref_pred_labels)
            
            if misclassified_mask_all.sum() > 0:
                 misclassified_sims_all = global_sims[:, misclassified_mask_all]
                 # Top-K
                 k = min(self.topk_k, misclassified_sims_all.shape[1])
                 topk_vals = torch.topk(misclassified_sims_all, k, dim=1, largest=True)[0]
                 avg_sim_misclassified = topk_vals.mean(dim=1, keepdim=True) # [batch, 1]
                 
                 # Store (broadcasting to all classes)
                 misclassification_evidence_global_flat[start_idx:end_idx] = avg_sim_misclassified




        final_global_evidence = global_evidence_flat.view(num_samples, num_nodes, num_classes)
        final_negative_evidence_col_global = negative_evidence_col_global_flat.view(num_samples, num_nodes, num_classes)
        final_misclassification_evidence_global = misclassification_evidence_global_flat.view(num_samples, num_nodes, num_classes)

        epsilon = 1e-10
        is_ood_task = False
        if hasattr(experiment, "current_run") and experiment.current_run is not None:
            run_cfg = experiment.current_run.config
            ds_type = run_cfg.get("data", {}).get("distribution_shift", {}).get("type_", "none")
            is_ood_task = str(ds_type) == "leave_out_classes"
        else:
            is_ood_task = hasattr(self.train_data, "ood_mask") and bool(self.train_data.ood_mask.any().item())

        if is_ood_task:
            final_evidence = final_global_evidence
            print("OOD task detected: using global evidence directly without penalizing misclassification evidence.")
        else:
            final_evidence = 1 - final_misclassification_evidence_global
            print("ID classification task detected: using 1 - misclassification evidence as final evidence to reflect confidence in correct classification.")

        return final_evidence

    @typechecked

    @typechecked
    def forward(self, batch: Data, propagated: bool = True) -> Prediction:
        teacher_embeddings = self.get_pretrained_embedding(batch)  # [num_samples, num_nodes, embedding_dim]


        prob_tea = self.get_teacher_probabilities(batch)
        logits_tea = self.get_teacher_logits(batch)  # [num_samples, num_nodes, num_classes]
        
        final_evidence = self._compute_similarity_evidence(teacher_embeddings)

        proj_alpha = (final_evidence * F.softplus(logits_tea)).sum(dim=-1, keepdim=True) * prob_tea + 1.0  # [num_samples, num_nodes, num_classes]


        alpha = prob_tea
        

        return Prediction(
            teacher_probabilities=prob_tea,
            alpha_prior=alpha,
            alpha=proj_alpha,
            probabilities=prob_tea,
            logits=logits_tea,
        )
