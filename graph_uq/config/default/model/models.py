from graph_uq.config.model import GPNEvidenceScale, ModelType, default_model_config
from graph_uq.config.trainer import (
    GPNWarmup,
    LossFunctionType,
    TrainerType,
    default_trainer_config,
)
from graph_uq.experiment import experiment


@experiment.named_config
def gcn():
    model = dict(
        type_=ModelType.GCN,
        name="gcn",
        hidden_dims=[
            64,
        ],
    )


@experiment.named_config
def gcn_large_with_bn():
    model = dict(
        type_=ModelType.GCN,
        name="gcn_large_with_bn",
        hidden_dims=[256, 256],
        batch_norm=True,
    )
    trainer = dict(
        early_stopping=dict(
            patience=200,
        )
    )


@experiment.named_config
def gat():
    model = dict(
        type_=ModelType.GAT,
        name="gat",
        hidden_dims=[
            64,
        ],
    )


@experiment.named_config
def sage():
    model = dict(
        type_=ModelType.SAGE,
        name="sage",
        hidden_dims=[
            64,
        ],
    )


@experiment.named_config
def sage_no_normalize():
    model = dict(
        type_=ModelType.SAGE,
        name="sage",
        hidden_dims=[
            64,
        ],
        normalize=False,
    )


@experiment.named_config
def gin():
    model = dict(
        type_=ModelType.GIN,
        name="gin",
        hidden_dims=[
            64,
        ],
    )


@experiment.named_config
def mlp():
    model = dict(
        type_=ModelType.MLP,
        name="mlp",
        hidden_dims=[
            64,
        ],
    )


@experiment.named_config
def no_model():
    model = dict(
        type_=ModelType.NONE,
        name="none",
        num_inits=1,
    )
    trainer = dict(
        type_=TrainerType.NONE,
    )


@experiment.named_config
def ensemble():
    model = dict(
        num_ensemble_members=10,
    )


@experiment.named_config
def mc_dropout():
    model = dict(
        num_samples_eval=10,  # how many samples to draw at eval
        num_samples_train=1,  # how many samples to draw at train
        dropout=0.5,
        dropout_at_eval=True,
    )


@experiment.named_config
def mc_dropedge():
    model = dict(
        num_samples_eval=50,  # how many samples to draw at eval
        num_samples_train=1,  # how many samples to draw at train
        dropedge=0.5,
        dropedge_at_eval=True,
    )

@experiment.named_config
def gpn():
    model = dict(
        name="gpn",
        type_=ModelType.GPN,
        num_diffusion_steps=10,
        alpha=0.1,
        flow_dim=16,
        num_flow_layers=10,
        evidence_scale=GPNEvidenceScale.LATENT_NEW,
        dropout=0.5,
        inplace=False,
        batch_norm=False,  # Only used for OGBN arxiv
        # Following appendix D of https://arxiv.org/pdf/2110.14012.pdf
    )
    trainer = dict(
        type_=TrainerType.GPN,
        weight_decay=1e-3,
        learning_rate=1e-3,
        weight_decay_flow=0.0,
        learning_rate_flow=1e-2,
        weight_decay_warmup=0.0,
        learning_rate_warmup=1e-2,
        entropy_regularization_loss_weight=1e-4,
        num_warmup_epochs=5,
        warmup=GPNWarmup.FLOW,
    )


@experiment.named_config
def gpn_large_with_bn():
    model = dict(
        name="gpn_large_with_bn",
        type_=ModelType.GPN,
        num_diffusion_steps=10,
        alpha=0.1,
        flow_dim=16,
        num_flow_layers=10,
        evidence_scale=GPNEvidenceScale.LATENT_NEW,
        dropout=0.5,
        inplace=False,
        batch_norm=True,
        hidden_dims=[256, 256],
        # Following appendix D of https://arxiv.org/pdf/2110.14012.pdf
    )
    trainer = dict(
        type_=TrainerType.GPN,
        weight_decay=1e-3,
        learning_rate=1e-3,
        weight_decay_flow=0.0,
        learning_rate_flow=1e-2,
        weight_decay_warmup=0.0,
        learning_rate_warmup=1e-2,
        entropy_regularization_loss_weight=1e-4,
        num_warmup_epochs=5,
        warmup=GPNWarmup.FLOW,
        early_stopping=dict(
            patience=200,
        ),
    )


@experiment.named_config
def gpn_1(): # for Amazon photo and Amazon computers
    model = dict(
        name="gpn",
        type_=ModelType.GPN,
        hidden_dims=[64,],
        num_diffusion_steps=10,
        alpha=0.2,
        flow_dim=10,
        num_flow_layers=10,
        evidence_scale=GPNEvidenceScale.LATENT_NEW_PLUS_CLASSES,
        dropout=0.5,
        inplace=False,
        batch_norm=False,  # Only used for OGBN arxiv
        # Following appendix D of https://arxiv.org/pdf/2110.14012.pdf
    )
    trainer = dict(
        type_=TrainerType.GPN,
        weight_decay=0.0005,
        learning_rate=1e-3,
        weight_decay_flow=0.0,
        learning_rate_flow=1e-2,
        weight_decay_warmup=0.0,
        learning_rate_warmup=1e-2,
        entropy_regularization_loss_weight=1e-5,
        num_warmup_epochs=5,
        warmup=GPNWarmup.FLOW,
    )
    
@experiment.named_config
def gpn_2(): # for all other datasets
    model = dict(
        name="gpn",
        type_=ModelType.GPN,
        hidden_dims=[64],
        num_diffusion_steps=10,
        alpha=0.1,
        flow_dim=16,
        num_flow_layers=10,
        evidence_scale=GPNEvidenceScale.LATENT_NEW,
        dropout=0.5,
        inplace=False,
        batch_norm=False,  # Only used for OGBN arxiv
        # Following appendix D of https://arxiv.org/pdf/2110.14012.pdf
    )
    trainer = dict(
        type_=TrainerType.GPN,
        weight_decay=1e-3,
        learning_rate=1e-3,
        weight_decay_flow=0.0,
        learning_rate_flow=1e-2,
        weight_decay_warmup=0.0,
        learning_rate_warmup=1e-2,
        entropy_regularization_loss_weight=1e-3,
        num_warmup_epochs=5,
        warmup=GPNWarmup.FLOW,
    )

@experiment.named_config
def gpn_3(): # for ogbn 
    model = dict(
        name="gpn",
        type_=ModelType.GPN,
        hidden_dims=[256,128],
        num_diffusion_steps=10, # power iteration steps to approximate PPR scores
        alpha=0.2,
        flow_dim=16,
        num_flow_layers=10,
        evidence_scale=GPNEvidenceScale.LATENT_NEW,
        dropout=0.25,
        inplace=False,
        batch_norm=False,  # Only used for OGBN arxiv
        # Following appendix D of https://arxiv.org/pdf/2110.14012.pdf
    )
    trainer = dict(
        type_=TrainerType.GPN,
        weight_decay=1e-3,
        learning_rate=1e-3,
        weight_decay_flow=0.0,
        learning_rate_flow=1e-2,
        weight_decay_warmup=0.0,
        learning_rate_warmup=1e-2,
        entropy_regularization_loss_weight=1e-3,
        num_warmup_epochs=5,
        warmup=GPNWarmup.FLOW,
        early_stopping=dict(
            patience=200,)
    )



@experiment.named_config
def bgcn():
    model = dict(
        num_samples_eval=50,  # how many samples to draw at eval
        name="bgcn",
        type_=ModelType.BGCN,
        hidden_dims=[
            64,
        ],
    )
    trainer = dict(
        type_=TrainerType.BayesianSGD,
        kl_divergence_loss_weight=1e-1,
        learning_rate=1e-2,
        weight_decay=0.0,
        loss_function_type=LossFunctionType.CROSS_ENTROPY_AND_KL_DIVERGENCE,
    )


@experiment.named_config
def gdk():
    model = dict(
        cutoff=10,
        sigma=1.0,
        type_=ModelType.GDK,
        name="gdk",
    )
    trainer = dict(
        type_=TrainerType.NONE,
    )


@experiment.named_config
def sgcn():
    model = dict(
        type_=ModelType.SGNN,
        name="gdk_sgcn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                64,
            ],
        ),
        gdk_prior=default_model_config
        | dict(
            cutoff=10,
            sigma=1.0,
            type_=ModelType.GDK,
            name="gdk",
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.SGNN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        loss_function_type=LossFunctionType.BAYESIAN_RISK,
        kl_divergence_loss_weight=1e-1,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )

@experiment.named_config
def sgat():
    model = dict(
        type_=ModelType.SGNN,
        name="gdk_sgcn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                64,
            ],
        ),
        gdk_prior=default_model_config
        | dict(
            cutoff=10,
            sigma=1.0,
            type_=ModelType.GDK,
            name="gdk",
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.GAT,
            name="gcn",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.SGNN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        loss_function_type=LossFunctionType.BAYESIAN_RISK,
        kl_divergence_loss_weight=1e-1,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )

@experiment.named_config
def sgin():
    model = dict(
        type_=ModelType.SGNN,
        name="gdk_sgcn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                64,
            ],
        ),
        gdk_prior=default_model_config
        | dict(
            cutoff=10,
            sigma=1.0,
            type_=ModelType.GDK,
            name="gdk",
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.GIN,
            name="gin",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.SGNN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        loss_function_type=LossFunctionType.BAYESIAN_RISK,
        kl_divergence_loss_weight=1e-1,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )
     
@experiment.named_config
def sgcn_large_with_bn():
    model = dict(
        type_=ModelType.SGNN,
        name="gdk_sgcn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                256,256
            ],
            batch_norm=True,
        ),
        gdk_prior=None,
        backbone=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                256, 256
            ],
            batch_norm=True,
        ),
    )
    trainer = dict(
        type_=TrainerType.SGNN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        loss_function_type=LossFunctionType.BAYESIAN_RISK,
        kl_divergence_loss_weight=0,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )
    
@experiment.named_config
def egcn():
    model = dict(
        type_=ModelType.EGNN,
        name="gdk_egcn",
        backbone=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                16,
            ],
        ),
        num_diffusion_steps=10,
        alpha=0.1,
    )
    trainer = dict(
        type_=TrainerType.EGNN,
        entropy_regularization_loss_weight=1e-4,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )

@experiment.named_config
def egat():
    model = dict(
        type_=ModelType.EGNN,
        name="gdk_egcn",
        backbone=default_model_config
        | dict(
            type_=ModelType.GAT,
            name="gcn",
            hidden_dims=[
                16,
            ],
        ),
        num_diffusion_steps=10,
        alpha=0.1,
    )
    trainer = dict(
        type_=TrainerType.EGNN,
        entropy_regularization_loss_weight=1e-4,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )
@experiment.named_config
def egin():
    model = dict(
        type_=ModelType.EGNN,
        name="gdk_egcn",
        backbone=default_model_config
        | dict(
            type_=ModelType.GIN,
            name="gin",
            hidden_dims=[
                16,
            ],
        ),
        num_diffusion_steps=10,
        alpha=0.1,
    )
    trainer = dict(
        type_=TrainerType.EGNN,
        entropy_regularization_loss_weight=1e-4,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )
       
@experiment.named_config
def egcn_large_with_bn():
    model = dict(
        type_=ModelType.EGNN,
        name="gdk_egcn",
        backbone=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                256,256
            ],
            batch_norm=True,
        ),
        num_diffusion_steps=10,
        alpha=0.1,
    )
    trainer = dict(
        type_=TrainerType.EGNN,
        entropy_regularization_loss_weight=1e-4,
        weight_decay=0.0005,
        learning_rate=1e-2,
    )


@experiment.named_config
def gepnevidence():
    model = dict(
        type_=ModelType.GEPN,
        name="gepn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                64,
            ],
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.MLP,  # no use, defined in the gepn model
            name="mlp",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.GEPN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        entropy_regularization_loss_weight=1e-4,
        ice_mse_loss_weight=0.0,
        weight_decay=0.0005,
        learning_rate=1e-2,
        s_in=100,
        pcl_loss_weight=0.0,
    )

@experiment.named_config
def xgepnevidence():
    model = dict(
        type_=ModelType.XGEPN,
        name="xgepn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                64,
            ],
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.MLP,  # no use, defined in the xgepn model
            name="mlp",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.XGEPN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        entropy_regularization_loss_weight=1e-4,
        ice_mse_loss_weight=0.0,
        weight_decay=0.0005,
        learning_rate=1e-2,
        s_in=100,
        pcl_loss_weight=0.0,
    )
    
@experiment.named_config
def gepnevidence_gat():
    model = dict(
        type_=ModelType.GEPN,
        name="gepn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GAT,
            name="gat",
            hidden_dims=[
                64,
            ],
        ),
        gdk_prior=default_model_config
        | dict(
            cutoff=10,
            sigma=1.0,
            type_=ModelType.GDK,
            name="gdk",
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.MLP,  # no use, defined in the gepn model
            name="mlp",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.GEPN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        entropy_regularization_loss_weight=1e-4,
        ice_mse_loss_weight=0.0,
        probability_reg_weight=0.0,
        weight_decay=0.0005,
        learning_rate=1e-2,
        s_in=100,
        pcl_loss_weight=0.0,
    )
@experiment.named_config
def gepnevidence_gin():
    model = dict(
        type_=ModelType.GEPN,
        name="gepn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GIN,
            name="gin",
            hidden_dims=[
                64,
            ],
        ),
        gdk_prior=default_model_config
        | dict(
            cutoff=10,
            sigma=1.0,
            type_=ModelType.GDK,
            name="gdk",
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.MLP,  # no use, defined in the gepn model
            name="mlp",
            hidden_dims=[
                16,
            ],
        ),
    )
    trainer = dict(
        type_=TrainerType.GEPN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        entropy_regularization_loss_weight=1e-4,
        ice_mse_loss_weight=0.0,
        probability_reg_weight=0.0,
        weight_decay=0.0005,
        learning_rate=1e-2,
        s_in=100,
        pcl_loss_weight=0.0,
    )
    
@experiment.named_config
def gepnevidence_large_with_bn():
    model = dict(
        type_=ModelType.GEPN,
        name="gepn",
        teacher=default_model_config
        | dict(
            type_=ModelType.GCN,
            name="gcn",
            hidden_dims=[
                256, 256
            ],
            batch_norm=True,
        ),
        gdk_prior=default_model_config
        | dict(
            cutoff=10,
            sigma=1.0,
            type_=ModelType.GDK,
            name="gdk",
        ),
        backbone=default_model_config
        | dict(
            type_=ModelType.MLP,  # no use, defined in the gepn model
            name="mlp",
            hidden_dims=[
                64,16
            ],
            batch_norm=False,
        ),
    )
    trainer = dict(
        type_=TrainerType.GEPN,
        teacher=default_trainer_config
        | dict(
            type_=TrainerType.SGD,
            loss_function_type=LossFunctionType.CROSS_ENTROPY,
        ),
        entropy_regularization_loss_weight=1e-4,
        ice_mse_loss_weight=0.0,
        probability_reg_weight=0.0,
        weight_decay=0.0005,
        learning_rate=1e-2,
        s_in=100,
        pcl_loss_weight=0.0,
    )