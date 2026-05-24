from graph_uq.config.data import DatasetName
from graph_uq.experiment import experiment


@experiment.named_config
def cora_ml():
    data = dict(
        name=DatasetName.CORA_ML,
        distribution_shift=dict(
            num_left_out_classes=3,
        ),
        categorical_features=True,
    )
@experiment.named_config
def cora_ml_3():
    data = dict(
        name=DatasetName.CORA_ML,
        distribution_shift=dict(
            num_left_out_classes=3,
            left_out_classes=[0,2,4]
        ),
        categorical_features=True,
    )
@experiment.named_config
def cora_ml_4():
    data = dict(
        name=DatasetName.CORA_ML,
        distribution_shift=dict(
            num_left_out_classes=3,
            left_out_classes=[1,3,5]
        ),
        categorical_features=True,
    )
@experiment.named_config
def cora_ml_5():
    data = dict(
        name=DatasetName.CORA_ML,
        distribution_shift=dict(
            num_left_out_classes=3,
            left_out_classes=[3,4,5]
        ),
        categorical_features=True,
    )

@experiment.named_config
def citeseer():
    data = dict(
        name=DatasetName.CITESEER,
        distribution_shift=dict(
            num_left_out_classes=2,
        ),
        categorical_features=True,
    )

@experiment.named_config
def citeseer_3():
    data = dict(
        name=DatasetName.CITESEER,
        distribution_shift=dict(
            num_left_out_classes=2,
            left_out_classes=[1,2]
        ),
        categorical_features=True,
    )

@experiment.named_config
def citeseer_4():
    data = dict(
        name=DatasetName.CITESEER,
        distribution_shift=dict(
            num_left_out_classes=2,
            left_out_classes=[3,4]
        ),
        categorical_features=True,
    )
@experiment.named_config
def citeseer_5():
    data = dict(
        name=DatasetName.CITESEER,
        distribution_shift=dict(
            num_left_out_classes=2,
            left_out_classes=[0,5]
        ),
        categorical_features=True,
    )

@experiment.named_config
def pubmed():
    data = dict(
        name=DatasetName.PUBMED,
        distribution_shift=dict(
            num_left_out_classes=1,
        ),
        categorical_features=False,
    )
    
@experiment.named_config
def pubmed_3():
    data = dict(
        name=DatasetName.PUBMED,
        distribution_shift=dict(
            num_left_out_classes=1,
            left_out_classes=[1]
        ),
        categorical_features=False,
    )
@experiment.named_config
def pubmed_4():
    data = dict(
        name=DatasetName.PUBMED,
        distribution_shift=dict(
            num_left_out_classes=1,
            left_out_classes=[0]
        ),
        categorical_features=False,
    )
    
@experiment.named_config
def pubmed_5():
    data = dict(
        name=DatasetName.PUBMED,
        distribution_shift=dict(
            num_left_out_classes=1,
            left_out_classes=[2]
        ),
        categorical_features=False,
    )

@experiment.named_config
def amazon_computers():
    data = dict(
        name=DatasetName.AMAZON_COMPUTERS,
        distribution_shift=dict(
            num_left_out_classes=5,
        ),
        categorical_features=True,
    )
@experiment.named_config
def amazon_computers_3():
    data = dict(
        name=DatasetName.AMAZON_COMPUTERS,
        distribution_shift=dict(
            num_left_out_classes=5,
            left_out_classes=[2,3,4,5,7]
        ),
        categorical_features=True,
    )
@experiment.named_config
def amazon_computers_4():
    data = dict(
        name=DatasetName.AMAZON_COMPUTERS,
        distribution_shift=dict(
            num_left_out_classes=5,
            left_out_classes=[1,2,3,6,7]
        ),
        categorical_features=True,
    )
@experiment.named_config
def amazon_computers_5():
    data = dict(
        name=DatasetName.AMAZON_COMPUTERS,
        distribution_shift=dict(
            num_left_out_classes=5,
            left_out_classes=[2,4,5,8,9]
        ),
        categorical_features=True,
    )

@experiment.named_config
def amazon_photo():
    data = dict(
        name=DatasetName.AMAZON_PHOTO,
        distribution_shift=dict(
            num_left_out_classes=3,
        ),
        categorical_features=True,
    )

@experiment.named_config
def amazon_photo_3():
    data = dict(
        name=DatasetName.AMAZON_PHOTO,
        distribution_shift=dict(
            num_left_out_classes=3,
            left_out_classes=[3,4,5]
        ),
        categorical_features=True,
    )
@experiment.named_config
def amazon_photo_4():
    data = dict(
        name=DatasetName.AMAZON_PHOTO,
        distribution_shift=dict(
            num_left_out_classes=3,
            left_out_classes=[1,4,6]
        ),
        categorical_features=True,
    )
@experiment.named_config
def amazon_photo_5():
    data = dict(
        name=DatasetName.AMAZON_PHOTO,
        distribution_shift=dict(
            num_left_out_classes=3,
            left_out_classes=[2,3,7]
        ),
        categorical_features=True,
    )

@experiment.named_config
def reddit():
    data = dict(
        name=DatasetName.REDDIT,
        distribution_shift=dict(
            num_left_out_classes=10,
        ),
    )


@experiment.named_config
def cora():
    data = dict(
        name=DatasetName.CORA,
        distribution_shift=dict(
            num_left_out_classes=25,
        ),
        categorical_features=True,
    )


@experiment.named_config
def cora_ml_lm():
    data = dict(
        name=DatasetName.CORA_ML_LM,
        distribution_shift=dict(
            num_left_out_classes=3,
        ),
        categorical_features=False,
        sentence_transformer="sentence-transformers/all-MiniLM-L6-v2",
    )


@experiment.named_config
def coauthor_cs():
    data = dict(
        name=DatasetName.COAUTHOR_CS,
        distribution_shift=dict(
            num_left_out_classes=4,
        ),
        categorical_features=True,
    )
@experiment.named_config
def coauthor_cs_3():
    data = dict(
        name=DatasetName.COAUTHOR_CS,
        distribution_shift=dict(
            num_left_out_classes=4,
            left_out_classes=[1,2,9,12]
        ),
        categorical_features=True,
    )
@experiment.named_config
def coauthor_cs_4():
    data = dict(
        name=DatasetName.COAUTHOR_CS,
        distribution_shift=dict(
            num_left_out_classes=4,
            left_out_classes=[3,6,10,13]
        ),
        categorical_features=True,
    )
@experiment.named_config
def coauthor_cs_5():
    data = dict(
        name=DatasetName.COAUTHOR_CS,
        distribution_shift=dict(
            num_left_out_classes=4,
            left_out_classes=[2,3,6,10]
        ),
        categorical_features=True,
    )

@experiment.named_config
def coauthor_physics():
    data = dict(
        name=DatasetName.COAUTHOR_PHYSICS,
        distribution_shift=dict(
            num_left_out_classes=2,
        ),
        categorical_features=True,
    )
@experiment.named_config
def coauthor_physics_3():
    data = dict(
        name=DatasetName.COAUTHOR_PHYSICS,
        distribution_shift=dict(
            num_left_out_classes=2,
            left_out_classes=[2,3]
        ),
        categorical_features=True,
    )
@experiment.named_config
def coauthor_physics_4():
    data = dict(
        name=DatasetName.COAUTHOR_PHYSICS,
        distribution_shift=dict(
            num_left_out_classes=2,
            left_out_classes=[0,4]
        ),
        categorical_features=True,
    )
@experiment.named_config
def coauthor_physics_5():
    data = dict(
        name=DatasetName.COAUTHOR_PHYSICS,
        distribution_shift=dict(
            num_left_out_classes=2,
            left_out_classes=[1,2]
        ),
        categorical_features=True,
    )


@experiment.named_config
def ogbn_arxiv():
    data = dict(
        name=DatasetName.OGBN_ARXIV,
        distribution_shift=dict(
            num_left_out_classes=15,
        ),
        categorical_features=False,
        # use the pre-defined split
        train_size=None,
        val_size=None,
        test_size=None,
    )
@experiment.named_config
def ogbn_arxiv_3():
    data = dict(
        name=DatasetName.OGBN_ARXIV,
        distribution_shift=dict(
            num_left_out_classes=15,
            leave_out_classes_type="fixed",
            left_out_classes=[0, 1, 5, 9, 10, 11, 15, 24, 25, 30, 32, 33, 34, 36, 38]
        ),
        categorical_features=False,
        # use the pre-defined split
        train_size=None,
        val_size=None,
        test_size=None,
    )
@experiment.named_config
def ogbn_arxiv_4():
    data = dict(
        name=DatasetName.OGBN_ARXIV,
        distribution_shift=dict(
            num_left_out_classes=15,
            leave_out_classes_type="fixed",
            left_out_classes=[4, 7, 12, 15, 16, 17, 18, 21, 22, 25, 26, 28, 29, 31, 32]
        ),
        categorical_features=False,
        # use the pre-defined split
        train_size=None,
        val_size=None,
        test_size=None,
    )
@experiment.named_config
def ogbn_arxiv_5():
    data = dict(
        name=DatasetName.OGBN_ARXIV,
        distribution_shift=dict(
            num_left_out_classes=15,
            leave_out_classes_type="fixed",
            left_out_classes=[5, 9, 10, 11, 12, 13, 19, 22, 24, 25, 29, 34, 35, 36, 37]
        ),
        categorical_features=False,
        # use the pre-defined split
        train_size=None,
        val_size=None,
        test_size=None,
    )


@experiment.named_config
def inductive():
    data = dict(
        setting="inductive",
    )


@experiment.named_config
def transductive():
    data = dict(
        setting="transductive",
    )