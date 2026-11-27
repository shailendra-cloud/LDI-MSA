"""
Per-dataset hyperparameter configurations.

Values from paper Section IV-C (Experimental Settings):

    Dataset   batch_size  epochs  alpha  beta  gamma  num_heads  num_layers
    MOSI         64        120     1.0   0.4   0.8       1           1
    MOSEI       128         40     0.3   0.5   0.2       2           2

Shared: lr = 1e-4, dropout = 0.2, hidden_dim = 128, Adam optimizer.

Modality dims depend on the feature extraction pipeline. Defaults below match
the most common MMSA pre-extracted features (BERT + COVAREP-5 + Facet-20 for
MOSI). Override at runtime if your pkl uses different shapes.
"""

CONFIGS = {
    "mosi": {
        "text_dim": 768,
        "audio_dim": 5,
        "vision_dim": 20,
        "audio_hidden": 16,
        "vision_hidden": 16,
        "hidden_dim": 128,
        "num_bins": 3,
        "num_heads": 1,
        "num_layers": 1,
        "dropout": 0.2,
        "k_rdc": 20,
        "s_rdc": 1.0 / 6.0,
        # training
        "batch_size": 64,
        "epochs": 120,
        "lr": 1e-4,
        "weight_decay": 0.0,
        # loss weights
        "alpha": 1.0,
        "beta": 0.4,
        "gamma": 0.8,
        # eval
        "dataset_name": "mosi",
    },
    "mosei": {
        "text_dim": 768,
        "audio_dim": 74,
        "vision_dim": 35,
        "audio_hidden": 32,
        "vision_hidden": 32,
        "hidden_dim": 128,
        "num_bins": 3,
        "num_heads": 2,
        "num_layers": 2,
        "dropout": 0.2,
        "k_rdc": 20,
        "s_rdc": 1.0 / 6.0,
        "batch_size": 128,
        "epochs": 40,
        "lr": 1e-4,
        "weight_decay": 0.0,
        "alpha": 0.3,
        "beta": 0.5,
        "gamma": 0.2,
        "dataset_name": "mosei",
    },
}


def get_config(dataset: str) -> dict:
    assert dataset in CONFIGS, f"Unknown dataset: {dataset}. Use one of {list(CONFIGS)}"
    return dict(CONFIGS[dataset])  # shallow copy so caller can mutate safely
