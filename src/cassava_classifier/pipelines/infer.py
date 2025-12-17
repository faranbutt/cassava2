# src/cassava_classifier/pipelines/infer.py
from pathlib import Path
import cv2
import pandas as pd
import torch
import torch.nn.functional as F
from albumentations import Compose, Normalize, Resize
from albumentations.pytorch import ToTensorV2
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import accuracy_score, f1_score
import logging

from ..data.datamodule import CassavaDataModule
from ..models.model import CassavaLightningModule
from ..utils.preprocessing import clean_labels
import mlflow
from cassava_classifier.utils.dvc_utils import get_data_path

# Set up logging
logger = logging.getLogger(__name__)

def load_checkpoint(model_path: str, model_config: DictConfig) -> CassavaLightningModule:
    """Load trained model from checkpoint (SECURE - no pickle execution)"""
    model = CassavaLightningModule(model_config=model_config, lr=1e-4)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model

def preprocess_image(image_path: str, img_size: int):
    """Preprocess single image for inference"""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    transform = Compose([
        Resize(height=img_size, width=img_size),
        Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])

    augmented = transform(image=image)
    return augmented["image"].unsqueeze(0)  # Add batch dimension

def predict_single_image(model, image_tensor, device="cpu"):
    """Run prediction on single image"""
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1)
    return predicted_class.item(), probabilities.squeeze().cpu().numpy()

def ensemble_predict(cfg: DictConfig):
    """Run ensemble prediction across all trained models."""
    logger.info(f"\n{'='*50}")
    logger.info("RUNNING ENSEMBLE PREDICTION")
    logger.info(f"{'='*50}")
    try:
        data_root = get_data_path(cfg)
        cfg.data.dataroot = str(data_root)  # Update config with resolved path
        logger.info(f"📂 Using data from: {data_root}")
    except Exception as e:
        logger.error(f"❌ Failed to get data: {e}")
        raise
    # Load validation data
    train_csv = Path(cfg.data.dataroot) / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"train.csv not found at {train_csv}")
    
    df = pd.read_csv(train_csv)
    df = clean_labels(df, cfg.data.dataroot)

    # Use last fold's validation split
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(
        n_splits=cfg.train.n_splits, shuffle=True, random_state=cfg.train.seed
    )
    _, val_idx = list(skf.split(df, df["label"]))[-1]
    val_df = df.iloc[val_idx].reset_index(drop=True)

    # Create dataloader
    data_module = CassavaDataModule(
        val_df,
        val_df,
        model_config=cfg.model,
        dataroot=cfg.data.dataroot,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
    )
    data_module.setup()
    val_loader = data_module.val_dataloader()

    # Load all 3 models
    import glob
    model_dirs = [
        Path(cfg.data.output_dir) / "models" / "model1",
        Path(cfg.data.output_dir) / "models" / "model2",
        Path(cfg.data.output_dir) / "models" / "model3",
    ]
    
    model_paths = []
    for model_dir in model_dirs:
        checkpoints = glob.glob(f"{model_dir}/best-fold_*.ckpt")
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoints in {model_dir}")
        latest = max(checkpoints, key=os.path.getctime)
        model_paths.append(latest)

    configs = [
        OmegaConf.load("configs/model/model1.yaml"),
        OmegaConf.load("configs/model/model2.yaml"),
        OmegaConf.load("configs/model/model3.yaml"),
    ]

    # Define device BEFORE loading models (FIXED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    models = []
    for path, model_cfg in zip(model_paths, configs):
        model = load_checkpoint(path, model_cfg)
        model.to(device)
        model.eval()
        models.append(model)
        logger.info(f"Loaded model from {path}")

    # Run ensemble
    all_preds = []
    all_targets = []
    
    for batch_idx, batch in enumerate(val_loader):
        x, y = batch
        x = x.to(device)
        ensemble_probs = []

        for model, model_cfg in zip(models, configs):
            # Resize if needed
            if x.shape[-1] != model_cfg.img_size:
                x_resized = F.interpolate(
                    x.float(), size=(model_cfg.img_size, model_cfg.img_size)
                )
            else:
                x_resized = x.float()

            with torch.no_grad():
                probs = torch.softmax(model(x_resized), dim=1)
                ensemble_probs.append(probs)

        avg_probs = torch.stack(ensemble_probs).mean(0)
        preds = torch.argmax(avg_probs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(y.numpy())
        
        if batch_idx % 10 == 0:
            logger.info(f"Processed batch {batch_idx}/{len(val_loader)}")

    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="weighted")
    
    # Log to MLflow
    mlflow.set_tracking_uri(cfg.train.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.train.mlflow.experiment_name)
    
    with mlflow.start_run(run_name="ensemble_all_models"):
        mlflow.log_metrics({
            "ensemble_accuracy": acc,
            "ensemble_f1": f1
        })
        mlflow.log_params({
            "ensembled_models": ["model1", "model2", "model3"],
            "debug_mode": cfg.get("debug", False)
        })
    
    logger.info("\nENSEMBLE RESULTS:")
    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"F1-Score: {f1:.4f}")
    logger.info(f"{'='*50}")