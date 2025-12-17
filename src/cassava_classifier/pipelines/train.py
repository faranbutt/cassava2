# src/cassava_classifier/pipelines/train.py
import glob
import os
import sys
from pathlib import Path
import typing
import torch
import mlflow
import mlflow.pytorch
from mlflow import MlflowClient
import pandas as pd
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import logging

from cassava_classifier.data.datamodule import CassavaDataModule
from cassava_classifier.models.model import CassavaLightningModule
from cassava_classifier.pipelines.convert import convert_to_onnx
from cassava_classifier.pipelines.infer import ensemble_predict
from cassava_classifier.utils.preprocessing import clean_labels
from cassava_classifier.utils.dvc_utils import get_data_path

# Set up logging
logger = logging.getLogger(__name__)

def load_checkpoint_secure(model_path: str, model_config: DictConfig) -> CassavaLightningModule:
    """Load trained model from checkpoint (SECURE - no pickle execution)"""
    model = CassavaLightningModule(model_config=model_config, lr=1e-4)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model

def train_fold(fold: int, train_df, val_df, model_config: DictConfig, cfg: DictConfig):
    """Train a single fold, log to MLflow, save checkpoint, and register model."""
    # MLflow setup
    tracking_uri = cfg.train.mlflow.get("tracking_uri", "sqlite:///mlflow.db")
    artifact_location = cfg.train.mlflow.get("artifact_location", "./mlartifacts")
    experiment_name = cfg.train.mlflow.get("experiment_name", "cassava-disease-classification")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        client.create_experiment(name=experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)

    # Start run
    run_name = f"{cfg.model_name}_fold_{fold}"
    with mlflow.start_run(run_name=run_name):
        # Log params
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))
        
        # Attempt to log git commit hash for traceability
        try:
            import subprocess
            git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
            mlflow.log_param("git_commit", git_hash)
        except Exception:
            mlflow.log_param("git_commit", "unknown")

        # Build datamodule & model
        data_module = CassavaDataModule(
            train_df,
            val_df,
            model_config=model_config,
            dataroot=cfg.data.dataroot,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
        )

        model = CassavaLightningModule(model_config=model_config, lr=cfg.train.lr)

        # Ensure checkpoint directory exists
        checkpoint_dir = Path(cfg.data.output_dir) / "models" / cfg.model_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Metrics collection callback for proper plotting
        metrics_collector = MetricsCollectorCallback()
        
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=f"best-fold_{fold}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        )

        trainer = Trainer(
            max_epochs=cfg.train.epochs,
            accelerator="auto",
            devices=1,
            precision=cfg.train.precision,
            callbacks=[
                checkpoint_callback,
                EarlyStopping(monitor="val_loss", patience=cfg.train.patience),
                LearningRateMonitor(),
                metrics_collector,  # Collect metrics for plotting
            ],
            log_every_n_steps=cfg.train.log_every_n_steps,
            enable_progress_bar=True,
            logger=True,
        )

        # Fit
        trainer.fit(model, data_module)

        # Get best checkpoint path
        best_ckpt_path = checkpoint_callback.best_model_path
        if not best_ckpt_path:
            # Fallback: find newest checkpoint
            ckpts = glob.glob(str(checkpoint_dir / "best-fold_*.ckpt"))
            if not ckpts:
                raise RuntimeError(f"No checkpoint found for fold {fold}")
            best_ckpt_path = max(ckpts, key=os.path.getctime)
            logger.warning(f"No best checkpoint found, using newest: {best_ckpt_path}")

        # Log metrics
        val_metrics = trainer.callback_metrics or {}
        mlflow.log_metrics({
            "val_loss": float(val_metrics.get("val_loss", 0)),
            "val_acc": float(val_metrics.get("val_acc", 0)),
        })

        # Create and log proper metrics plot
        plot_dir = Path("plots")
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_path = plot_dir / f"metrics_fold_{fold}_{cfg.model_name}.png"
        try:
            metrics_collector.save_plot(plot_path)
            mlflow.log_artifact(str(plot_path), artifact_path="plots")
        except Exception as e:
            logger.warning(f"Could not create metrics plot: {e}")

        # Log checkpoint artifact
        if Path(best_ckpt_path).exists():
            mlflow.log_artifact(best_ckpt_path, artifact_path="checkpoints")
        else:
            logger.warning("No checkpoint file found to log")

        # Register model in MLflow Model Registry (SECURE)
        if Path(best_ckpt_path).exists():
            try:
                best_model = load_checkpoint_secure(best_ckpt_path, model_config)
                registered_model_name = f"{experiment_name}-{cfg.model_name}"
                
                mlflow.pytorch.log_model(
                    pytorch_model=best_model,
                    artifact_path="model",
                    registered_model_name=registered_model_name,
                )
                
                logger.info(f"✅ Registered model: {registered_model_name}")
            except Exception as e:
                logger.error(f"Failed to register model: {e}")
        else:
            logger.warning("Skipping model registry (no checkpoint)")

        return best_ckpt_path

class MetricsCollectorCallback(pl.Callback):
    """Collect metrics across epochs for proper plotting"""
    def __init__(self):
        self.metrics = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }
    
    def on_train_epoch_end(self, trainer, pl_module):
        self.metrics["train_loss"].append(trainer.callback_metrics.get("train_loss", 0).item())
        self.metrics["train_acc"].append(trainer.callback_metrics.get("train_acc", 0).item())
    
    def on_validation_epoch_end(self, trainer, pl_module):
        self.metrics["val_loss"].append(trainer.callback_metrics.get("val_loss", 0).item())
        self.metrics["val_acc"].append(trainer.callback_metrics.get("val_acc", 0).item())
    
    def save_plot(self, plot_path):
        """Save metrics plot"""
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        
        epochs = range(1, len(self.metrics["train_loss"]) + 1)
        
        ax[0,0].plot(epochs, self.metrics["train_loss"], 'b-', label='Train Loss')
        ax[0,0].set_title('Training Loss')
        ax[0,0].legend()
        
        ax[0,1].plot(epochs, self.metrics["val_loss"], 'r-', label='Val Loss')
        ax[0,1].set_title('Validation Loss')
        ax[0,1].legend()
        
        ax[1,0].plot(epochs, self.metrics["train_acc"], 'b-', label='Train Acc')
        ax[1,0].set_title('Training Accuracy')
        ax[1,0].legend()
        
        ax[1,1].plot(epochs, self.metrics["val_acc"], 'r-', label='Val Acc')
        ax[1,1].set_title('Validation Accuracy')
        ax[1,1].legend()
        
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()

def train_model(cfg: DictConfig):
    """Train the model specified in cfg.model using K-fold CV."""
    model_config = cfg.model
    pl.seed_everything(cfg.train.seed, workers=True)

    # --- DVC INTEGRATION: Auto-download data if needed ---
    try:
        data_root = get_data_path(cfg)
        cfg.data.dataroot = str(data_root)  # Update config with resolved path
        logger.info(f"📂 Using data from: {data_root}")
    except Exception as e:
        logger.error(f"❌ Failed to get data: {e}")
        if cfg.dvc.enabled:
            logger.info("💡 Try: dvc pull")
        else:
            logger.info("💡 Check that data exists at the configured path or enable DVC")
        raise
    # --- END DVC INTEGRATION ---

    train_csv = Path(cfg.data.dataroot) / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"train.csv not found at {train_csv}")
    
    df = pd.read_csv(train_csv)
    df = clean_labels(df, cfg.data.dataroot)

    # Debug subset
    if cfg.get("debug", False):
        df = df.sample(n=min(cfg.debug_samples, len(df)), random_state=cfg.train.seed).reset_index(drop=True)
        logger.info(f"⚠️ DEBUG MODE: Using {len(df)} samples")

    skf = StratifiedKFold(
        n_splits=cfg.train.n_splits, shuffle=True, random_state=cfg.train.seed
    )

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"]), 1):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        best_path = train_fold(fold, train_df, val_df, model_config, cfg)
        logger.info(f"Fold {fold} best model: {best_path}")

def get_latest_checkpoint(model_dir: str) -> str:
    """Return newest best-fold_*.ckpt in model_dir."""
    checkpoints = glob.glob(os.path.join(model_dir, "best-fold_*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {model_dir}")
    return max(checkpoints, key=os.path.getctime)

def train_all_models_and_ensemble(cfg: DictConfig):
    """Train model1, model2, model3 and run ONNX conversion + ensemble."""
    model_configs = {
        "model1": "configs/model/model1.yaml",
        "model2": "configs/model/model2.yaml",
        "model3": "configs/model/model3.yaml",
    }

    for model_name, config_path in model_configs.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"TRAINING {model_name}")
        logger.info(f"{'='*50}")

        model_cfg = OmegaConf.load(config_path)
        cfg.model = model_cfg  # ← FIXED: Direct assignment
        cfg.model_name = model_name  # ← FIXED: Direct assignment

        train_model(cfg)

        # Convert to ONNX
        if not cfg.get("debug", False):
            model_dir = Path(cfg.data.output_dir) / "models" / model_name
            try:
                checkpoint_path = get_latest_checkpoint(str(model_dir))
                onnx_path = model_dir / f"{model_name}.onnx"
                convert_to_onnx(str(checkpoint_path), str(onnx_path), model_cfg)
            except Exception as e:
                logger.warning(f"ONNX conversion failed for {model_name}: {e}")
        else:
            logger.info("⚠️ Skipping ONNX export in debug mode")

    # Ensemble evaluation
    if not cfg.get("debug", False):
        ensemble_predict(cfg)
    else:
        logger.info("⚠️ Skipping ensemble in debug mode")