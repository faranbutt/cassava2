# working/Cassava-Disease-Detection/src/cassava_classifier/commands.py
import os
import sys

import hydra
import torch
from omegaconf import DictConfig
import logging
from cassava_classifier.utils.dvc_utils import setup_dvc_environment, track_data_with_dvc, init_dvc_for_local_storage

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from cassava_classifier.pipelines.train import (
    train_all_models_and_ensemble,
    train_model,
)

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# Absolute imports

print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    # Add this new command option
    if cfg.get("setup_dvc", False):
        if cfg.dvc.enabled:
            if cfg.dvc.local_storage:
                # Set up local storage
                local_path = init_dvc_for_local_storage()
                if local_path:
                    logger.info(f"✅ Local DVC remote ready at {local_path}")
                    logger.info("   Add data with: dvc add data && dvc push")
            else:
                # Set up Google Drive
                setup_dvc_environment(cfg)
                logger.info("✅ Google Drive DVC remote configured")
                logger.info("   Next steps:")
                logger.info("   1. Place data in 'data/' directory")
                logger.info("   2. Run: dvc add data")
                logger.info("   3. Run: dvc push")
        return
    
    # Existing commands
    if cfg.get("run_full", False):
        train_all_models_and_ensemble(cfg)
    elif cfg.get("predict", False):
        # ... existing predict code ...
        pass
    else:
        train_model(cfg)

if __name__ == "__main__":
    main()
