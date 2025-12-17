"""
DVC data management utilities for Cassava Disease Detection.
Handles data download, tracking, and local storage fallback.
"""

import os
from pathlib import Path
from typing import Optional, Union
import logging
import requests
import zipfile
import tarfile

import dvc.api
from dvc.repo import Repo
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

def download_data(
    url: str = "https://www.kaggle.com/competitions/cassava-leaf-disease-classification/data",
    extract_path: str = "./data",
    force: bool = False,
) -> Path:
    """
    Download cassava dataset from open source (Kaggle) for local storage fallback.
    
    Args:
        url: Kaggle dataset URL or direct download link
        extract_path: Where to extract the dataset
        force: Force re-download even if data exists
        
    Returns:
        Path to extracted data directory
    """
    data_path = Path(extract_path)
    train_csv = data_path / "train.csv"
    
    if train_csv.exists() and not force:
        logger.info(f"✅ Data already exists at {data_path.absolute()}")
        return data_path
    
    logger.info("📥 Downloading cassava dataset from Kaggle...")
    logger.warning("⚠️  Note: You need Kaggle API credentials for automatic download")
    logger.info("   Manual option: Download from https://www.kaggle.com/competitions/cassava-leaf-disease-classification/data")
    
    # Create directory
    data_path.mkdir(parents=True, exist_ok=True)
    
    # For Kaggle, we need to use their API
    try:
        # Try using Kaggle API if available
        from kaggle.api.competition_download import CompetitionDownload
        from kaggle.api.kaggle_api import KaggleApi
        
        logger.info("🔄 Using Kaggle API to download dataset...")
        api = KaggleApi()
        api.authenticate()
        api.competition_download_files('cassava-leaf-disease-classification', path=str(data_path))
        
        # Extract if zip file exists
        zip_file = data_path / "cassava-leaf-disease-classification.zip"
        if zip_file.exists():
            logger.info("📦 Extracting dataset...")
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(data_path)
            zip_file.unlink()  # Remove zip after extraction
            
    except ImportError:
        logger.error("❌ Kaggle API not installed. Install with: pip install kaggle")
        logger.info("📝 Manual download instructions:")
        logger.info("   1. Go to: https://www.kaggle.com/competitions/cassava-leaf-disease-classification/data")
        logger.info("   2. Download the dataset")
        logger.info("   3. Extract to: ./data/")
        raise
    
    except Exception as e:
        logger.error(f"❌ Download failed: {e}")
        logger.info("📝 Please download manually and extract to ./data/")
        raise
    
    if train_csv.exists():
        logger.info(f"✅ Successfully downloaded and extracted data to {data_path}")
        return data_path
    else:
        raise FileNotFoundError(f"Data download incomplete: {train_csv} not found")

def get_data_path(cfg: Union[DictConfig, dict]) -> Path:
    """
    Get data path, downloading from DVC remote if enabled, otherwise using local path.
    
    Args:
        cfg: Hydra configuration containing data and DVC settings
        
    Returns:
        Path to data directory
    """
    # Check if DVC is enabled
    if cfg.get("dvc", {}).get("enabled", False):
        dvc_target = cfg.dvc.get("target", "data")
        remote = cfg.dvc.get("remote", "storage")
        return download_dvc_data(dvc_target, remote)
    else:
        # Use local path directly
        if cfg.get("dvc", {}).get("local_storage", False):
            # Local DVC remote
            return download_dvc_data("data", "local")
        else:
            # Use direct path
            data_path = Path(cfg.data.dataroot)
            if not data_path.exists():
                # Try downloading from open source
                logger.warning(f"Local data not found at {data_path}")
                return download_data_from_open_source(cfg)
            return data_path

def download_dvc_data(
    dvc_target: str = "data",
    remote: str = "storage",
    force: bool = False,
) -> Path:
    """
    Download data from DVC remote storage.
    
    Args:
        dvc_target: DVC-tracked directory/file to download
        remote: DVC remote name
        force: Force re-download even if local exists
        
    Returns:
        Path to downloaded data
    """
    data_path = Path(dvc_target)
    train_csv = data_path / "train.csv"
    
    # Check if data already exists locally
    if train_csv.exists() and not force:
        logger.info(f"✅ Data already exists at {data_path.absolute()}")
        return data_path
    
    logger.info(f"📥 Downloading data from DVC remote '{remote}'...")
    
    try:
        # Initialize DVC repo
        repo = Repo()
        
        # Pull data from remote
        repo.pull(targets=[dvc_target], remote=remote, force=force)
        
        if train_csv.exists():
            logger.info(f"✅ Successfully downloaded data to {data_path.absolute()}")
            return data_path
        else:
            raise FileNotFoundError(f"Data download failed: {train_csv} not found after pull")
            
    except Exception as e:
        logger.error(f"❌ DVC download failed: {e}")
        logger.info("🔄 Falling back to open source download...")
        
        # Fallback to open source download
        return download_data_from_open_source()

def download_data_from_open_source(cfg: Optional[Union[DictConfig, dict]] = None) -> Path:
    """
    Fallback: Download data from open source (Kaggle) when DVC is not available.
    
    Args:
        cfg: Optional config to determine extract path
        
    Returns:
        Path to data directory
    """
    extract_path = "./data"
    if cfg:
        extract_path = cfg.data.dataroot
    
    return download_data(url="https://www.kaggle.com/competitions/cassava-leaf-disease-classification/data",
                         extract_path=extract_path)

def track_data_with_dvc(data_dir: str, remote: str = "storage"):
    """
    Track a data directory with DVC (use this once when adding new data).
    
    Args:
        data_dir: Directory to track
        remote: DVC remote name
    """
    repo = Repo()
    
    # Add data to DVC tracking
    repo.add(data_dir)
    
    # Push to remote
    repo.push(remote=remote)
    
    logger.info(f"✅ Data '{data_dir}' tracked and pushed to DVC remote '{remote}'")

def init_dvc_for_local_storage() -> Optional[Path]:
    """
    Initialize DVC for local storage (fallback for open source data).
    Creates a local DVC remote in .dvc/storage/
    
    Returns:
        Path to local remote or None if failed
    """
    local_remote_path = Path(".dvc/storage")
    local_remote_path.mkdir(parents=True, exist_ok=True)
    
    try:
        # Add local remote if it doesn't exist
        repo = Repo()
        repo.config["remote"] = repo.config.get("remote", {})
        
        if "local" not in repo.config["remote"]:
            repo.config["remote"]["local"] = {"url": str(local_remote_path.absolute())}
            repo.config["core"] = {"remote": "local"}
            repo.config.save()
            logger.info(f"✅ Local DVC remote initialized at {local_remote_path}")
        
        return local_remote_path
        
    except Exception as e:
        logger.warning(f"⚠️ Could not initialize local DVC remote: {e}")
        return None

def setup_dvc_environment(cfg: DictConfig) -> None:
    """
    Complete DVC environment setup.
    
    Args:
        cfg: Hydra configuration
    """
    logger.info("🔧 Setting up DVC environment...")
    
    # Initialize DVC if not already done
    if not Path(".dvc").exists():
        logger.info("Initializing DVC...")
        Repo.init()
    
    # Configure remote
    remote_name = cfg.dvc.get("remote", "storage")
    remote_url = f"gdrive://19syxN1-IUeIpzXeJUFS53xi3tyaSTKeU/cassava-disease-detection"
    
    repo = Repo()
    repo.config["remote"] = repo.config.get("remote", {})
    repo.config["remote"][remote_name] = {"url": remote_url}
    repo.config["core"] = {"remote": remote_name}
    
    # Additional settings
    repo.config["remote"][remote_name]["gdrive_acknowledge_abuse"] = "true"
    repo.config.save()
    
    logger.info(f"✅ DVC remote '{remote_name}' configured: {remote_url}")
    logger.info("   Run 'dvc push' after adding data to upload to Google Drive")