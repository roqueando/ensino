import os
from pathlib import Path
from typing import Dict, Any


class Config:
    def __init__(self):
        self.home_dir = Path.home()
        self.brain_dir = self.home_dir / ".brain"
        
        # Embedding model settings
        self.model_name = os.getenv("BRAINN_MODEL", "all-MiniLM-L6-v2")
        self.chunk_size = int(os.getenv("BRAINN_CHUNK_SIZE", "1000"))
        self.max_tokens = int(os.getenv("BRAINN_MAX_TOKENS", "8192"))
        
        # Force CPU usage for small models
        self.device = os.getenv("BRAINN_DEVICE", "cpu")
        
        # Semantic search settings
        self.similarity_threshold = float(os.getenv("BRAINN_THRESHOLD", "0.3"))
        self.max_search_results = int(os.getenv("BRAINN_MAX_RESULTS", "10"))
        self.auto_connect_threshold = float(os.getenv("BRAINN_CONNECT_THRESHOLD", "0.3"))
        
        # Storage settings
        self.storage_dir = os.getenv("BRAINN_STORAGE_DIR", str(self.brain_dir))
        self.embeddings_file = "embeddings.parquet"
        self.connections_file = "connections.parquet"
        self.backup_count = int(os.getenv("BRAINN_BACKUP_COUNT", "3"))
        
        # Neovim settings
        self.socket_path = os.getenv("NVIM_LISTEN_ADDRESS", "/tmp/nvim.sock")
        self.keybinding = os.getenv("BRAINN_KEYBINDING", "<leader>ee")
        
        # Processing settings
        self.auto_save = os.getenv("BRAINN_AUTO_SAVE", "false").lower() == "true"
        self.ignore_patterns = [
            "*.tmp", "*.log", "*.cache", ".git/*", "node_modules/*",
            "__pycache__/*", "*.pyc", ".DS_Store"
        ]
        
    def get_model_config(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "chunk_size": self.chunk_size,
            "max_tokens": self.max_tokens
        }
        
    def get_storage_config(self) -> Dict[str, Any]:
        return {
            "storage_dir": self.storage_dir,
            "embeddings_file": self.embeddings_file,
            "backup_count": self.backup_count
        }
        
    def get_nvim_config(self) -> Dict[str, Any]:
        return {
            "socket_path": self.socket_path,
            "keybinding": self.keybinding
        }
    
    def get_search_config(self) -> Dict[str, Any]:
        return {
            "similarity_threshold": self.similarity_threshold,
            "max_search_results": self.max_search_results,
            "auto_connect_threshold": self.auto_connect_threshold
        }
        
    def should_ignore_file(self, file_path: str) -> bool:
        file_path = str(file_path)
        for pattern in self.ignore_patterns:
            if pattern.startswith("*"):
                if file_path.endswith(pattern[1:]):
                    return True
            elif pattern.endswith("/*"):
                if pattern[:-2] in file_path:
                    return True
            elif pattern in file_path:
                return True
        return False