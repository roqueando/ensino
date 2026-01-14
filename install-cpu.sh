#!/bin/bash

# Brainn Installation Script (CPU Only)
echo "Brainn - Neovim Buffer Embedding Generator (CPU Only)"
echo "====================================================="

# Install dependencies (CPU only)
echo "Installing dependencies (CPU optimized)..."
pip install pynvim pandas pyarrow numpy

# Install CPU-only PyTorch (much smaller and faster for embeddings)
echo "Installing CPU-optimized PyTorch..."
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install sentence-transformers
echo "Installing sentence-transformers..."
pip install sentence-transformers

# Create .brain directory
mkdir -p ~/.brain

# Test installation
echo "Testing installation..."
python test_install.py

echo ""
echo "CPU-optimized installation complete!"
echo ""
echo "Usage:"
echo "1. Start neovim with: nvim --listen /tmp/nvim.sock"
echo "2. In another terminal: python nvim_plugin.py embed"
echo "3. Or add to neovim config: nnoremap <leader>ee :!python /path/to/brainn/nvim_plugin.py embed<CR>"
echo ""
echo "Note: This uses CPU-only PyTorch, which is optimal for small embedding models like all-MiniLM-L6-v2"
echo "      Much smaller installation (~200MB vs 2GB+) and faster startup for this use case."
