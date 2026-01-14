#!/bin/bash

# Brainn Installation Script
echo "Brainn - Neovim Buffer Embedding Generator"
echo "=========================================="

# Check Python version
python_version=$(python3 --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+')
if [[ $(echo "$python_version >= 3.8" | bc -l 2>/dev/null || echo "1") == "1" ]]; then
    echo "✓ Python $python_version detected"
else
    echo "✗ Python 3.8+ required, found $python_version"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install pynvim pandas pyarrow numpy

# Install sentence-transformers (optional)
read -p "Install sentence-transformers for embedding generation? (y/n): " install_st
if [[ $install_st == "y" || $install_st == "Y" ]]; then
    echo "Installing sentence-transformers (this may take a while)..."
    pip install sentence-transformers torch transformers tqdm
fi

# Create .brain directory
mkdir -p ~/.brain

# Test installation
echo "Testing installation..."
python test_install.py

echo ""
echo "Installation complete!"
echo ""
echo "Usage:"
echo "1. Start neovim with: nvim --listen /tmp/nvim.sock"
echo "2. In another terminal: python nvim_plugin.py embed"
echo "3. Or add to neovim config: nnoremap <leader>ee :!python /path/to/brainn/nvim_plugin.py embed<CR>"
echo ""
echo "For more info, see README.md"