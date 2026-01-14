#!/usr/bin/env python3

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from embedder import EmbeddingStorage

def debug_embeddings():
    print("Debugging Embeddings")
    print("=" * 40)
    
    storage = EmbeddingStorage("~/.brain")
    all_docs = storage.list_embeddings()
    
    print(f"Found {len(all_docs)} documents in storage")
    
    if not all_docs.empty:
        for _, doc in all_docs.iterrows():
            print(f"\nFile: {doc['file_path']}")
            print(f"Embedding shape: {len(doc['embedding'])}")
            print(f"Embedding type: {type(doc['embedding'])}")
            print(f"Preview: {doc['content_preview'][:50]}...")
    
    # Test semantic search manually
    print("\n" + "=" * 40)
    print("Testing semantic search manually...")
    
    try:
        import numpy as np
        # Create a simple test embedding
        test_embedding = np.random.rand(384)
        
        results = storage.semantic_search(test_embedding, threshold=0.1, top_k=5)
        print(f"Search returned {len(results)} results")
        
        for result in results:
            print(f"  {result['file_path']}: {result['similarity']:.3f}")
    except Exception as e:
        print(f"Search error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_embeddings()