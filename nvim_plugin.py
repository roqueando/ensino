import sys
import os
from pathlib import Path
from typing import List, Optional
from datetime import datetime

import numpy as np
from pynvim import attach

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import Config
from embedder import EmbeddingStorage
QuestionGenerator = None
FlashcardManager = None

try:
    from question_engine import QuestionGenerator, FlashcardManager
    QuestionGenerator = QuestionGenerator
    FlashcardManager = FlashcardManager
    print("Learning features loaded successfully!")
except ImportError as e:
    print(f"Warning: question_engine module not available. Learning features will not work: {e}")


from sentence_transformers import SentenceTransformer

class BrainnEmbedder:
    def __init__(self):
        self.config = Config()
        self.storage = EmbeddingStorage(self.config.storage_dir)
        self.model: Optional[SentenceTransformer] = None
        self._load_model()
    
    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            # Force CPU device for optimal performance with small models
            self.model = SentenceTransformer(self.config.model_name, device=self.config.device)
            print(f"Loaded model: {self.config.model_name} on {self.config.device}")
        except ImportError:
            print("Error: sentence-transformers not installed. Please install with: pip install sentence-transformers")
            sys.exit(1)
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
    
    def connect_to_nvim(self):
        try:
            if os.path.exists(self.config.socket_path):
                nvim = attach('socket', path=self.config.socket_path)
            else:
                nvim = attach('child', argv=['nvim', '--embed'])
            return nvim
        except Exception as e:
            print(f"Error connecting to neovim: {e}")
            print("Make sure neovim is running with: nvim --listen /tmp/nvim.sock")
            return None
    
    def get_buffer_content(self, nvim) -> Optional[List[str]]:
        try:
            buffer = nvim.current.buffer
            return buffer[:]
        except Exception as e:
            print(f"Error getting buffer content: {e}")
            return None
    
    def get_buffer_path(self, nvim) -> Optional[str]:
        try:
            buffer = nvim.current.buffer
            return buffer.name
        except Exception as e:
            print(f"Error getting buffer path: {e}")
            return None
    
    def embed_buffer(self):
        nvim = self.connect_to_nvim()
        if not nvim:
            return False
        
        try:
            # Get buffer information
            content = self.get_buffer_content(nvim)
            file_path = self.get_buffer_path(nvim)
            
            if not content:
                nvim.command('echo "Error: Could not get buffer content"')
                return False
            
            if not file_path:
                nvim.command('echo "Error: Buffer has no file path"')
                return False
            
            # Check if file should be ignored
            if self.config.should_ignore_file(file_path):
                nvim.command('echo "Error: File type is ignored"')
                return False
            
            # Generate embedding
            text_content = '\n'.join(content)
            if self.model is None:
                print("Error: Model not loaded. Check sentence-transformers installation.")
                return False
            embedding = self.model.encode(text_content, convert_to_numpy=True)
            
            # Save embedding
            self.storage.save_embedding(file_path, content, embedding)
            
            # Show success message
            line_count = len(content)
            nvim.command(f'echo "Successfully embedded {file_path} ({line_count} lines)"')
            
            return True
            
        except Exception as e:
            nvim.command(f'echo "Error embedding buffer: {e}"')
            return False
        finally:
            nvim.close()
    
    def list_embeddings_command(self):
        try:
            df = self.storage.list_embeddings()
            if df.empty:
                print("No embeddings found")
                return
            
            print(f"\nFound {len(df)} embeddings:")
            for _, row in df.iterrows():
                print(f"  {row['file_path']} - {row['timestamp']}")
        except Exception as e:
            print(f"Error listing embeddings: {e}")
    
    def semantic_search_command(self, query: str, threshold: Optional[float] = None, top_k: Optional[int] = None):
        """Perform semantic search on embeddings"""
        try:
            # Use config defaults if not specified
            if threshold is None:
                threshold = self.config.similarity_threshold
            if top_k is None:
                top_k = self.config.max_search_results
            
            # Generate query embedding
            if self.model is None:
                print("Error: Model not loaded. Check sentence-transformers installation.")
                return
            query_embedding = self.model.encode(query, convert_to_numpy=True)
            
            # Perform semantic search
            results = self.storage.semantic_search(query_embedding, threshold, top_k)
            
            if not results:
                print(f"No results found for query: '{query}' (threshold: {threshold})")
                return
            
            print(f"\nFound {len(results)} results for '{query}' (threshold: {threshold}):")
            print("-" * 80)
            
            for i, result in enumerate(results, 1):
                similarity_score = result['similarity']
                file_path = result['file_path']
                content_preview = result['content_preview'][:100] + "..." if len(result['content_preview']) > 100 else result['content_preview']
                
                print(f"\n{i}. {file_path} (similarity: {similarity_score:.3f})")
                print(f"   Preview: {content_preview}")
            
        except Exception as e:
            print(f"Error in semantic search: {e}")
            return
    
    def connect_command(self, file_path: Optional[str] = None):
        """Auto-connect documents based on similarity"""
        try:
            if not file_path:
                # Get current buffer path from neovim
                nvim = self.connect_to_nvim()
                if not nvim:
                    return False
                file_path = self.get_buffer_path(nvim)
                nvim.close()
            
            if not file_path:
                print("Error: No file path specified and no current buffer")
                return
            
            # Auto-connect to similar documents
            threshold = self.config.auto_connect_threshold
            connections_count = self.storage.auto_connect_documents(file_path, threshold)
            
            print(f"Connected {file_path} to {connections_count} similar documents (threshold: {threshold})")
            return True
            
        except Exception as e:
            print(f"Error connecting documents: {e}")
    
    def analyze_command(self, file_path: Optional[str] = None):
        """Analyze code structure for learning"""
        try:
            if not file_path:
                # Get current buffer path from neovim
                nvim = self.connect_to_nvim()
                if not nvim:
                    return False
                file_path = self.get_buffer_path(nvim)
                nvim.close()
            
            if not file_path:
                print("Error: No file path specified and no current buffer")
                return
            
            # Analyze code structure
            analysis = self.storage.analyze_code_structure(file_path)
            
            if 'error' in analysis:
                print(f"Error analyzing {file_path}: {analysis['error']}")
                return
            
            # Save knowledge points
            self.storage.save_knowledge_points(file_path, analysis)
            print(f"✓ Knowledge points saved for {file_path}")
            
            print(f"\nCode Analysis for {file_path}")
            print("=" * 50)
            print(f"Difficulty: {analysis['difficulty']}")
            print(f"Functions: {len(analysis['functions'])}")
            print(f"Classes: {len(analysis['classes'])}")
            print(f"Algorithms: {', '.join(analysis['algorithms'])}")
            print(f"Complexity Score: {analysis['complexity_score']:.1f}")
            print(f"Key Concepts: {', '.join(analysis['concepts'][:5])}")
            
            return True
            
        except Exception as e:
            print(f"Error analyzing code: {e}")
            return False
    
    def learn_command(self, file_path: Optional[str] = None, max_questions: int = 10):
        """Generate flashcards from code analysis"""
        try:
            if not file_path:
                # Get current buffer path from neovim
                nvim = self.connect_to_nvim()
                if not nvim:
                    return False
                file_path = self.get_buffer_path(nvim)
                nvim.close()
            
            if not file_path:
                print("Error: No file path specified and no current buffer")
                return
            
            # Get knowledge points
            knowledge_points = self.storage.get_knowledge_points(file_path)
            if not knowledge_points:
                print(f"No knowledge points found for {file_path}. Run 'analyze' first.")
                return
            
            # Generate questions
            if QuestionGenerator is None:
                print("Error: QuestionGenerator not available. Install question_engine module.")
                return False
            
            question_gen = QuestionGenerator()
            questions = question_gen.generate_questions(knowledge_points, max_questions)
            
            # Create flashcards
            if FlashcardManager is None:
                print("Error: FlashcardManager not available. Install question_engine module.")
                return False
            
            flashcard_mgr = FlashcardManager(self.config.storage_dir)
            card_ids = flashcard_mgr.create_flashcards(file_path, questions)
            
            print(f"\nGenerated {len(questions)} flashcards for {file_path}")
            print("=" * 50)
            for i, question in enumerate(questions[:5], 1):
                print(f"\n{i}. [{question['difficulty'].upper()}] {question['question']}")
                print(f"   Answer: {question['answer']}")
                print(f"   Type: {question['type']}")
            
            print(f"\nTotal flashcards created: {len(card_ids)}")
            print("Use 'study' command to begin learning session.")
            
            return True
            
        except Exception as e:
            print(f"Error generating flashcards: {e}")
            return False
    
    def study_command(self, session_minutes: int = 15, max_cards: int = 10):
        """Start study session with spaced repetition"""
        try:
            flashcard_mgr = FlashcardManager(self.config.storage_dir)
            
            # Get cards due for review
            due_cards = flashcard_mgr.get_cards_for_review(max_cards=max_cards)
            
            if not due_cards:
                print("No cards due for review. Use 'learn' to generate flashcards first.")
                return
            
            print(f"\nStarting {session_minutes}-minute study session")
            print(f"Cards to review: {len(due_cards)}")
            print("=" * 50)
            
            # Interactive review session
            reviewed_cards = []
            start_time = datetime.now()
            
            for i, card in enumerate(due_cards, 1):
                print(f"\n--- Card {i}/{len(due_cards)} ---")
                print(f"Question: {card['question']}")
                print(f"Type: {card['question_type']}")
                print(f"Difficulty: {card['difficulty']}")
                print("Press Enter to show answer...")
                
                # In real implementation, wait for user input
                print(f"Answer: {card['answer']}")
                print(f"\nRate your confidence (1-5): ", end="")
                
                # Simulate user confidence for now
                confidence = 3  # Medium confidence
                
                print(f"Recorded confidence: {confidence}")
                
                # Update card
                flashcard_mgr.update_card_review(card['id'], confidence)
                reviewed_cards.append({
                    'id': card['id'],
                    'confidence': confidence
                })
                
                if i >= len(due_cards) - 1:
                    print("\nSession complete or press q to continue")
                    break
            
            session_time = (datetime.now() - start_time).total_seconds() / 60
            
            print(f"\nStudy session complete!")
            print(f"Time spent: {session_time:.1f} minutes")
            print(f"Cards reviewed: {len(reviewed_cards)}")
            print(f"Average confidence: {sum(c['confidence'] for c in reviewed_cards) / len(reviewed_cards):.1f}")
            
            return True
            
        except Exception as e:
            print(f"Error during study session: {e}")
            return False
    
    def connections_command(self, file_path: Optional[str] = None):
        """Show document connections"""
        try:
            if not file_path:
                # Get current buffer path from neovim
                nvim = self.connect_to_nvim()
                if not nvim:
                    return False
                file_path = self.get_buffer_path(nvim)
                nvim.close()
            
            if not file_path:
                print("Error: No file path specified and no current buffer")
                return
            
            # Get connections for the file
            threshold = self.config.similarity_threshold
            connections = self.storage.get_document_connections(file_path, threshold)
            
            if not connections:
                print(f"No connections found for {file_path} (threshold: {threshold})")
                return
            
            print(f"\nConnections for {file_path} (threshold: {threshold}):")
            print("├── " + "\n├── ".join([
                f"{conn['file_path']} (similarity: {conn['similarity']:.3f})" 
                for conn in connections
            ]))
            print(f"\nTotal: {len(connections)} connections")
            
        except Exception as e:
            print(f"Error getting connections: {e}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python nvim_plugin.py <command>")
        print("Commands:")
        print("  embed              - Embed current neovim buffer")
        print("  list               - List all embeddings")
        print("  search <pattern>   - Search embeddings by filename pattern")
        print("  search-semantic <query> - Search embeddings by semantic similarity")
        print("  connect [file]    - Auto-connect documents (use current buffer if no file)")
        print("  connections [file] - Show document connections")
        print("  analyze [file]     - Analyze code structure for learning")
        print("  learn [file]       - Generate flashcards from code analysis")
        print("  study [minutes]    - Start interactive study session")
        sys.exit(1)
    
    embedder = BrainnEmbedder()
    command = sys.argv[1].lower()
    
    if command == "embed":
        embedder.embed_buffer()
    elif command == "list":
        embedder.list_embeddings_command()
    elif command == "search" and len(sys.argv) > 2:
        pattern = sys.argv[2]
        try:
            df = embedder.storage.search_by_path(pattern)
            if df.empty:
                print(f"No embeddings found matching: {pattern}")
                return
            
            print(f"\nFound {len(df)} embeddings matching '{pattern}':")
            for _, row in df.iterrows():
                print(f"  {row['file_path']} - {row['timestamp']}")
        except Exception as e:
            print(f"Error searching embeddings: {e}")
    elif command == "search-semantic" and len(sys.argv) > 2:
        query = sys.argv[2]
        threshold = float(sys.argv[3]) if len(sys.argv) > 3 else None
        top_k = int(sys.argv[4]) if len(sys.argv) > 4 else None
        embedder.semantic_search_command(query, threshold, top_k)
    elif command == "connect":
        file_path = sys.argv[2] if len(sys.argv) > 2 else None
        embedder.connect_command(file_path)
    elif command == "connections":
        file_path = sys.argv[2] if len(sys.argv) > 2 else None
        embedder.connections_command(file_path)
    elif command == "analyze":
        file_path = sys.argv[2] if len(sys.argv) > 2 else None
        max_questions = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        embedder.analyze_command(file_path)
    elif command == "learn":
        file_path = sys.argv[2] if len(sys.argv) > 2 else None
        max_questions = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        embedder.learn_command(file_path, max_questions)
    elif command == "study":
        session_minutes = int(sys.argv[2]) if len(sys.argv) > 2 else 15
        max_cards = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        embedder.study_command(session_minutes, max_cards)
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()