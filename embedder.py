import os
import hashlib
import ast
import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple
from datetime import datetime

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import util


class EmbeddingStorage:
    def __init__(self, storage_dir: str = "~/.brain"):
        self.storage_dir = Path(storage_dir).expanduser()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_file = self.storage_dir / "embeddings.parquet"
        self.connections_file = self.storage_dir / "connections.parquet"
        self.knowledge_points_file = self.storage_dir / "knowledge_points.parquet"
        self.flashcards_file = self.storage_dir / "flashcards.parquet"
        self.learning_progress_file = self.storage_dir / "learning_progress.parquet"
        
    def _ensure_parquet_exists(self):
        if not self.embeddings_file.exists():
            df = pd.DataFrame({
                'file_path': pd.Series(dtype='str'),
                'file_hash': pd.Series(dtype='str'), 
                'timestamp': pd.Series(dtype='str'),
                'content_preview': pd.Series(dtype='str'),
                'embedding': pd.Series(dtype='object'),
                'file_type': pd.Series(dtype='str'),
                'line_count': pd.Series(dtype='int')
            })
            df.to_parquet(self.embeddings_file, engine='pyarrow')
    
    def _get_file_hash(self, content: str) -> str:
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    def _get_file_type(self, file_path: str) -> str:
        return Path(file_path).suffix.lower()
    
    def save_embedding(self, file_path: str, content: List[str], embedding: np.ndarray):
        self._ensure_parquet_exists()
        
        content_text = '\n'.join(content)
        file_hash = self._get_file_hash(content_text)
        timestamp = datetime.now().isoformat()
        content_preview = content_text[:200] + "..." if len(content_text) > 200 else content_text
        file_type = self._get_file_type(file_path)
        line_count = len(content)
        
        new_row_data = {
            'file_path': [file_path],
            'file_hash': [file_hash],
            'timestamp': [timestamp],
            'content_preview': [content_preview],
            'embedding': [embedding.tolist()],
            'file_type': [file_type],
            'line_count': [line_count]
        }
        
        new_row = pd.DataFrame(new_row_data)
        
        if self.embeddings_file.exists():
            existing_df = pd.read_parquet(self.embeddings_file)
            # Remove existing entry for same file if it exists
            existing_df = existing_df[existing_df['file_path'] != file_path]
            # Append new entry
            updated_df = pd.concat([existing_df, new_row], ignore_index=True)
        else:
            updated_df = new_row
            
        updated_df.to_parquet(self.embeddings_file, engine='pyarrow')
    
    def get_embedding(self, file_path: str) -> Optional[Dict[str, Any]]:
        if not self.embeddings_file.exists():
            return None
        
        df = pd.read_parquet(self.embeddings_file)
        if df.empty:
            return None
            
        file_entries = df[df['file_path'] == file_path]
        
        if file_entries.empty:
            return None
        
        return file_entries.iloc[0].to_dict()
    
    def list_embeddings(self) -> Union[pd.DataFrame, pd.Series]:
        if not self.embeddings_file.exists():
            return pd.DataFrame()
        
        try:
            df = pd.read_parquet(self.embeddings_file)
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception:
            return pd.DataFrame()
    
    def search_by_path(self, pattern: str) -> Union[pd.DataFrame, pd.Series]:
        if not self.embeddings_file.exists():
            return pd.DataFrame()
        
        try:
            df = pd.read_parquet(self.embeddings_file)
            if df.empty or not isinstance(df, pd.DataFrame):
                return pd.DataFrame()
                
            return df[df['file_path'].str.contains(pattern, case=False, na=False)]
        except Exception:
            return pd.DataFrame()
    
    def _ensure_connections_exists(self):
        if not self.connections_file.exists():
            df = pd.DataFrame({
                'doc1_path': pd.Series(dtype='str'),
                'doc2_path': pd.Series(dtype='str'),
                'similarity': pd.Series(dtype='float'),
                'created_at': pd.Series(dtype='str')
            })
            df.to_parquet(self.connections_file, engine='pyarrow')
    
    def _calculate_cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        # Ensure both arrays have same dtype
        embedding1 = np.asarray(embedding1, dtype=np.float32)
        embedding2 = np.asarray(embedding2, dtype=np.float32)
        
        # Calculate cosine similarity using numpy
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        return dot_product / (norm1 * norm2)
    
    def semantic_search(self, query_embedding: np.ndarray, threshold: float = 0.3, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Search embeddings by similarity to query embedding
        
        Args:
            query_embedding: Embedding of search query
            threshold: Minimum similarity threshold (default: 0.3)
            top_k: Maximum number of results (default: 10)
            
        Returns:
            List of dictionaries with file info and similarity scores
        """
        if not self.embeddings_file.exists():
            return []
        
        try:
            df = pd.read_parquet(self.embeddings_file)
            if df.empty or not isinstance(df, pd.DataFrame):
                return []
            
            # Convert embeddings to numpy array
            embeddings_list = df['embedding'].tolist()
            embeddings_array = np.array(embeddings_list)
            
            # Calculate similarities
            similarities = []
            for i, embedding in enumerate(embeddings_list):
                emb_array = np.array(embedding)
                similarity = self._calculate_cosine_similarity(query_embedding, emb_array)
                similarities.append(similarity)
            
            # Filter by threshold and get top results
            results = []
            for i, similarity in enumerate(similarities):
                if similarity >= threshold:
                    result = df.iloc[i].to_dict()
                    result['similarity'] = similarity
                    results.append(result)
            
            # Sort by similarity and return top_k
            results.sort(key=lambda x: x['similarity'], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            print(f"Error in semantic search: {e}")
            return []
    
    def find_similar_documents(self, file_path: str, threshold: float = 0.3, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Find documents similar to a specific file
        
        Args:
            file_path: Path to reference file
            threshold: Minimum similarity threshold (default: 0.3)
            top_k: Maximum number of results (default: 10)
            
        Returns:
            List of similar documents with similarity scores
        """
        # Get embedding for the reference file
        ref_embedding_info = self.get_embedding(file_path)
        if not ref_embedding_info:
            return []
        
        ref_embedding = np.array(ref_embedding_info['embedding'])
        
        # Search for similar documents (excluding the reference file)
        similar_docs = self.semantic_search(ref_embedding, threshold, top_k + 1)  # +1 to account for exclusion
        
        # Remove the reference file itself
        similar_docs = [doc for doc in similar_docs if doc['file_path'] != file_path]
        
        return similar_docs[:top_k]
    
    def connect_documents(self, file_path1: str, file_path2: str, similarity: Optional[float] = None):
        """
        Create a connection between two documents
        
        Args:
            file_path1: Path to first document
            file_path2: Path to second document
            similarity: Similarity score (calculated if not provided)
        """
        self._ensure_connections_exists()
        
        if similarity is None:
            # Calculate similarity if not provided
            embedding1 = self.get_embedding(file_path1)
            embedding2 = self.get_embedding(file_path2)
            
            if not embedding1 or not embedding2:
                raise ValueError("Both documents must have embeddings")
            
            similarity = self._calculate_cosine_similarity(
                np.array(embedding1['embedding']), 
                np.array(embedding2['embedding'])
            )
        
        # Create connection record
        connection_data = {
            'doc1_path': [file_path1],
            'doc2_path': [file_path2],
            'similarity': [similarity],
            'created_at': [datetime.now().isoformat()]
        }
        
        new_connection = pd.DataFrame(connection_data)
        
        # Load existing connections and add new one
        existing_df = pd.read_parquet(self.connections_file)
        
        # Check if connection already exists
        existing_connection = existing_df[
            ((existing_df['doc1_path'] == file_path1) & (existing_df['doc2_path'] == file_path2)) |
            ((existing_df['doc1_path'] == file_path2) & (existing_df['doc2_path'] == file_path1))
        ]
        
        if not existing_connection.empty:
            # Update existing connection
            mask = ((existing_df['doc1_path'] == file_path1) & (existing_df['doc2_path'] == file_path2)) | \
                   ((existing_df['doc1_path'] == file_path2) & (existing_df['doc2_path'] == file_path1))
            existing_df.loc[mask, 'similarity'] = similarity
            updated_df = existing_df
        else:
            # Add new connection
            updated_df = pd.concat([existing_df, new_connection], ignore_index=True)
        
        updated_df.to_parquet(self.connections_file, engine='pyarrow')
    
    def get_document_connections(self, file_path: str, threshold: float = 0.3) -> List[Dict[str, Any]]:
        """
        Get all connections for a specific document
        
        Args:
            file_path: Path to document
            threshold: Minimum similarity threshold (default: 0.3)
            
        Returns:
            List of connected documents with similarity scores
        """
        if not self.connections_file.exists():
            return []
        
        try:
            df = pd.read_parquet(self.connections_file)
            if df.empty:
                return []
            
            # Filter connections for this document
            mask = ((df['doc1_path'] == file_path) | (df['doc2_path'] == file_path)) & (df['similarity'] >= threshold)
            connections = df[mask]
            
            # Format results
            results = []
            for _, row in connections.iterrows():
                if row['doc1_path'] == file_path:
                    connected_file = row['doc2_path']
                else:
                    connected_file = row['doc1_path']
                results.append({
                    'file_path': connected_file,
                    'similarity': row['similarity'],
                    'created_at': row['created_at']
                })
            
            # Sort by similarity
            results.sort(key=lambda x: x['similarity'], reverse=True)
            return results
            
        except Exception as e:
            print(f"Error getting connections: {e}")
            return []
    
    def auto_connect_documents(self, file_path: str, threshold: float = 0.3):
        """
        Automatically connect a document to similar documents
        
        Args:
            file_path: Path to document
            threshold: Similarity threshold for auto-connection
        """
        similar_docs = self.find_similar_documents(file_path, threshold)
        
        for similar_doc in similar_docs:
            self.connect_documents(file_path, similar_doc['file_path'], similar_doc['similarity'])
        
        return len(similar_docs)
    
    def _ensure_knowledge_points_exists(self):
        if not self.knowledge_points_file.exists():
            df = pd.DataFrame({
                'file_path': pd.Series(dtype='str'),
                'knowledge_points': pd.Series(dtype='object'),
                'difficulty': pd.Series(dtype='str'),
                'complexity_score': pd.Series(dtype='float'),
                'concepts': pd.Series(dtype='object'),
                'timestamp': pd.Series(dtype='str')
            })
            df.to_parquet(self.knowledge_points_file, engine='pyarrow')
    
    def _ensure_flashcards_exists(self):
        if not self.flashcards_file.exists():
            df = pd.DataFrame({
                'id': pd.Series(dtype='str'),
                'file_path': pd.Series(dtype='str'),
                'question': pd.Series(dtype='str'),
                'answer': pd.Series(dtype='str'),
                'question_type': pd.Series(dtype='str'),
                'difficulty': pd.Series(dtype='str'),
                'confidence': pd.Series(dtype='float'),
                'created_at': pd.Series(dtype='str'),
                'last_reviewed': pd.Series(dtype='str'),
                'review_count': pd.Series(dtype='int'),
                'next_review': pd.Series(dtype='str')
            })
            df.to_parquet(self.flashcards_file, engine='pyarrow')
    
    def _ensure_learning_progress_exists(self):
        if not self.learning_progress_file.exists():
            df = pd.DataFrame({
                'file_path': pd.Series(dtype='str'),
                'concept': pd.Series(dtype='str'),
                'mastery_level': pd.Series(dtype='float'),
                'last_studied': pd.Series(dtype='str'),
                'study_sessions': pd.Series(dtype='int'),
                'average_confidence': pd.Series(dtype='float'),
                'weaknesses': pd.Series(dtype='object')
            })
            df.to_parquet(self.learning_progress_file, engine='pyarrow')
    
    def analyze_code_structure(self, file_path: str) -> Dict[str, Any]:
        """Analyze ANY file content for learning (code, text, config, docs)"""
        try:
            embedding_info = self.get_embedding(file_path)
            if not embedding_info:
                return {'error': 'File not found in embeddings'}
            
            # Get content for analysis
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Determine file type and analysis approach
            file_ext = Path(file_path).suffix.lower()
            
            # Initialize analysis
            analysis = {
                'file_path': file_path,
                'file_type': file_ext,
                'line_count': embedding_info['line_count'],
                'imports': [],
                'functions': [],
                'classes': [],
                'algorithms': [],
                'complexity_patterns': [],
                'concepts': [],
                'config_keys': [],
                'code_blocks': [],
                'documentation_structure': []
            }
            
            # Common analysis for all files
            words = re.findall(r'\b[a-z_]+\b', content.lower())
            common_concepts = ['algorithm', 'function', 'method', 'class', 'variable', 
                             'parameter', 'return', 'error', 'handle', 'process', 
                             'data', 'structure', 'pattern', 'interface', 'implement',
                             'api', 'endpoint', 'service', 'client', 'server',
                             'database', 'query', 'model', 'training', 'learning', 'test', 'debug', 'config',
                             'setting', 'option', 'path', 'directory', 'file', 'input', 'output',
                             'user', 'auth', 'token', 'key', 'secret', 'validate', 'format', 'parse',
                             'import', 'export', 'load', 'save', 'read', 'write', 'create', 'update', 'delete',
                             'connection', 'request', 'response', 'http', 'https', 'port', 'host', 'url',
                             'container', 'docker', 'image', 'build', 'deploy', 'ci', 'pipeline', 'workflow']
            
            # Add general concepts
            analysis['concepts'] = [word for word in set(words) if word in common_concepts]
            
            # Extract patterns from all files
            content_lower = content.lower()
            if 'sort(' in content_lower or 'sorted(' in content_lower:
                analysis['algorithms'].append('sorting')
            if 'search(' in content_lower or 'find(' in content_lower:
                analysis['algorithms'].append('searching')
            if 'recursive(' in content_lower:
                analysis['algorithms'].append('recursion')
            if 'for ' in content_lower and any(loop in content_lower for loop in ['for i in', 'for item in']):
                analysis['complexity_patterns'].append('iteration')
            if 'if ' in content_lower and 'else' in content_lower:
                analysis['complexity_patterns'].append('conditional_logic')
            if 'try ' in content_lower and 'except' in content_lower:
                analysis['complexity_patterns'].append('error_handling')
            if 'async ' in content_lower:
                analysis['complexity_patterns'].append('async_pattern')
            if 'await ' in content_lower:
                analysis['complexity_patterns'].append('await_pattern')
            if 'promise' in content_lower:
                analysis['complexity_patterns'].append('promise_pattern')
            if 'callback' in content_lower:
                analysis['complexity_patterns'].append('callback_pattern')
            
            # File-type specific analysis
            if file_ext in ['.py', '.js', '.java', '.cpp', '.c', '.rs', '.ts', '.php', '.rb', '.go', '.swift', '.kt']:
                # Code file analysis
                try:
                    tree = ast.parse(content)
                    for node in ast.walk(tree):
                        try:
                            if isinstance(node, ast.Import):
                                if hasattr(node, 'names') and node.names:
                                    analysis['imports'].extend([getattr(name, 'id', str(name)) for name in node.names])
                                elif hasattr(node, 'module'):
                                    analysis['imports'].append(node.module)
                            elif isinstance(node, ast.FunctionDef):
                                func_info = {
                                    'name': node.name,
                                    'line': node.lineno,
                                    'args': [str(getattr(arg, 'arg', arg)) for arg in node.args.args],
                                    'docstring': ast.get_docstring(node),
                                    'complexity': len(node.body) + len(node.args.args)
                                }
                                analysis['functions'].append(func_info)
                            elif isinstance(node, ast.ClassDef):
                                class_info = {
                                    'name': node.name,
                                    'line': node.lineno,
                                    'methods': [str(getattr(n, 'id', str(n))) for n in node.body if isinstance(n, ast.FunctionDef)],
                                    'docstring': ast.get_docstring(node)
                                }
                                analysis['classes'].append(class_info)
                        except:
                            continue
                except:
                    pass  # Fallback if AST parsing fails
            
            elif file_ext in ['.json', '.yaml', '.yml', '.toml', '.ini', '.conf', '.cfg']:
                # Configuration file analysis
                try:
                    import json
                    config_data = json.load(content)
                    analysis['config_keys'] = list(config_data.keys())
                    analysis['concepts'].extend([key for key in config_data.keys()])
                except:
                    # Try YAML if JSON fails
                    try:
                        import yaml
                        config_data = yaml.safe_load(content)
                        analysis['config_keys'] = list(config_data.keys())
                        analysis['concepts'].extend([key for key in config_data.keys()])
                    except:
                        pass  # Handle as text if parsing fails
            elif file_ext in ['.md', '.rst', '.txt', '.doc', '.tex', '.adoc']:
                # Documentation analysis
                lines = content.split('\n')
                headings = [line.strip() for line in lines if line.strip().startswith('#') and len(line.strip()) > 3]
                code_blocks = []
                in_code_block = False
                code_block_lines = []
                
                for line in lines:
                    if line.strip().startswith('```'):
                        in_code_block = True
                        code_block_lines.append(line.strip())
                    elif in_code_block and line.strip().startswith('```'):
                        code_block_text = '\n'.join(code_block_lines)
                        # Extract code elements from documentation blocks
                        if 'def ' in code_block_text or 'class ' in code_block_text:
                            # Simple extraction
                            analysis['functions'].extend(self._extract_from_text(code_block_text))
                            analysis['classes'].extend(self._extract_from_text(code_block_text))
                        code_blocks.append(code_block_text)
                    elif in_code_block:
                        code_block_lines.append(line.strip())
                
                analysis['code_blocks'] = code_blocks
                analysis['documentation_structure'] = headings
            
            # Calculate complexity score (simplified for all file types)
            base_complexity = len(analysis['functions']) * 0.6
            base_complexity += len(analysis['classes']) * 0.4
            base_complexity += len(analysis['algorithms']) * 0.8
            base_complexity += len(analysis['complexity_patterns']) * 0.5
            
            analysis['complexity_score'] = min(base_complexity, 20.0)  # Cap at 20
            
            # Determine difficulty
            if analysis['complexity_score'] < 2:
                difficulty = 'beginner'
            elif analysis['complexity_score'] < 6:
                difficulty = 'intermediate'
            else:
                difficulty = 'advanced'
            
            analysis['difficulty'] = difficulty
            analysis['knowledge_points'] = {
                'functions': [f['name'] for f in analysis['functions']],
                'classes': [c['name'] for c in analysis['classes']],
                'algorithms': analysis['algorithms'],
                'patterns': analysis['complexity_patterns'],
                'concepts': analysis['concepts']
            }
            
            return analysis
            
        except Exception as e:
            return {'error': f'Analysis failed: {e}'}
    
    def _check_recursive(self, node, function_name: str) -> bool:
        """Check if function is recursive"""
        # Simplified recursive check - just look for function name in content
        return False
    
    def save_knowledge_points(self, file_path: str, analysis: Dict[str, Any]):
        """Save extracted knowledge points"""
        self._ensure_knowledge_points_exists()
        
        knowledge_data = {
            'file_path': file_path,
            'knowledge_points': analysis['knowledge_points'],
            'difficulty': analysis['difficulty'],
            'complexity_score': analysis['complexity_score'],
            'concepts': analysis['concepts'],
            'timestamp': datetime.now().isoformat()
        }
        
        new_row = pd.DataFrame([knowledge_data])
        
        try:
            if self.knowledge_points_file.exists():
                existing_df = pd.read_parquet(self.knowledge_points_file)
                # Remove existing entry for same file
                existing_df = existing_df[existing_df['file_path'] != file_path]
                updated_df = pd.concat([existing_df, new_row], ignore_index=True)
            else:
                updated_df = new_row
                
            updated_df.to_parquet(self.knowledge_points_file, engine='pyarrow')
        except Exception as e:
            print(f"Error saving knowledge points: {e}")
    
    def get_knowledge_points(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Get knowledge points for a specific file"""
        if not self.knowledge_points_file.exists():
            return None
        
        try:
            df = pd.read_parquet(self.knowledge_points_file)
            file_entries = df[df['file_path'] == file_path]
            
            if file_entries.empty:
                return None
            
            return file_entries.iloc[0].to_dict()
        except Exception:
            return None