import os
import random
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd


class QuestionGenerator:
    def __init__(self):
        self.question_templates = {
            'definition': [
                "What does the function '{func_name}' do?",
                "What is the purpose of '{class_name}'?",
                "What does the variable '{var_name}' represent?"
                "What type of value should be passed to '{param}'?",
                "What happens if '{param}' is None or empty?"
            ],
            'parameters': [
                "What is the role of the parameter '{param}' in function '{func_name}'?",
                "What type of value should be passed to '{param}'?",
                "What happens if '{param}' is None or empty?"
            ],
            'algorithm': [
                "What algorithm does '{func_name}' implement?",
                "What is the time complexity of '{func_name}'?",
                "What are the edge cases for '{func_name}'?",
                "How does '{func_name}' handle empty or invalid input?"
            ],
            'pattern': [
                "What design pattern is used in this code?",
                "How does this code handle error cases?",
                "What would happen if this pattern was not used?"
            ],
            'debugging': [
                "What are common errors that occur in '{func_name}'?",
                "How would you debug this function?",
                "What would cause '{func_name}' to return None/error?"
            ],
            'optimization': [
                "How could '{func_name}' be optimized?",
                "What is the space complexity of '{func_name}'?",
                "Are there more efficient alternatives to '{func_name}'?"
            ]
        }
    
    def generate_questions(self, knowledge_points: Dict[str, Any], max_questions: int = 10) -> List[Dict[str, Any]]:
        """Generate questions based on document analysis (supports ANY file type)"""
        questions = []
        
        if 'error' in knowledge_points:
            return [{'type': 'error', 'message': knowledge_points['error']}]
        
        # Extract information from analysis
        functions = knowledge_points.get('knowledge_points', {}).get('functions', [])
        classes = knowledge_points.get('knowledge_points', {}).get('classes', [])
        algorithms = knowledge_points.get('knowledge_points', {}).get('algorithms', [])
        concepts = knowledge_points.get('knowledge_points', {}).get('concepts', [])
        
        # Determine if this is primarily code or other content
        has_code_structure = len(functions) > 0 or len(classes) > 0 or len(algorithms) > 0
        
        if has_code_structure:
            # Generate code-specific questions
            return self._generate_code_questions(functions, classes, algorithms, concepts, max_questions)
        else:
            # Generate general content questions
            return self._generate_content_questions(concepts, max_questions)
    
    def _generate_code_questions(self, functions: List[Dict], classes: List[Dict], algorithms: List[str], concepts: List[str], max_questions: int) -> List[Dict[str, Any]]:
        """Generate questions for code structure"""
        questions = []
        algorithm_options = ['iteration', 'recursion', 'divide and conquer', 'dynamic programming', 'greedy approach']
        
        # Function questions (60%)
        for func in functions[:int(max_questions * 0.6)]:
            question_type = random.choice(['definition', 'algorithm', 'debugging', 'optimization'])
            if question_type == 'definition':
                template = random.choice(self.question_templates['definition'])
                question = template.format(func_name=func['name'])
                answer = f"{func['name']} {func.get('docstring', 'performs a specific function')}"
            elif question_type == 'algorithm':
                template = random.choice(self.question_templates['algorithm'])
                question = template.format(func_name=func['name'])
                answer = f"Implements {random.choice(algorithm_options)} approach"
            elif question_type == 'debugging':
                template = random.choice(self.question_templates['debugging'])
                question = template.format(func_name=func['name'])
                answer = "Common errors include null pointers, invalid input, or timeout errors"
            elif question_type == 'optimization':
                template = random.choice(self.question_templates['optimization'])
                question = template.format(func_name=func['name'])
                answer = f"Could optimize by using {random.choice(['hash tables', 'memoization', 'better algorithms'])}"
            
            questions.append({
                'type': question_type,
                'question': question,
                'answer': answer,
                'context': func.get('docstring', ''),
                'difficulty': 'beginner' if func.get('complexity', 5) < 5 else 'intermediate'
            })
        
        # Class questions (20%)
        for cls in classes[:int(max_questions * 0.2)]:
            template = random.choice(self.question_templates['definition'])
            question = template.format(class_name=cls['name'])
            answer = f"{cls['name']} defines {len(cls.get('methods', []))} methods: {', '.join(cls.get('methods', [])[:3])}"
            
            questions.append({
                'type': 'definition',
                'question': question,
                'answer': answer,
                'context': cls.get('docstring', ''),
                'difficulty': 'beginner'
            })
        
        # Algorithm questions (15%)
        for algo in algorithms[:int(max_questions * 0.15)]:
            template = random.choice(self.question_templates['algorithm'])
            question = template.format(func_name=algo)
            answer = f"Uses {random.choice(algorithm_options)} approach"
            
            questions.append({
                'type': 'algorithm',
                'question': question,
                'answer': answer,
                'context': 'Algorithmic implementation',
                'difficulty': 'intermediate'
            })
        
        # Concept questions (5%)
        for concept in concepts[:int(max_questions * 0.05)]:
            template = random.choice(self.question_templates['concept'])
            question = template.format(concept=concept)
            answer = f"The concept '{concept}' refers to a {random.choice(['data structure', 'programming principle', 'algorithmic concept'])} used here"
            
            questions.append({
                'type': 'concept',
                'question': question,
                'answer': answer,
                'context': 'Key terminology',
                'difficulty': 'beginner'
            })
        
        return questions[:max_questions]
    
    def _generate_content_questions(self, concepts: List[str], max_questions: int) -> List[Dict[str, Any]]:
        """Generate questions for general content (text files, documentation)"""
        questions = []
        
        for concept in concepts[:max_questions]:
            question_types = ['definition', 'usage', 'example']
            question_type = random.choice(question_types)
            
            if question_type == 'definition':
                question = f"What does the concept '{concept}' mean in this context?"
                answer = f"The concept '{concept}' refers to a {random.choice(['technical term', 'idea', 'principle', 'method'])} used in this document"
            elif question_type == 'usage':
                question = f"How is the concept '{concept}' used in this content?"
                answer = f"The concept '{concept}' is used for {random.choice(['explaining concepts', 'providing examples', 'structuring information'])}"
            elif question_type == 'example':
                question = f"Can you provide an example of '{concept}' in this context?"
                answer = f"An example of '{concept}' would be: {random.choice(['practical implementation', 'theoretical application', 'illustrative scenario'])}"
            
            questions.append({
                'type': 'concept',
                'question': question,
                'answer': answer,
                'context': 'General content analysis',
                'difficulty': 'beginner'
            })
        
        return questions


class FlashcardManager:
    def __init__(self, storage_dir: str = "~/.brain"):
        from embedder import EmbeddingStorage
        self.storage = EmbeddingStorage(storage_dir)
        self.flashcards_file = storage_dir / "flashcards.parquet"
        self.learning_progress_file = storage_dir / "learning_progress.parquet"
    
    def _ensure_flashcards_exists(self):
        if not self.flashcards_file.exists():
            import pandas as pd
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
    
    def create_flashcards(self, file_path: str, questions: List[Dict[str, Any]]) -> List[str]:
        """Create flashcards from generated questions"""
        self._ensure_flashcards_exists()
        
        card_ids = []
        for question in questions:
            # Generate unique ID
            card_id = f"{file_path}_{question['type']}_{len(card_ids)}"
            card_ids.append(card_id)
            
            card_data = {
                'id': [card_id],
                'file_path': [file_path],
                'question': [question['question']],
                'answer': [question['answer']],
                'question_type': [question['type']],
                'difficulty': [question['difficulty']],
                'confidence': [0.0],  # Initial confidence
                'created_at': [datetime.now().isoformat()],
                'last_reviewed': [''],
                'review_count': [0],
                'next_review': [datetime.now().isoformat()]
            }
            
            # Save card to database
            new_row = pd.DataFrame(card_data)
            
            if self.flashcards_file.exists():
                existing_df = pd.read_parquet(self.flashcards_file)
                # Remove existing entry for same file and question type
                existing_mask = (existing_df['file_path'] == file_path) & (existing_df['question'] == question['question'])
                existing_df = existing_df[~existing_mask]
                updated_df = pd.concat([existing_df, new_row], ignore_index=True)
            else:
                updated_df = new_row
                
            updated_df.to_parquet(self.flashcards_file, engine='pyarrow')
        
        return card_ids
    
    def get_cards_for_review(self, file_path: Optional[str] = None, max_cards: int = 10) -> List[Dict[str, Any]]:
        """Get cards due for review using spaced repetition"""
        if not self.flashcards_file.exists():
            return []
        
        df = pd.read_parquet(self.flashcards_file)
        
        # Filter by file if specified
        if file_path:
            df = df[df['file_path'] == file_path]
        
        # Get cards due for review
        now = datetime.now()
        df['next_review'] = pd.to_datetime(df['next_review'])
        due_cards = df[df['next_review'] <= now]
        
        # Sort by priority (review count, then difficulty)
        due_cards = due_cards.sort_values(['review_count', 'difficulty'], ascending=[False, False])
        
        return due_cards.head(max_cards).to_dict('records')
    
    def update_card_review(self, card_id: str, confidence: int) -> bool:
        """Update card after review with user confidence"""
        if not self.flashcards_file.exists():
            return False
        
        df = pd.read_parquet(self.flashcards_file)
        card_mask = df['id'] == card_id
        
        if df[card_mask].empty:
            return False
        
        # Update card
        now = datetime.now()
        review_count = df.loc[card_mask, 'review_count'].iloc[0]
        
        # Calculate next review using spaced repetition
        if confidence >= 4:  # Easy
            next_review = now + timedelta(days=7)
        elif confidence >= 3:  # Good
            next_review = now + timedelta(days=3)
        elif confidence >= 2:  # Hard
            next_review = now + timedelta(days=1)
        else:  # Again
            next_review = now + timedelta(hours=8)
        
        # Update the card
        df.loc[card_mask, 'confidence'] = confidence
        df.loc[card_mask, 'last_reviewed'] = now.isoformat()
        df.loc[card_mask, 'review_count'] = review_count + 1
        df.loc[card_mask, 'next_review'] = next_review.isoformat()
        
        df.to_parquet(self.flashcards_file, engine='pyarrow')
        return True