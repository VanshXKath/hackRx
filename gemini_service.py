import google.generativeai as genai
import asyncio
import time
from typing import List, Dict, Optional, Tuple
from loguru import logger
import re
from config import settings
from models import ProcessedDocument, DocumentSection

class GeminiService:
    def __init__(self):
        try:
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.gemini_model = genai.GenerativeModel(settings.GEMINI_MODEL)
            logger.info(f"✅ Gemini configured and ready")
        except Exception as e:
            logger.error(f"❌ Gemini API configuration failed: {e}")
            raise
        
        self.gemini_semaphore = asyncio.Semaphore(3)  # Control concurrency
        self.last_request_time = 0
        self.model_stats = {'gemini': {'calls': 0, 'total_time': 0, 'errors': 0}}

    async def test_api_connectivity(self):
        try:
            await asyncio.get_event_loop().run_in_executor(
                None, 
                lambda: self.gemini_model.generate_content("Test", generation_config=genai.types.GenerationConfig(max_output_tokens=10))
            )
            return True
        except Exception:
            return False

    async def generate_answer(self, question: str, document: ProcessedDocument, vector_store=None) -> Tuple[str, str]:
        try:
            # Minimal rate limiting
            now = time.time()
            if now - self.last_request_time < 0.5:
                await asyncio.sleep(0.5 - (now - self.last_request_time))
            self.last_request_time = time.time()

            # Retrieve relevant context (token efficient, accurate)
            context = ""
            matched_clauses = []
            if vector_store and vector_store.is_initialized:
                context = vector_store.get_relevant_context(question, max_chars=5000)
                matched_clauses_raw = vector_store.search(question, k=3, threshold=0.01)
                for mc in matched_clauses_raw:
                    section = mc['section']
                    matched_clauses.append({
                        "section": getattr(section, 'section_id', ''),
                        "text": section.text[:300] + ("..." if len(section.text) > 300 else '')
                    })
            else:
                if document.sections:
                    context = "\n\n".join(sec.text for sec in document.sections[:5])
            # Prompt construction
            prompt = f"""You are a policy document expert. Answer the query only using the provided CONTEXT:

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Extract the EXACT answer based on the context above.
- If you find relevant info, be concise (1-2 sentences). Give conditions, numbers, and relevant clause numbers if possible.
- If there is no info in the context, respond: "Information about [topic] is not clearly specified in the document."
ANSWER:
"""
            async with self.gemini_semaphore:
                response = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.gemini_model.generate_content(
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=0.1,
                            max_output_tokens=150,
                            top_p=0.9,
                            candidate_count=1
                        )
                    )
                )
            answer = self._format_answer_for_competition(response.text.strip())
            self.model_stats['gemini']['calls'] += 1
            return answer, 'gemini'
        except Exception as e:
            logger.error(f"❌ Gemini failed: {e}")
            self.model_stats['gemini']['errors'] += 1
            return "Unable to process this question.", 'error'

    def _format_answer_for_competition(self, answer: str) -> str:
        # Remove unneeded prefixes, normalize output
        prefixes = ['ANSWER:', 'Answer:', 'Based on the document:', 'According to the policy:', 'Based on the context:']
        for prefix in prefixes:
            if answer.startswith(prefix):
                answer = answer[len(prefix):].strip()
        answer = re.sub(r'\*\*([^*]+)\*\*', r'\1', answer)  # Remove markdown bold
        answer = re.sub(r'\n+', ' ', answer)
        answer = re.sub(r'\s+', ' ', answer)
        if answer and not answer[-1] in '.!?':
            answer += '.'
        return answer.strip()

    async def generate_batch_answers(self, questions: List[str], document: ProcessedDocument, vector_store=None) -> List[Tuple[str, str]]:
        try:
            batch_size = 3
            all_results = []
            for i in range(0, len(questions), batch_size):
                batch_questions = questions[i:i + batch_size]
                if i > 0:
                    await asyncio.sleep(1.5)
                tasks = [
                    self.generate_answer(q, document, vector_store)
                    for q in batch_questions
                ]
                batch = await asyncio.gather(*tasks, return_exceptions=True)
                for result in batch:
                    if isinstance(result, Exception):
                        all_results.append(("Unable to process question.", "error"))
                    else:
                        all_results.append(result)
            return all_results
        except Exception as e:
            logger.error(f"❌ Batch processing failed: {e}")
            return [("Error processing questions.", "error")] * len(questions)

    def get_performance_stats(self) -> Dict:
        data = self.model_stats['gemini']
        if data['calls'] > 0:
            return {
                'gemini': {
                    'calls': data['calls'],
                    'error_rate': round(data['errors'] / data['calls'] * 100, 3)
                }
            }
        return {}
