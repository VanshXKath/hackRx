import asyncio
import time
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import psutil


from config import settings
from models import HackRxRequest, HackRxResponse, SystemHealth
from document_processor import AdvancedDocumentProcessor
from gemini_service import GeminiService
from cache_manager import AdvancedCacheManager
from vector_store import VectorStore


# Global instances
document_processor = None
gemini_service = None
cache_manager = None
vector_store = None
app_start_time = time.time()



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ultra-fast lifespan management for competition"""
    global document_processor, gemini_service, cache_manager, vector_store
    
    logger.info("🚀 Starting HackRx VECTOR-OPTIMIZED System...")
    
    # Initialize components
    document_processor = AdvancedDocumentProcessor()
    gemini_service = GeminiService()
    cache_manager = AdvancedCacheManager()
    vector_store = VectorStore()
    
    # Quick API test (no detailed logging)
    try:
        await gemini_service.test_api_connectivity()
    except:
        pass
    
    vector_store.load_index()
    logger.info("✅ Vector-optimized system ready")
    
    yield
    
    # Quick shutdown
    if document_processor:
        await document_processor.close()
    if cache_manager:
        await cache_manager.close()
    if vector_store:
        vector_store.save_index()



app = FastAPI(
    title="HackRx Vector-Optimized System",
    version="4.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


api_v1_router = APIRouter(prefix="/api/v1")



def is_complete_answer(answer: str, model_used: str) -> bool:
    """Fast answer validation optimized for competition"""
    if not answer or model_used == 'error':
        return False
    
    answer = answer.strip()
    
    # Quick checks
    if len(answer) < 15:
        return False
    
    # Check for incomplete sentences (ends mid-sentence)
    if answer.endswith((' for', ' of', ' the', ' and', ' in', ' is', ' are', ' with')):
        return False
    
    # Check for obvious errors
    error_terms = ['unable to generate', 'error:', 'http 429', 'quota exceeded']
    if any(term in answer.lower() for term in error_terms):
        return False
    
    return True



@api_v1_router.post("/hackrx/run", response_model=HackRxResponse)
async def run_hackrx(request: HackRxRequest, background_tasks: BackgroundTasks):
    """VECTOR-OPTIMIZED endpoint for HackRx competition"""
    start_time = time.time()
    
    try:
        document_url = request.documents
        questions = request.questions
        
        if not document_url or not questions:
            raise HTTPException(status_code=400, detail="Missing documents or questions")
        
        # Process document (optimized)
        processed_doc = await document_processor.process_document_complete(document_url)
        if not processed_doc.success:
            raise HTTPException(status_code=400, detail="Document processing failed")
        
        # CRITICAL FIX: Add document to vector store for semantic search
        vector_store_ready = False
        if vector_store.is_initialized:
            success = vector_store.add_document(processed_doc)
            if success:
                vector_store_ready = True
                logger.info("✅ Document added to vector store for semantic search")
            else:
                logger.warning("⚠️ Failed to add document to vector store, using fallback")
        
        # OPTIMIZED: Use batch processing with vector store
        try:
            # Use the new batch method for better efficiency
            batch_results = await gemini_service.generate_batch_answers(
                questions, 
                processed_doc, 
                vector_store if vector_store_ready else None
            )
            
            all_answers = []
            all_models_used = []
            
            for answer, model_used in batch_results:
                all_answers.append(answer)
                all_models_used.append(model_used)
                
        except Exception as batch_error:
            logger.error(f"❌ Batch processing failed: {batch_error}, falling back to individual processing")
            
            # Fallback to individual processing
            all_answers = []
            all_models_used = []
            
            # Process questions individually with vector store
            for question in questions:
                try:
                    answer, model_used = await gemini_service.generate_answer(
                        question, 
                        processed_doc, 
                        vector_store if vector_store_ready else None
                    )
                    all_answers.append(answer)
                    all_models_used.append(model_used)
                    
                    # Small delay to avoid rate limits
                    await asyncio.sleep(1)
                    
                except Exception as e:
                    logger.error(f"❌ Question processing failed: {e}")
                    all_answers.append("Unable to process this question due to system limitations.")
                    all_models_used.append('error')
        
        # Ensure all questions have answers
        while len(all_answers) < len(questions):
            all_answers.append("Information not available in the provided document.")
            all_models_used.append('fallback')
        
        processing_time = time.time() - start_time
        successful_answers = len([m for m in all_models_used if m not in ['error', 'fallback']])
        
        logger.info(f"🎉 VECTOR-OPTIMIZED: {processing_time:.2f}s, Success: {successful_answers}/{len(questions)}")
        logger.info(f"📊 Vector store used: {vector_store_ready}, Total vectors: {vector_store.get_stats()['total_vectors']}")
        
        return HackRxResponse(
            answers=all_answers[:len(questions)],  # Ensure exact count
            processing_time=processing_time,
            model_used='gemini',
            cache_hit=False,
            accuracy_score=None,
            answer_accuracies=None,
            quality_check={}
        )
        
    except Exception as e:
        logger.error(f"❌ Critical error: {e}")
        return HackRxResponse(
            answers=["System error occurred."] * len(request.questions),
            processing_time=time.time() - start_time,
            model_used="error",
            cache_hit=False,
            accuracy_score=None,
            answer_accuracies=None,
            quality_check={}
        )



app.include_router(api_v1_router)



# Minimal endpoints for speed
@app.get("/health")
async def health():
    return {"status": "healthy", "uptime": time.time() - app_start_time}


@app.get("/")
async def root():
    return {"message": "HackRx Vector-Optimized System", "version": "4.0.0"}



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, workers=1)
