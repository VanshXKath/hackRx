import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import pickle
import os
from pathlib import Path
from loguru import logger
from config import settings
from models import ProcessedDocument, DocumentSection


class VectorStore:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.model = None
        self.index = None
        self.documents = []
        self.dimension = None
        self.is_initialized = False

        # Cache directory for embeddings
        self.cache_dir = Path(settings.CACHE_DIR) / "embeddings"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._initialize_model()

    def _initialize_model(self):
        """Initialize the embedding model"""
        try:
            self.model = SentenceTransformer(self.model_name)
            self.model.eval()  # Set to evaluation mode for inference
            self.dimension = self.model.get_sentence_embedding_dimension()

            # Initialize FAISS index with inner product metric for cosine similarity
            self.index = faiss.IndexFlatIP(self.dimension)

            logger.info(f"✓ Vector store initialized with {self.model_name} (dim: {self.dimension})")
            self.is_initialized = True
        except Exception as e:
            logger.error(f"❌ Failed to initialize vector store: {e}")
            self.is_initialized = False

    def _get_embedding_cache_path(self, text_hash: str) -> Path:
        """Get cache path for embedding"""
        return self.cache_dir / f"{text_hash}.pkl"

    def _get_text_hash(self, text: str) -> str:
        """Generate hash for text to use in caching"""
        import hashlib
        return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]

    def _get_or_create_embeddings_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Batch embedding function with caching — loads embeddings from cache if available,
        else computes embeddings in batch, then caches them.
        """
        embeddings = [None] * len(texts)
        uncached_texts = []
        uncached_indices = []

        # Attempt to load from cache
        for i, text in enumerate(texts):
            text_hash = self._get_text_hash(text)
            cache_path = self._get_embedding_cache_path(text_hash)
            if cache_path.exists():
                try:
                    with open(cache_path, 'rb') as f:
                        emb = pickle.load(f)
                    embeddings[i] = emb
                    logger.debug(f"Loaded embedding from cache: {text_hash}")
                except Exception as e:
                    logger.warning(f"Failed to load cached embedding for {text_hash}: {e}")
                    uncached_texts.append(text)
                    uncached_indices.append(i)
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        # Compute embeddings for uncached texts in batch
        if uncached_texts:
            try:
                batch_embs = self.model.encode(uncached_texts, convert_to_tensor=False)
                for idx, emb in zip(uncached_indices, batch_embs):
                    embeddings[idx] = emb
                    # Cache embedding
                    text_hash = self._get_text_hash(texts[idx])
                    cache_path = self._get_embedding_cache_path(text_hash)
                    try:
                        with open(cache_path, 'wb') as f:
                            pickle.dump(emb, f)
                        logger.debug(f"Cached embedding: {text_hash}")
                    except Exception as e:
                        logger.warning(f"Failed to cache embedding: {e}")
            except Exception as e:
                logger.error(f"Batch embedding failed: {e}")
                # Fallback: individual embeddings, best effort
                for idx in uncached_indices:
                    try:
                        emb = self.model.encode([texts[idx]], convert_to_tensor=False)[0]
                        embeddings[idx] = emb
                    except Exception as inner_e:
                        logger.error(f"Embedding failed for text idx {idx}: {inner_e}")
                        embeddings[idx] = None

        # Filter out None embeddings if any
        return embeddings

    def add_document(self, document: ProcessedDocument) -> bool:
        """Add processed document sections to the vector store with embeddings"""
        if not self.is_initialized:
            logger.error("Vector store is not initialized")
            return False

        if not document.success or not document.sections:
            logger.warning("Invalid document or no sections to add")
            return False

        try:
            valid_sections = [sec for sec in document.sections if len(sec.text.strip()) >= 50]
            if not valid_sections:
                logger.warning("No sections meet minimum length requirement for embeddings")
                return False

            section_texts = [sec.text for sec in valid_sections]
            embeddings = self._get_or_create_embeddings_batch(section_texts)

            # Filter out None embeddings
            filtered = [(emb, sec) for emb, sec in zip(embeddings, valid_sections) if emb is not None]
            if not filtered:
                logger.warning("All embeddings failed for document sections")
                return False

            embeddings_np, valid_secs = zip(*filtered)
            embeddings_np = np.array(embeddings_np).astype('float32')
            faiss.normalize_L2(embeddings_np)  # Normalize for cosine similarity

            self.index.add(embeddings_np)

            start_idx = len(self.documents)
            for i, sec in enumerate(valid_secs):
                self.documents.append({
                    'document_url': document.url,
                    'document_hash': document.doc_hash,
                    'section': sec,
                    'embedding_index': start_idx + i
                })

            logger.info(f"✓ Added {len(embeddings_np)} sections to vector store")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to add document to vector store: {e}")
            return False

    def search(self, query: str, k: int = 5, threshold: float = 0.01) -> List[Dict]:
        """
        Perform semantic search returning matched document sections,
        filtering by similarity threshold (low threshold for high recall).
        """
        if not self.is_initialized or self.index.ntotal == 0:
            logger.warning("Vector store not ready for search")
            return []

        try:
            query_embedding = self._get_or_create_embeddings_batch([query])[0]
            if query_embedding is None:
                logger.warning("Failed to embed search query")
                return []

            query_embedding = np.array([query_embedding]).astype('float32')
            faiss.normalize_L2(query_embedding)

            # Retrieve more results initially to allow filtering
            search_k = min(k * 4, self.index.ntotal)
            scores, indices = self.index.search(query_embedding, search_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.documents) and score > threshold:
                    doc_sec = self.documents[idx]
                    results.append({
                        'section': doc_sec['section'],
                        'document_url': doc_sec['document_url'],
                        'document_hash': doc_sec['document_hash'],
                        'similarity_score': float(score),
                        'index': int(idx)
                    })

            results.sort(key=lambda x: x['similarity_score'], reverse=True)
            return results[:k]

        except Exception as e:
            logger.error(f"❌ Vector search failed: {e}")
            return []

    def enhanced_search(self, query: str, k: int = 10, threshold: float = 0.005) -> List[Dict]:
        """
        Perform enhanced search with aggressive expanded queries for maximum recall.
        Returns deduplicated and top-scored results.
        """
        if not self.is_initialized or self.index.ntotal == 0:
            logger.warning("Vector store not ready for enhanced search")
            return []

        try:
            expanded_queries = self._generate_expanded_queries(query)
            all_results = []
            seen_indices = set()

            for q in expanded_queries:
                query_embedding = self._get_or_create_embeddings_batch([q])[0]
                if query_embedding is None:
                    continue
                query_embedding = np.array([query_embedding]).astype('float32')
                faiss.normalize_L2(query_embedding)

                search_k = min(k * 3, self.index.ntotal)
                scores, indices = self.index.search(query_embedding, search_k)

                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(self.documents) and score > threshold and idx not in seen_indices:
                        doc_sec = self.documents[idx]
                        all_results.append({
                            'section': doc_sec['section'],
                            'document_url': doc_sec['document_url'],
                            'document_hash': doc_sec['document_hash'],
                            'similarity_score': float(score),
                            'index': int(idx),
                            'search_query': q
                        })
                        seen_indices.add(idx)

            all_results.sort(key=lambda x: x['similarity_score'], reverse=True)
            return all_results[:k]

        except Exception as e:
            logger.error(f"❌ Enhanced vector search failed: {e}")
            return []

    def _generate_expanded_queries(self, original_query: str) -> List[str]:
        """
        Generate expanded queries based on domain-specific heuristics
        and simple heuristics to improve search coverage.
        """
        queries = [original_query]
        lower_q = original_query.lower()

        expansions = {
            'grace period': ['grace period premium payment', '30 days grace', 'payment due date', 'renewal grace period'],
            'waiting period': ['waiting period cataract surgery', '2 years cataract', 'specific surgery waiting'],
            'organ donor': ['organ donor hospitalization', 'organ harvesting', 'transplantation act'],
            'no claim discount': ['NCD', '5% discount', 'renewal discount', 'claim free bonus'],
            'health check': ['preventive health check', 'health checkup', 'medical screening'],
            'hospital': ['hospital definition', 'inpatient care', 'qualified nursing staff', 'operation theatre'],
            'ayush': ['ayurveda', 'homeopathy', 'unani', 'siddha', 'alternative medicine'],
            'sub-limits': ['room rent capped', 'ICU charges capped', 'plan A limits', 'daily room rent limit'],
            'maternity': ['maternity coverage', 'pregnancy delivery', 'lawful termination']
        }

        for key, exps in expansions.items():
            if key in lower_q:
                queries.extend(exps)

        # Additional generic query variations
        if 'cover' in lower_q:
            queries.extend([lower_q.replace('cover', alt) for alt in ('include', 'provide', 'benefit')])
        if 'what is' in lower_q:
            queries.append(lower_q.replace('what is the', '').strip())
        if 'does this policy' in lower_q:
            queries.append(lower_q.replace('does this policy', '').strip())

        # Add important unique words from query
        stop_words = {'what', 'is', 'the', 'does', 'this', 'policy', 'cover', 'are', 'there', 'any'}
        words = [w for w in lower_q.replace('?', '').split() if w not in stop_words and len(w) > 3]
        queries.extend(words)

        # Deduplicate and limit to max 8 queries
        unique_queries = []
        for q in queries:
            q_clean = q.strip()
            if q_clean and q_clean not in unique_queries:
                unique_queries.append(q_clean)
            if len(unique_queries) >= 8:
                break

        logger.info(f"🔍 Expanded to {len(unique_queries)} search queries for: '{original_query}'")
        return unique_queries

    def get_relevant_context(self, query: str, max_chars: int = 10000) -> str:
        """
        Returns concatenated relevant context text with scores and query info
        using enhanced search to maximize retrieval quality.
        """
        results = self.enhanced_search(query, k=15, threshold=0.005)

        if not results:
            logger.warning("No enhanced search results, trying fallback search")
            results = self.search(query, k=20, threshold=0.003)

            if not results:
                logger.warning("Fallback search yielded no results, attempting keyword fallback")
                keywords = self._extract_key_terms(query)
                all_keyword_results = []
                for kw in keywords:
                    all_keyword_results.extend(self.search(kw, k=5, threshold=0.002))

                # Deduplicate
                seen = set()
                unique_kw_results = []
                for r in all_keyword_results:
                    if r['index'] not in seen:
                        unique_kw_results.append(r)
                        seen.add(r['index'])
                results = unique_kw_results

        if not results:
            logger.error("❌ No context sections found for query")
            return ""

        context_parts = []
        total_chars = 0

        for r in results:
            section_text = r['section'].text
            score = r['similarity_score']
            query_used = r.get('search_query', 'original')

            if total_chars + len(section_text) <= max_chars:
                context_parts.append(f"[Score: {score:.4f}, Query: '{query_used}']\n{section_text}")
                total_chars += len(section_text)
            else:
                remaining = max_chars - total_chars
                if remaining > 300:
                    context_parts.append(f"[Score: {score:.4f}]\n{section_text[:remaining]}...")
                break

        logger.info(f"✅ Built context with {len(context_parts)} sections, ~{total_chars} chars")
        return "\n\n".join(context_parts)

    def find_additional_context(self, question: str, partial_answer: str) -> str:
        """Search additional context aggressively for fallback and answer refinement"""
        try:
            key_terms = self._extract_key_terms(question)
            additional_results = []
            for term in key_terms:
                additional_results.extend(self.search(term, k=5, threshold=0.002))

            seen = set()
            unique_results = []
            for r in additional_results:
                if r['index'] not in seen:
                    unique_results.append(r)
                    seen.add(r['index'])

            parts = [f"[Additional - Score: {r['similarity_score']:.4f}]\n{r['section'].text}" for r in unique_results[:8]]
            return "\n\n".join(parts)
        except Exception as e:
            logger.error(f"Error finding additional context: {e}")
            return ""

    def _extract_key_terms(self, query: str) -> List[str]:
        """Extract key terms for enhanced searching"""
        mapping = {
            'ayush': ['ayurveda', 'yoga', 'naturopathy', 'unani', 'siddha', 'homeopathy'],
            'sub-limits': ['room rent', 'icu charges', 'limits', 'capped', 'plan a'],
            'grace period': ['grace', 'premium payment', 'due date', 'thirty'],
            'waiting period': ['waiting', 'coverage', 'months', 'cataract'],
            'maternity': ['maternity', 'pregnancy', 'delivery', 'termination'],
            'ncd': ['no claim discount', 'discount', 'renewal', 'claim free'],
            'organ donor': ['organ', 'donor', 'transplantation', 'harvesting'],
            'hospital': ['hospital', 'institution', 'inpatient', 'nursing'],
            'health check': ['health', 'checkup', 'preventive', 'screening']
        }

        lower_q = query.lower()
        keys_found = []
        for key in mapping:
            if key in lower_q:
                keys_found.extend(mapping[key])

        # Extract important words excluding stopwords
        stopwords = {'what', 'is', 'the', 'does', 'this', 'policy', 'cover', 'are', 'there', 'any', 'under', 'for', 'and'}
        words = [w for w in lower_q.replace('?', '').split() if w not in stopwords and len(w) > 3]

        combined = list(set(keys_found + words))
        return combined

    def save_index(self, filepath: str = None) -> bool:
        """Save FAISS index and documents metadata to disk"""
        if not self.is_initialized or self.index.ntotal == 0:
            return False
        try:
            filepath = filepath or str(self.cache_dir / "faiss_index.bin")
            faiss.write_index(self.index, filepath)

            metadata_path = str(self.cache_dir / "documents_metadata.pkl")
            with open(metadata_path, 'wb') as f:
                pickle.dump(self.documents, f)

            logger.info(f"✓ Saved vector index with {self.index.ntotal} vectors")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to save index: {e}")
            return False

    def load_index(self, filepath: str = None) -> bool:
        """Load FAISS index and documents metadata from disk"""
        if not self.is_initialized:
            return False
        try:
            filepath = filepath or str(self.cache_dir / "faiss_index.bin")
            metadata_path = str(self.cache_dir / "documents_metadata.pkl")

            if not os.path.exists(filepath) or not os.path.exists(metadata_path):
                logger.info("No saved index files found")
                return False

            self.index = faiss.read_index(filepath)
            with open(metadata_path, 'rb') as f:
                self.documents = pickle.load(f)

            logger.info(f"✓ Loaded vector index with {self.index.ntotal} vectors")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to load index: {e}")
            return False

    def clear(self):
        """Clear index and document metadata"""
        if self.is_initialized:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []
            logger.info("✓ Cleared vector store")

    def get_stats(self) -> Dict:
        """Return vector store stats useful for monitoring"""
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'total_documents': len(set(doc['document_hash'] for doc in self.documents)),
            'total_sections': len(self.documents),
            'embedding_dimension': self.dimension,
            'model_name': self.model_name,
            'initialized': self.is_initialized
        }
