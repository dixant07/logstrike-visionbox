"""
VisionBox Inference - llama.cpp Engine

llama.cpp inference engine for vision-language models.
Supports SmolVLM2 and other multimodal LLMs.
"""

import asyncio
import time
import base64
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import structlog

from .base import InferenceEngine, InferenceResult, ModelConfig, Precision

logger = structlog.get_logger(__name__)


class LlamaCppEngine(InferenceEngine):
    """
    llama.cpp inference engine for VLMs.
    
    Provides efficient CPU/GPU inference for quantized LLMs.
    Supports multimodal models like SmolVLM2.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        self._llm = None
        self._clip_model = None
        
        # Model config
        self._context_size = config.extra_config.get("context_window", 2048)
        self._max_tokens = config.extra_config.get("max_tokens", 256)
        self._temperature = config.extra_config.get("temperature", 0.7)
        self._top_p = config.extra_config.get("top_p", 0.9)
        self._gpu_layers = config.extra_config.get("n_gpu_layers", 35)
        
        # Multimodal config
        self._mmproj_path = config.extra_config.get("mmproj_path")
        self._image_size = config.extra_config.get("image_size", 384)
    
    async def load(self) -> bool:
        """Load llama.cpp model."""
        if self._loaded:
            return True
        
        try:
            from llama_cpp import Llama
            
            model_path = Path(self.config.model_path)
            
            if not model_path.exists():
                logger.warning(f"Model not found: {model_path}, using mock inference")
                self._loaded = True
                return True
            
            logger.info(f"Loading llama.cpp model from {model_path}")
            
            # Load LLM
            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=self._context_size,
                n_gpu_layers=self._gpu_layers,
                verbose=False,
            )
            
            self._loaded = True
            logger.info(
                "llama.cpp model loaded",
                model_id=self.config.model_id,
                context_size=self._context_size,
                gpu_layers=self._gpu_layers,
            )
            return True
            
        except ImportError:
            logger.warning("llama-cpp-python not available, using mock inference")
            self._loaded = True
            return True
        except Exception as e:
            logger.error(f"Failed to load llama.cpp model: {e}")
            return False
    
    async def unload(self) -> bool:
        """Unload llama.cpp model."""
        if not self._loaded:
            return True
        
        if self._llm:
            del self._llm
            self._llm = None
        
        self._loaded = False
        logger.info("llama.cpp model unloaded", model_id=self.config.model_id)
        return True
    
    async def infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """Run inference on inputs."""
        if not self._loaded:
            return InferenceResult(success=False, error="Engine not loaded")
        
        start_time = time.time()
        
        try:
            image = inputs.get("image")
            prompt = inputs.get("prompt", "Describe this image.")
            task = inputs.get("task", "custom")
            max_tokens = inputs.get("max_tokens", self._max_tokens)
            
            if self._llm is None:
                return await self._mock_infer(inputs)
            
            # Prepare messages
            messages = self._prepare_messages(image, prompt, task)
            
            # Generate response
            response = await asyncio.to_thread(
                self._generate, messages, max_tokens
            )
            
            return InferenceResult(
                success=True,
                text=response["text"],
                tokens_used=response["tokens_used"],
                latency_ms=(time.time() - start_time) * 1000,
            )
            
        except Exception as e:
            logger.error(f"llama.cpp inference error: {e}")
            return InferenceResult(
                success=False,
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )
    
    def _generate(self, messages: List[Dict], max_tokens: int) -> Dict[str, Any]:
        """Generate response synchronously."""
        response = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
        )
        
        text = response["choices"][0]["message"]["content"]
        tokens_used = response.get("usage", {}).get("total_tokens", 0)
        
        return {"text": text, "tokens_used": tokens_used}
    
    def _prepare_messages(
        self,
        image: Optional[np.ndarray],
        prompt: str,
        task: str,
    ) -> List[Dict]:
        """Prepare chat messages for VLM."""
        system_prompt = self._get_system_prompt(task)
        
        messages = [{"role": "system", "content": system_prompt}]
        
        # TODO: Add image encoding for multimodal
        if image is not None:
            image_b64 = self._encode_image(image)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": prompt},
                ]
            })
        else:
            messages.append({"role": "user", "content": prompt})
        
        return messages
    
    def _get_system_prompt(self, task: str) -> str:
        """Get task-specific system prompt."""
        prompts = {
            "ocr": "You are an OCR assistant. Extract and return all visible text from the image. Be precise and complete.",
            "sentiment": "You are a sentiment analyzer. Describe the emotional state and behavior of people in the image. Be specific about body language and facial expressions.",
            "behavior": "You are a behavior analyst. Describe what actions and activities are happening in the image. Focus on customer behavior patterns.",
            "description": "You are a visual assistant. Provide a detailed description of the image.",
            "custom": "You are a helpful visual assistant. Answer questions about images accurately and concisely.",
        }
        return prompts.get(task, prompts["custom"])
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode image to base64 for multimodal input."""
        import cv2
        
        # Resize if too large
        max_size = 1024
        h, w = image.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            image = cv2.resize(image, None, fx=scale, fy=scale)
        
        # Encode to JPEG
        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode("utf-8")
    
    async def _mock_infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """Mock inference for development."""
        await asyncio.sleep(0.1)
        
        task = inputs.get("task", "custom")
        prompt = inputs.get("prompt", "")
        
        mock_responses = {
            "ocr": "Price: $19.99\nProduct: Premium Coffee Blend\nSize: 12 oz",
            "sentiment": "The person appears relaxed and content, with a slight smile. Body language suggests positive engagement with the product.",
            "behavior": "Customer is examining a product on the shelf, reaching forward to pick it up. This indicates purchase intent.",
            "description": "A retail store scene with products on shelves and a customer browsing.",
            "custom": "This image shows a typical retail environment.",
        }
        
        return InferenceResult(
            success=True,
            text=mock_responses.get(task, mock_responses["custom"]),
            tokens_used=45,
            latency_ms=100.0,
        )
