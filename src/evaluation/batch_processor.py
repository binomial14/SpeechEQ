"""Batch processor for efficient model inference with batching support."""
import threading
import time
from typing import Dict, Any, List, Optional, Callable
from queue import Queue
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class BatchRequest:
    """Represents a single evaluation request to be batched."""
    request_id: str  # Unique ID for this request
    example_id: str  # Which example this belongs to
    run_idx: int  # Which run (0-2)
    sentence_num: int  # 4 or 6
    prompt: str
    audio_paths: List[str]
    high_eq_option: str
    callback: Optional[Callable] = None  # Callback when result is ready
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    event: Optional[threading.Event] = None  # Event to signal completion
    use_s6_shortened: bool = False  # For multiturn-factor: S6 with shortened context only (S5 + options)
    use_s6_multiturn_factor: bool = False  # For multiturn-factor: S6 with full context (S1-S5 + options, 7 audios)


class BatchProcessor:
    """Manages batching of evaluation requests for efficient model inference.
    
    Collects multiple requests and processes them in batches using worker threads.
    This enables true batching where multiple examples are processed together
    in a single model forward pass.
    """
    
    def __init__(self, audio_model, batch_size: int = 5, num_workers: int = 3, 
                 batch_timeout: float = 0.5):
        """Initialize batch processor.
        
        Args:
            audio_model: Audio model instance (QwenAudioProvider)
            batch_size: Number of examples to batch together
            num_workers: Number of worker threads for processing batches
            batch_timeout: Max time to wait before processing a partial batch (seconds)
        """
        self.audio_model = audio_model
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.batch_timeout = batch_timeout
        
        # Request queue - workers pull from here
        self.request_queue = Queue()
        
        # Track pending requests
        self.pending_requests: Dict[str, BatchRequest] = {}
        self.pending_lock = threading.Lock()
        
        # Worker threads
        self.workers: List[threading.Thread] = []
        self.running = False
        
        # Statistics
        self.stats = {
            'total_batches': 0,
            'total_requests': 0,
            'batched_requests': 0
        }
    
    def start(self):
        """Start worker threads."""
        if self.running:
            return
        
        self.running = True
        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"BatchWorker-{i}",
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
    
    def stop(self):
        """Stop worker threads and process remaining requests."""
        self.running = False
        
        # Wait for all workers to finish
        for worker in self.workers:
            worker.join(timeout=5.0)
        
        # Process any remaining requests
        self._process_remaining_requests()
    
    def submit_request(self, request: BatchRequest) -> BatchRequest:
        """Submit a request for batched processing.
        
        Args:
            request: BatchRequest to process
            
        Returns:
            The same request (results will be set when processing completes)
        """
        # Create event for synchronization
        request.event = threading.Event()
        
        with self.pending_lock:
            self.pending_requests[request.request_id] = request
            self.stats['total_requests'] += 1
        
        # Add to queue
        self.request_queue.put(request)
        
        return request
    
    def wait_for_result(self, request: BatchRequest, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Wait for a request to complete and return result.
        
        Args:
            request: BatchRequest to wait for
            timeout: Maximum time to wait (None = wait indefinitely)
            
        Returns:
            Result dictionary
        """
        if request.event:
            request.event.wait(timeout=timeout)
        
        if request.error:
            raise RuntimeError(f"Request failed: {request.error}")
        
        return request.result or {}
    
    def _worker_loop(self):
        """Main loop for worker thread - collects and processes batches."""
        batch_collector = []
        last_batch_time = time.time()
        
        while self.running:
            try:
                # Try to get a request (with timeout to check for partial batches)
                try:
                    request = self.request_queue.get(timeout=self.batch_timeout)
                    batch_collector.append(request)
                except:
                    # Timeout - check if we have a partial batch to process
                    if batch_collector:
                        self._process_batch(batch_collector)
                        batch_collector = []
                        last_batch_time = time.time()
                    continue
                
                # Check if we should process the batch
                should_process = (
                    len(batch_collector) >= self.batch_size or
                    (time.time() - last_batch_time) >= self.batch_timeout
                )
                
                if should_process:
                    self._process_batch(batch_collector)
                    batch_collector = []
                    last_batch_time = time.time()
                    
            except Exception as e:
                print(f"⚠ Error in batch worker: {e}")
                # Mark all requests in current batch as failed
                for req in batch_collector:
                    req.error = str(e)
                    if req.event:
                        req.event.set()
                batch_collector = []
    
    def _process_batch(self, requests: List[BatchRequest]):
        """Process a batch of requests together.
        
        Args:
            requests: List of BatchRequest objects to process
        """
        if not requests:
            return
        
        self.stats['total_batches'] += 1
        self.stats['batched_requests'] += len(requests)
        
        try:
            # Check if audio model supports batched inference
            if hasattr(self.audio_model, 'evaluate_audio_choice_batch'):
                # Use batched method
                results = self.audio_model.evaluate_audio_choice_batch(requests)
            else:
                # Fall back to sequential processing (but still grouped)
                results = self._process_batch_sequential(requests)
            
            # Map results back to requests
            for i, request in enumerate(requests):
                if i < len(results):
                    request.result = results[i]
                else:
                    request.error = "Result not returned for this request"
                
                # Signal completion
                if request.event:
                    request.event.set()
                
                # Remove from pending
                with self.pending_lock:
                    self.pending_requests.pop(request.request_id, None)
                    
        except Exception as e:
            # Mark all requests as failed
            for request in requests:
                request.error = str(e)
                if request.event:
                    request.event.set()
            
            with self.pending_lock:
                for request in requests:
                    self.pending_requests.pop(request.request_id, None)
    
    def _process_batch_sequential(self, requests: List[BatchRequest]) -> List[Dict[str, Any]]:
        """Process requests sequentially (fallback when batching not supported).
        
        Args:
            requests: List of BatchRequest objects
            
        Returns:
            List of result dictionaries
        """
        results = []
        for request in requests:
            try:
                if hasattr(self.audio_model, 'evaluate_audio_choice'):
                    result = self.audio_model.evaluate_audio_choice(
                        request.prompt,
                        request.audio_paths
                    )
                    results.append(result)
                else:
                    results.append({"error": "Audio model does not support evaluation"})
            except Exception as e:
                results.append({"error": str(e)})
        
        return results
    
    def _process_remaining_requests(self):
        """Process any remaining requests in the queue."""
        remaining = []
        while not self.request_queue.empty():
            try:
                request = self.request_queue.get_nowait()
                remaining.append(request)
            except:
                break
        
        if remaining:
            self._process_batch(remaining)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return self.stats.copy()

