"""Batch generation for multiple EQ subscales with progress tracking."""
import json
import threading
import uuid
from typing import Dict, List, Any, Optional, Tuple, Set
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from src.data_generation.e2e_generator import SpeechEQGenerator
from src.models.tts_providers import OpenAITTSProvider, Qwen3TTSProvider, TTSFactory
from src.utils.helpers import save_json, scan_examples_for_subscale


class BatchGenerator:
    """Batch generator for producing multiple examples across all EQ-i 2.0 subscales."""
    
    def __init__(self, llm_provider: str = "openai", tts_provider: str = "openai",
                 audio_model_provider: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None):
        """Initialize batch generator."""
        self.llm_provider = llm_provider
        self.tts_provider = tts_provider
        self.audio_model_provider = audio_model_provider
        self.generator = SpeechEQGenerator(
            llm_provider=llm_provider,
            tts_provider=tts_provider,
            audio_model_provider=audio_model_provider,
            config=config
        )
        self.config = config or {}
        
        # Load EQ subscales from config
        self.eq_subscales = self._load_eq_subscales()
        
        # Create shared TTS provider for local models (to enable parallel workers)
        self.shared_tts_provider = None
        if self._is_local_tts_provider(self.tts_provider):
            print(f"Creating shared TTS provider instance for '{self.tts_provider}' to enable parallel workers...")
            tts_config = config.get("tts", {}).get("providers", {}).get(self.tts_provider, {}) if config else {}
            # Reuse voice tracker from the generator's TTS instance if available
            if hasattr(self.generator, 'tts') and hasattr(self.generator.tts, '_shared_voice_tracker'):
                if self.generator.tts._shared_voice_tracker:
                    tts_config["shared_voice_tracker"] = self.generator.tts._shared_voice_tracker
            self.shared_tts_provider = TTSFactory.create(self.tts_provider, tts_config)
            print(f"✓ Shared TTS provider created successfully")
    
    def _is_local_tts_provider(self, tts_provider: str) -> bool:
        """Check if the TTS provider is a local model that requires GPU resources.
        
        Local models like Qwen3-TTS cannot be safely parallelized because:
        1. Each worker would try to load the model into GPU memory
        2. Multiple threads accessing CUDA simultaneously causes conflicts
        3. GPU memory is limited and cannot hold multiple model instances
        
        Returns:
            True if the provider is a local model, False otherwise
        """
        local_providers = ["qwen3", "qwen3-tts", "local"]
        return tts_provider.lower() in local_providers
    
    def _load_eq_subscales(self) -> List[Dict[str, Any]]:
        """Load all EQ-i 2.0 subscales from config."""
        eq_scales_config = self.config.get("eq_scales", [])
        subscales = []
        
        for scale in eq_scales_config:
            scale_name = scale.get("name", "")
            subscale_list = scale.get("subscales", [])
            for subscale in subscale_list:
                subscales.append({
                    "main_scale": scale_name,
                    "subscale": subscale.get("name", ""),
                    "description": subscale.get("description", ""),
                    "full_name": f"{scale_name} - {subscale.get('name', '')}"
                })
        
        return subscales
    
    def _create_example_info(self, dataset: Dict[str, Any], example_number: int) -> Dict[str, Any]:
        """Create example info dictionary from dataset metadata."""
        return {
            "example_number": example_number,
            "output_path": dataset["generation_metadata"]["output_path"],
            "scenario_title": dataset["scenario"].get("title", "N/A"),
            "timestamp": dataset["generation_metadata"]["timestamp"]
        }
    
    def _process_future_result(self, future, stats_lock, subscale_stats, stats, 
                              successful_count, examples_per_subscale, pbar) -> int:
        """Process a single future result and update statistics.
        
        Returns:
            Updated successful_count
        """
        with stats_lock:
            subscale_stats["generated"] += 1
            stats["total_generated"] += 1
        
        success, dataset, error = future.result()
        
        if success and dataset:
            with stats_lock:
                new_count = successful_count + 1
                subscale_stats["successful"] += 1
                stats["total_successful"] += 1
                
                # Save example info (include all completed examples)
                example_info = self._create_example_info(dataset, new_count)
                subscale_stats["examples"].append(example_info)
                
                # Only update progress bar if we haven't exceeded target
                if new_count <= examples_per_subscale:
                    pbar.update(1)
                
                return new_count
        else:
            with stats_lock:
                subscale_stats["failed"] += 1
                stats["total_failed"] += 1
            return successful_count
    
    def _update_by_main_scale_stats(self, stats: Dict[str, Any], subscales_data: Dict[str, Dict[str, Any]]):
        """Update by_main_scale statistics from subscales data."""
        stats["by_main_scale"] = {}
        for full_name, subscale_data in subscales_data.items():
            main_scale = subscale_data.get("main_scale", "")
            if main_scale not in stats["by_main_scale"]:
                stats["by_main_scale"][main_scale] = {
                    "subscales": 0,
                    "total_examples": 0,
                    "successful": 0,
                    "failed": 0
                }
            stats["by_main_scale"][main_scale]["subscales"] += 1
            stats["by_main_scale"][main_scale]["total_examples"] += subscale_data.get("generated", 0)
            stats["by_main_scale"][main_scale]["successful"] += subscale_data.get("successful", 0)
            stats["by_main_scale"][main_scale]["failed"] += subscale_data.get("failed", 0)
    
    def _update_statistics_from_directories(self, stats: Dict[str, Any], 
                                           output_base_path: Path, 
                                           batch_dir: Path) -> Dict[str, Any]:
        """Update batch statistics by scanning actual directories to find all generated examples.
        
        This ensures the statistics reflect all examples that were actually generated,
        not just the ones tracked during generation (which may have race conditions).
        """
        batch_id = stats.get("batch_id", "")
        batch_date = batch_id[:8] if len(batch_id) >= 8 else ""  # YYYYMMDD
        
        # Scan for actual examples in each subscale
        updated_subscales = {}
        total_actual = 0
        total_successful_actual = 0
        
        for full_name, subscale_data in stats.get("subscales", {}).items():
            # Get subscale info
            subscale_name = subscale_data.get("subscale", "")
            main_scale_name = subscale_data.get("main_scale", "")
            
            # Use shared utility function to scan examples
            actual_examples = scan_examples_for_subscale(
                subscale_name=subscale_name,
                main_scale_name=main_scale_name,
                eq_scale_full_name=full_name,
                data_dir=output_base_path,
                batch_date=batch_date
            )
            
            # Update subscale data with actual counts
            actual_count = len(actual_examples)
            updated_subscales[full_name] = {
                "subscale": subscale_data.get("subscale", ""),
                "main_scale": subscale_data.get("main_scale", ""),
                "target_count": subscale_data.get("target_count", 0),
                "generated": actual_count,  # Use actual count
                "successful": actual_count,  # Assume all found examples are successful
                "failed": 0,
                "examples": actual_examples  # List ALL examples found
            }
            
            total_actual += actual_count
            total_successful_actual += actual_count
        
        # Update batch stats with actual counts
        stats["subscales"] = updated_subscales
        stats["total_generated"] = total_actual
        stats["total_successful"] = total_successful_actual
        stats["total_failed"] = stats.get("total_failed", 0)
        if total_actual > 0:
            stats["success_rate"] = (total_successful_actual / total_actual) * 100
        else:
            stats["success_rate"] = 0
        
        # Update by_main_scale stats using helper method
        self._update_by_main_scale_stats(stats, updated_subscales)
        
        return stats
    
    def _generate_single_example_worker(self, subscale_info: Dict[str, Any], 
                                       example_num: int, output_base_dir: str,
                                       max_retries: int, llm_provider: str,
                                       tts_provider: str, audio_model_provider: Optional[str],
                                       shared_voice_tracker: Optional[Dict[str, Any]] = None,
                                       shared_duplicate_hashes: Optional[Set[str]] = None,
                                       duplicate_lock: Optional[threading.Lock] = None,
                                       id_counter: Optional[Dict[str, Any]] = None) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """Worker function to generate a single example. Thread-safe.
        
        Returns:
            (success: bool, dataset: Optional[Dict], error: Optional[str])
        """
        try:
            # Create a new generator instance for this worker (thread-safe)
            # Use shared TTS provider if available (for local models in parallel workers)
            shared_tts = None
            if hasattr(self, 'shared_tts_provider') and self.shared_tts_provider is not None:
                shared_tts = self.shared_tts_provider
            
            worker_generator = SpeechEQGenerator(
                llm_provider=llm_provider,
                tts_provider=tts_provider,
                audio_model_provider=audio_model_provider,
                config=self.config,
                shared_voice_tracker=shared_voice_tracker,
                shared_duplicate_hashes=shared_duplicate_hashes,
                duplicate_lock=duplicate_lock,
                id_counter=id_counter,
                shared_tts_provider=shared_tts
            )
            
            full_name = subscale_info["full_name"]
            dataset = worker_generator.generate_complete_dataset(
                eq_scale=full_name,
                scenario_type=None,
                output_dir=str(output_base_dir),
                max_retries=max_retries
            )
            
            if dataset:
                return True, dataset, None
            else:
                return False, None, "Generation failed after retries"
        except Exception as e:
            return False, None, str(e)
    
    def generate_batch(self, examples_per_subscale: int = 60,
                      output_base_dir: str = "./data/batch_generated",
                      max_retries_per_example: int = 3,
                      num_workers: int = 8) -> Dict[str, Any]:
        """Generate batch of examples across all subscales."""
        output_base_path = Path(output_base_dir)
        output_base_path.mkdir(parents=True, exist_ok=True)
        
        # Check if using local TTS provider
        # With shared TTS provider, we can use parallel workers safely
        if self._is_local_tts_provider(self.tts_provider):
            if self.shared_tts_provider is None:
                if num_workers > 1:
                    print(f"\n⚠️  WARNING: Using local TTS provider '{self.tts_provider}' without shared instance")
                    print(f"   Limiting workers from {num_workers} to 1 to avoid GPU conflicts")
                    num_workers = 1
            else:
                print(f"\nℹ️  Using shared TTS provider for '{self.tts_provider}' - parallel workers enabled")
        
        # Create batch directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_dir = output_base_path / f"batch_{timestamp}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"BATCH GENERATION STARTED")
        print(f"{'='*70}")
        print(f"Total Subscales: {len(self.eq_subscales)}")
        print(f"Target Examples per Subscale: {examples_per_subscale}")
        print(f"Total Target Examples: {len(self.eq_subscales) * examples_per_subscale}")
        print(f"Parallel Workers: {num_workers}")
        if self._is_local_tts_provider(self.tts_provider):
            print(f"TTS Provider: {self.tts_provider} (local model - sequential processing)")
        else:
            print(f"TTS Provider: {self.tts_provider} (API-based - parallel processing)")
        print(f"Output Directory: {batch_dir}")
        print(f"{'='*70}\n")
        
        # Statistics tracking
        stats = {
            "batch_id": timestamp,
            "start_time": datetime.now().isoformat(),
            "subscales": {},
            "total_generated": 0,
            "total_successful": 0,
            "total_failed": 0,
            "by_main_scale": {}
        }
        
        # Generate for each subscale
        for subscale_info in tqdm(self.eq_subscales, desc="Processing subscales"):
            main_scale = subscale_info["main_scale"]
            subscale_name = subscale_info["subscale"]
            full_name = subscale_info["full_name"]
            
            print(f"\n{'='*70}")
            print(f"Processing: {full_name}")
            print(f"{'='*70}")
            
            # Initialize subscale stats
            subscale_stats = {
                "subscale": subscale_name,
                "main_scale": main_scale,
                "target_count": examples_per_subscale,
                "generated": 0,
                "successful": 0,
                "failed": 0,
                "examples": []
            }
            
            # Generate examples for this subscale using parallel workers
            successful_count = 0
            attempt_count = 0
            max_attempts = examples_per_subscale * max_retries_per_example
            
            # Thread-safe locks for stats updates
            stats_lock = threading.Lock()
            
            # Shared state for thread-safe operations
            # 1. Shared voice usage tracker (for voice diversity)
            # Use voice constants from TTS provider to ensure consistency
            all_voices = OpenAITTSProvider.ALL_VOICES
            shared_voice_tracker = {
                "voice_usage_count": {v: 0 for v in all_voices},
                "lock": threading.Lock()
            }
            
            # 2. Shared duplicate detection (for scenario/conversation uniqueness)
            shared_duplicate_hashes: Set[str] = set()
            duplicate_lock = threading.Lock()
            
            # 3. ID counter for unique dataset IDs
            id_counter = {
                "lock": threading.Lock(),
                "value": 0
            }
            
            # Create progress bar
            pbar = tqdm(total=examples_per_subscale, desc=f"  {subscale_name}", leave=False)
            
            # Use ThreadPoolExecutor for parallel generation
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                # Submit all generation tasks
                future_to_attempt = {}
                
                while successful_count < examples_per_subscale and attempt_count < max_attempts:
                    # Calculate how many examples we still need
                    remaining_needed = examples_per_subscale - successful_count
                    
                    # Determine max tasks to submit:
                    # - If we need fewer than num_workers, only submit exactly that many
                    #   (e.g., if we need 4 and have 8 workers, submit 4, not 8 or 16)
                    # - Otherwise, use the normal buffer of num_workers * 2
                    if remaining_needed <= num_workers:
                        # Close to target: submit exactly what we need (capped at num_workers)
                        max_tasks_to_submit = min(remaining_needed, num_workers)
                    else:
                        # Far from target: use normal buffer
                        max_tasks_to_submit = num_workers * 2
                    
                    # Submit new tasks up to the calculated limit
                    # Check successful_count inside the loop to stop submitting if target reached
                    while (len(future_to_attempt) < max_tasks_to_submit and 
                           attempt_count < max_attempts and 
                           successful_count < examples_per_subscale):
                        attempt_count += 1
                        future = executor.submit(
                            self._generate_single_example_worker,
                            subscale_info,
                            attempt_count,
                            str(output_base_path),
                            max_retries_per_example,
                            self.llm_provider,
                            self.tts_provider,
                            self.audio_model_provider,
                            shared_voice_tracker,
                            shared_duplicate_hashes,
                            duplicate_lock,
                            id_counter
                        )
                        future_to_attempt[future] = attempt_count
                    
                    # Process completed tasks
                    # Let all started threads finish - don't skip or cancel them
                    for future in as_completed(future_to_attempt):
                        attempt_num = future_to_attempt.pop(future)
                        successful_count = self._process_future_result(
                            future, stats_lock, subscale_stats, stats,
                            successful_count, examples_per_subscale, pbar
                        )
                    
                    # Check if we've reached target after processing all completed tasks
                    # If so, break the outer loop (which will stop submitting new tasks)
                    if successful_count >= examples_per_subscale:
                        break
                
                # Don't cancel in-flight tasks - let them finish naturally
                # Just wait for any remaining futures to complete
                for future in as_completed(future_to_attempt):
                    attempt_num = future_to_attempt.pop(future)
                    successful_count = self._process_future_result(
                        future, stats_lock, subscale_stats, stats,
                        successful_count, examples_per_subscale, pbar
                    )
            
            pbar.close()
            
            # Store subscale stats
            stats["subscales"][full_name] = subscale_stats
            
            # Update main scale stats (will be recalculated at end, but update incrementally for progress)
            if main_scale not in stats["by_main_scale"]:
                stats["by_main_scale"][main_scale] = {
                    "subscales": 0,
                    "total_examples": 0,
                    "successful": 0,
                    "failed": 0
                }
            
            stats["by_main_scale"][main_scale]["subscales"] += 1
            stats["by_main_scale"][main_scale]["total_examples"] += subscale_stats["generated"]
            stats["by_main_scale"][main_scale]["successful"] += subscale_stats["successful"]
            stats["by_main_scale"][main_scale]["failed"] += subscale_stats["failed"]
            
            print(f"\n  ✓ Completed: {successful_count}/{examples_per_subscale} examples")
            if subscale_stats["generated"] > 0:
                print(f"  ✓ Success Rate: {successful_count/subscale_stats['generated']*100:.1f}%")
        
        # Finalize stats
        stats["end_time"] = datetime.now().isoformat()
        
        # Update statistics by scanning actual directories to get all generated files
        # This will recalculate all counts and success_rate based on actual files
        stats = self._update_statistics_from_directories(stats, output_base_path, batch_dir)
        
        # Save batch statistics
        stats_path = batch_dir / "batch_statistics.json"
        save_json(stats, str(stats_path))
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"BATCH GENERATION COMPLETE")
        print(f"{'='*70}")
        print(f"Total Generated: {stats['total_generated']}")
        print(f"Total Successful: {stats['total_successful']}")
        print(f"Total Failed: {stats['total_failed']}")
        print(f"Overall Success Rate: {stats['success_rate']:.1f}%")
        print(f"\nBreakdown by Main Scale:")
        for main_scale, scale_stats in stats["by_main_scale"].items():
            print(f"  {main_scale}:")
            print(f"    Subscales: {scale_stats['subscales']}")
            print(f"    Successful Examples: {scale_stats['successful']}")
            print(f"    Failed Examples: {scale_stats['failed']}")
            if scale_stats['total_examples'] > 0:
                print(f"    Success Rate: {scale_stats['successful']/scale_stats['total_examples']*100:.1f}%")
        print(f"\nStatistics saved to: {stats_path}")
        print(f"{'='*70}\n")
        
        return stats
    
    def generate_for_subscale(self, subscale_name: str, num_examples: int,
                             output_dir: str = "./data",
                             num_workers: int = 8) -> Dict[str, Any]:
        """Generate examples for a specific subscale."""
        # Find subscale info
        subscale_info = next((s for s in self.eq_subscales if s["subscale"] == subscale_name or s["full_name"] == subscale_name), None)
        
        if not subscale_info:
            raise ValueError(f"Subscale '{subscale_name}' not found. Available: {[s['full_name'] for s in self.eq_subscales]}")
        
        # Create a temporary batch generator for single subscale
        subscale_list = [subscale_info]
        original_subscales = self.eq_subscales
        self.eq_subscales = subscale_list
        
        try:
            stats = self.generate_batch(
                examples_per_subscale=num_examples,
                output_base_dir=output_dir,
                max_retries_per_example=3,
                num_workers=num_workers
            )
        finally:
            self.eq_subscales = original_subscales
        
        return stats

