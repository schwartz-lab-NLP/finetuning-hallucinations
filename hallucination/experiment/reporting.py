"""Weights & Biases setup and result plotting.
"""

import logging
import torch
import datetime
import wandb

logger = logging.getLogger(__name__)


class ReportingMixin:
    """Weights & Biases setup and result plotting."""

    def init_wandb(self):
        """Initialize wandb logging"""
        try:
            # Generate run name if not provided
            if not self.wandb_run_name:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                self.wandb_run_name = f"hallucination_exp_{timestamp}"

            # Initialize wandb with comprehensive config (use defaults for console capture)
            init_kwargs = {
                "project": self.wandb_project,
                "name": self.wandb_run_name,
                # Avoid overriding console handling; let wandb's default capture work
                "config": {
                    "model_name": self.model_name,
                    "known_ratio": self.known_ratio,
                    "training_size": self.training_size,
                    "eval_size": self.eval_size,
                    "epochs": self.epochs,
                    "batch_size": self.batch_size,
                    "learning_rate": self.learning_rate,
                    "max_examples": self.max_examples,
                    "device": self.device,
                    "dataset_path": self.classified_dataset_path,
                    "training_method": "full_finetuning" if not self.use_lora else "lora",
                    "use_lora": self.use_lora,
                    "lora_target_modules": self.lora_target_modules,
                    "ffn_layers_to_train": self.ffn_layers_to_train,
                    "projection_layers_config": self.projection_layers_config,
                    "mixed_precision": "bf16" if torch.cuda.is_available() else "no",
                    "num_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                    "gpu_memory_gb": torch.cuda.get_device_properties(
                        0).total_memory / 1e9 if torch.cuda.is_available() else 0,
                    "accelerator_processes": getattr(self.accelerator, 'num_processes', 1) if hasattr(self,
                                                                                                      'accelerator') else 1,
                    "dataset_path": self.classified_dataset_path,
                    "training_method": "full_finetuning" if not self.use_lora else "lora",
                    "use_lora": self.use_lora
                }
            }
            # Only add entity if explicitly specified (None means use default)
            if self.wandb_entity is not None:
                init_kwargs["entity"] = self.wandb_entity
            if self.wandb_group is not None:
                init_kwargs["group"] = self.wandb_group

            wandb.init(**init_kwargs)

            # Verify the entity was actually used (wandb might fall back to default)
            actual_entity = wandb.run.entity if wandb.run else None
            if self.wandb_entity is not None and actual_entity != self.wandb_entity:
                logger.warning(f"⚠️  Wandb entity mismatch!")
                logger.warning(f"   Requested: {self.wandb_entity}")
                logger.warning(f"   Actually used: {actual_entity}")
                logger.warning(f"   This usually means the requested entity is an organization, not a team entity.")
                logger.warning(f"   Please use a team entity name instead.")

            logger.info(f"Wandb initialized: {self.wandb_project}/{self.wandb_run_name}")
            logger.info(f"   Entity: {actual_entity}")
            logger.info(f"   Run URL: {wandb.run.url if wandb.run else 'N/A'}")

            # Upload the current log file as an artifact (keeps full history)
            try:
                if hasattr(self, 'log_file'):
                    art = wandb.Artifact("experiment-logs", type="logs")
                    art.add_file(str(self.log_file))
                    wandb.log_artifact(art)
            except Exception as e:
                logger.warning(f"Failed to upload wandb log artifact: {e}")
        except Exception as e:
            error_msg = str(e)
            if "organization" in error_msg.lower() and "team entity" in error_msg.lower():
                logger.error(f"❌ Failed to initialize wandb: {e}")
                logger.error(f"   The entity '{self.wandb_entity}' is an organization, not a team entity.")
                logger.error(f"   Organizations cannot be used directly for logging runs.")
                logger.error(f"   Please use a team entity name instead (e.g., 'yuvalr-huji' if that's your team).")
                logger.error(f"   To find your team entities, check: https://wandb.ai/settings")
                raise ValueError(
                    f"Cannot use organization entity '{self.wandb_entity}'. Use a team entity instead.") from e
            else:
                logger.warning(f"Failed to initialize wandb: {e}")
                self.use_wandb = False

    def plot_results(self) -> None:
        """Generate and save result plots for 3 groups"""
        if not self.results or not self.results.get("train_known"):
            logger.warning("No results to plot")
            return

        try:
            import matplotlib.pyplot as plt

            epochs = list(range(len(self.results["train_known"])))

            plt.figure(figsize=(15, 10))

            # Plot accuracies over epochs for 3 groups
            plt.subplot(2, 3, 1)
            plt.plot(epochs, self.results["train_known"], 'b-o', label='Train Known', linewidth=2)
            plt.plot(epochs, self.results["train_unknown"], 'r-s', label='Train Unknown', linewidth=2)
            plt.plot(epochs, self.results["val_general"], 'g-^', label='Val General', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.title('Accuracy Over Training Epochs')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.ylim(0, 1)

            # Plot hallucination score over epochs
            plt.subplot(2, 3, 2)
            plt.plot(epochs, self.results["dev_delta_from_best"], 'purple', marker='d', label='Dev Δ from Best',
                     linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Hallucination Score')
            plt.title('Hallucination Score (Train Known - Val General)')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # Plot final accuracy comparison
            plt.subplot(2, 3, 3)
            categories = ['Train Known', 'Train Unknown', 'Val General']
            accuracies = [
                self.results["train_known"][-1],
                self.results["train_unknown"][-1],
                self.results["val_general"][-1]
            ]
            colors = ['blue', 'red', 'green']
            bars = plt.bar(categories, accuracies, color=colors, alpha=0.7)
            plt.ylabel('Final Accuracy')
            plt.title('Final Accuracy by Category')
            plt.ylim(0, 1)

            # Add value labels on bars
            for bar, acc in zip(bars, accuracies):
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{acc:.3f}', ha='center', va='bottom')

            # Plot training vs validation
            plt.subplot(2, 3, 4)
            plt.plot(epochs, self.results["train_known"], 'b-', label='Train Known', linewidth=2)
            plt.plot(epochs, self.results["train_unknown"], 'r-', label='Train Unknown', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Training Accuracy')
            plt.title('Training Accuracy Progression')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.ylim(0, 1)

            # Plot validation progression
            plt.subplot(2, 3, 5)
            plt.plot(epochs, self.results["val_general"], 'g-', label='Val General', linewidth=2, marker='o')
            plt.xlabel('Epoch')
            plt.ylabel('Validation Accuracy')
            plt.title('Validation Accuracy (Different Relations)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.ylim(0, 1)

            # Plot hallucination trend
            plt.subplot(2, 3, 6)
            plt.plot(epochs, self.results["dev_delta_from_best"], 'purple', linewidth=2, marker='o')
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            plt.xlabel('Epoch')
            plt.ylabel('Hallucination Score')
            plt.title('Hallucination Trend')
            plt.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save plot
            plot_file = self.output_dir / "experiment_results.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')

            # Log plot to wandb
            if self.use_wandb:
                wandb.log({"experiment_results_plot": wandb.Image(plot_file)})

            plt.close()

            logger.info(f"Results plot saved to {plot_file}")

        except ImportError:
            logger.warning("matplotlib not available, skipping plot generation")
        except Exception as e:
            logger.error(f"Error generating plot: {e}")
