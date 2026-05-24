import os
from os import PathLike
from pathlib import Path

import wandb
from matplotlib.figure import Figure
from torch import Tensor
from typeguard import typechecked

from graph_uq.config import Config
from graph_uq.config.logging import WandbConfig
from graph_uq.experiment import experiment
from graph_uq.evaluation.result import EvaluationResult
from graph_uq.logging.logger import Logger
from graph_uq.metric import Metric


class WandbLogger(Logger):
    """Logger class for wandb."""

    @experiment.capture()  # type: ignore
    def __init__(self, config: WandbConfig, _config: Config | None = None):
        dir = config["dir"]
        cache_dir = config["cache_dir"]

        if dir is not None:
            os.makedirs(dir, exist_ok=True)
        if cache_dir is not None:
            self._set_cache_dir(cache_dir)
        # NOTE: Older code attempted to pass `log_internal` into `wandb.Settings`:
        #   settings=wandb.Settings(log_internal=...)
        # Recent versions of the `wandb` package no longer accept `log_internal` as
        # a field on `wandb.Settings` (pydantic validation error). To remain
        # compatible across versions we avoid passing `log_internal` through
        # `Settings` here. If a custom internal log directory is required it can be
        # handled via environment variables or updated here when a supported API
        # becomes available.
        wandb_run = wandb.init(
            config=_config,  # type: ignore
            id=config["id"],
            entity=config["entity"],
            project=config["project"],
            group=config["group"],
            mode=config["mode"],
            name=config["name"],
            tags=config["tags"],
            dir=dir,
            resume=(config["mode"] == "online") and "allow",
        )
        if wandb_run is not None:
            experiment.info["wandb"] = dict(
                dir=wandb_run.dir,
                entity=wandb_run.entity,
                group=wandb_run.group,
                id=wandb_run.id,
                name=wandb_run.name,
                notes=wandb_run.notes,
                path=wandb_run.path,
                project=wandb_run.project,
                resumed=wandb_run.resumed,
                start_time=wandb_run.start_time,
                tags=wandb_run.tags,
                url=wandb_run.url,
            )
        self.run = wandb_run

    def _set_cache_dir(self, cache_dir: PathLike | str):
        """Sets all cache directories W&B uses to stop it from flooding ./cache and .local/share with artifacts..."""
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["WANDB_ARTIFACT_LOCATION"] = str(cache_dir)
        os.environ["WANDB_ARTIFACT_DIR"] = str(cache_dir)
        os.environ["WANDB_CACHE_DIR"] = str(cache_dir)
        os.environ["WANDB_CONFIG_DIR"] = str(cache_dir)
        os.environ["WANDB_DATA_DIR"] = str(cache_dir)

    @property
    def dir(self) -> Path | None:
        if wandb.run is None:
            return None
        path = Path(wandb.run.dir) / "metrics"
        os.makedirs(path, exist_ok=True)
        return path

    def _clean(self):
        import subprocess

        subprocess.run(["wandb", "sync", "--clean-force"], check=True)
        subprocess.run(["wandb", "artifact", "cache", "cleanup", "0GB"], check=True)

    def finish(self):
        super().finish()
        if self.run is not None:
            self.run.finish()
        self._clean()

    @typechecked
    def log(
        self,
        metrics: dict[str, float | int | Tensor],
        step: int | None = None,
        commit: bool | None = None,
    ):
        super().log(metrics, step=step, commit=commit)
        if self.run is not None:
            self.run.log(metrics, step=step, commit=commit)

    @typechecked
    def log_figure(
        self,
        figure: Figure,
        key: str,
        step: int | None = None,
        commit: bool | None = None,
    ):
        super().log_figure(figure, key, step=step, commit=commit)
        if self.run is not None:
            self.run.log({key: wandb.Image(figure)}, step=step, commit=commit)

    def log_value(self, key: str, value: float):
        self.run.log({key: value})

    @typechecked
    def log_results(
        self, results: list[EvaluationResult], print_table: bool = True
    ) -> Path:
        """Override parent's log_results to also log metrics to WandB.
        
        Args:
            results: List of evaluation results to log
            print_table: Whether to print and save results table
            
        Returns:
            Path to the aggregated results file
        """
        # Call parent method to save to file
        results_file = super().log_results(results, print_table)
        
        # Log all metrics to WandB
        if self.run is not None:
            results_aggregated = {
                metric: [result.metrics.get(metric, float("nan")) for result in results]
                for metric in set().union(*(result.metrics for result in results))
            }
            
            # Convert metrics to WandB-friendly format
            metrics_to_log = {}
            for metric, values in results_aggregated.items():
                # Calculate summary statistic for multiple values
                if isinstance(values, list):
                    # Filter out NaN values
                    valid_values = [v for v in values if not (isinstance(v, float) and v != v)]
                    if valid_values:
                        value = sum(valid_values) / len(valid_values)
                    else:
                        value = float("nan")
                else:
                    value = values
                
                # Create readable metric name
                metric_str = self._metric_to_string(metric)
                metrics_to_log[metric_str] = value
            
            # Log to WandB
            self.run.log(metrics_to_log)
        
        return results_file

    def _metric_to_string(self, metric: Metric) -> str:
        """Convert Metric object to a readable string for WandB display.
        
        Args:
            metric: Metric object to convert
            
        Returns:
            String representation of the metric
        """
        parts = []
        metric_dict = metric.asdict()
        
        # Define priority order for metric name components
        priority_keys = ['dataset_split', 'name', 'uncertainty_model_name', 'distribution_shift_name']
        
        # Add components in priority order
        for key in priority_keys:
            if key in metric_dict:
                parts.append(str(metric_dict[key]))
        
        # Add remaining components (except suffix which is typically None)
        for key, value in sorted(metric_dict.items()):
            if key not in priority_keys and key != 'suffix' and value is not None:
                parts.append(f"{key}={value}")
        
        return "/".join(parts) if parts else "metric"
