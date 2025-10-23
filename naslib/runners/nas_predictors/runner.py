import logging
import os
import signal
import sys

import wandb
import naslib as nl
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from fvcore.common.config import CfgNode

from naslib.defaults.predictor_evaluator import PredictorEvaluator
from naslib.defaults.trainer import Trainer
from naslib.optimizers import Bananas, Npenas, OneShotNASOptimizer, RandomNASOptimizer, RandomSearch
from naslib.predictors import OneShotPredictor

from naslib.search_spaces import (
    NasBench101SearchSpace,
    NasBench201SearchSpace,
    NasBench301SearchSpace,
    NasBenchNLPSearchSpace,
)
from naslib import utils
from naslib.utils import setup_logger, get_dataset_api, get_project_root

@hydra.main(version_base=None, config_path="", config_name="discrete_config")
def main(cfg: DictConfig):

    os.environ["WANDB_SILENT"] = "True"
    wandb_cfg = OmegaConf.to_container(cfg, resolve=True)
    args = CfgNode(wandb_cfg)
    config = utils.get_config_from_args(args=args, config_type="nas_predictor")
    logger = setup_logger(config.save + "/log.log")
    logger.setLevel(logging.INFO)

    utils.log_args(config)

    supported_optimizers = {
        "bananas": Bananas(config),
        "npenas": Npenas(config),
        "random_search": RandomSearch(config),
        #'oneshot': OneShotNASOptimizer(config),
        #'rsws': RandomNASOptimizer(config),
    }

    supported_search_spaces = {
        "nasbench101": NasBench101SearchSpace(),
        "nasbench201": NasBench201SearchSpace(),
        "nasbench301": NasBench301SearchSpace(),
        "nlp": NasBenchNLPSearchSpace(),
    }

    # check whether code is running on GPU
    if torch.cuda.is_available():
        print(f"Computations are running on GPU ({torch.cuda.get_device_name(torch.cuda.current_device())})")
    else:
        print("Computations are running on CPU")

    # WandB init
    wandb_mode = "disabled" if cfg.debug else "online"
    tracker = wandb.init(project="NASLib-search", entity="", config=wandb_cfg, mode=wandb_mode)
    def handle_interrupt(tracker):
        """Handles keyboard interrupt to ensure graceful tracker termination."""
        def signal_handler(signum, frame):
            print("Ctrl-C pressed, terminating tracker...")
            tracker.finish()
            print("Tracker terminated. Exiting.")
            sys.exit(1)
        signal.signal(signal.SIGINT, signal_handler)
    handle_interrupt(tracker)

    # initialize search space and optimizer
    load_labeled = (True if config.search_space == 'nasbench301' else False)
    dataset_api = get_dataset_api(config.search_space, config.dataset)
    utils.set_seed(config.seed)
    search_space = supported_search_spaces[config.search_space]
    optimizer = supported_optimizers[config.optimizer]
    optimizer.adapt_search_space(search_space, dataset_api=dataset_api)
    trainer = Trainer(optimizer, config, tracker, lightweight_output=True)

    # NAS loop
    if config.optimizer in ["bananas", "npenas", "random_search"]:
        trainer.search(resume_from="")
        # trainer.evaluate(resume_from="", dataset_api=dataset_api)
    elif config.optimizer in ["oneshot", "rsws"]:
        predictor = OneShotPredictor(config, trainer, model_path=config.model_path)
        predictor_evaluator = PredictorEvaluator(predictor, config=config)
        predictor_evaluator.adapt_search_space(
            search_space, load_labeled=load_labeled, dataset_api=dataset_api
        )
        predictor_evaluator.evaluate()

    # print memory requirements
    if torch.cuda.is_available():
        max_mem = torch.cuda.max_memory_allocated(device=torch.cuda.current_device())
        print(f"Maximum memory allocated: {max_mem / 1024 ** 3:.2f} GB")
    
    # terminate WandB
    tracker.finish()

if __name__ == "__main__":
    main()