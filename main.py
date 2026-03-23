import torch
import pickle
import os
import sys
import pandas as pd
import argparse
import random
import time
from typing import Optional, List, Dict, Any
from VizWiz.data.dataloader import VizWizDataset
from torch.utils.data import DataLoader
from VizWiz.data.preprocess import Preprocess
from VizWiz.models.vqa_model import VQAModel
import torch.optim as optim
import yaml
import os
import shutil

def load_yaml(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(data, path):
    with open(path, "w") as f:
        yaml.dump(data, f)


def merge_config(base_config, new_params):
    base_config.update(new_params)
    return base_config


def _seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _try_init_wandb(
    config: Dict[str, Any],
    project: str,
    entity: Optional[str],
    tags: Optional[List[str]],
    run_name: Optional[str],
):
    try:
        import wandb  # type: ignore

        run = wandb.init(
            project=project,
            entity=entity,
            config=config,
            tags=tags,
            name=run_name,
        )
        return run
    except Exception as e:
        print(f"[wandb] disabled: {e}")
        return None


def _build_optimizer(name: str, params, lr: float, weight_decay: float):
    name = name.lower()
    if name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unsupported optimizer: {name}")


def _build_scheduler(config: Dict[str, Any], optimizer):
    name = str(config.get("scheduler", "none")).lower()
    if name in ("none", "", "null"):
        return None

    # if name == "steplr":
    #     step_size = int(config.get("step_size", 10))
    #     gamma = float(config.get("gamma", 0.1))
    #     return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    elif name == "cosine":
        t_max = int(config.get("t_max", int(config.get("epochs", 50))))
        # eta_min = float(config.get("eta_min", 0.0))
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)

    elif name == "plateau":
        # factor = float(config.get("factor", 0.5))
        patience = int(config.get("patience", 2))
        # min_lr = float(config.get("min_lr", 0.0))
        # mode = str(config.get("plateau_mode", "min"))
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=patience,
        )

    raise ValueError(f"Unsupported scheduler: {name}")


def _make_search_space(stage: int):
    """
    Stage mapping (the exact 5-step sequence you requested):
    1) Tune learning rate
    2) Tune batch size + optimizer
    3) Add regularization (weight_decay)
    4) Tune architecture (hidden_size)
    5) Automation (Optuna/Ray Tune) is handled by --mode optuna / --mode raytune
    """
    if stage == 1:
        # (low, high, "log"|"linear")
        return {"lr": (1e-5, 5e-4, "log")}
    if stage == 2:
        return {
            "optimizer": ["adam", "adamw", "sgd"],
            "batch_size": [8, 16, 32, 64],
            "weight_decay": (1e-5, 1e-2, "log"),
        }
    if stage == 3:
        return {"scheduler": ["none", "cosine", "plateau"]}
    if stage == 4:
        return {"hidden_size": [256, 512, 768, 1024]}
    return {}

# --- Paths (you can update if needed) ---
# Use paths relative to this script to avoid hardcoded typos.
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# INPUT_PATH = os.path.join(BASE_DIR, "Dataset")
INPUT_PATH = "D:\\PhD leturature review\\Resource\\Dataset\\VizWiz"
ANNOTATIONS = os.path.join(INPUT_PATH, "Annotations", "Annotations")
TRAIN_PATH = os.path.join(INPUT_PATH, "train", "train")
VALIDATION_PATH = os.path.join(INPUT_PATH, "val", "val")
ANNOTATIONS_TRAIN_PATH = os.path.join(ANNOTATIONS, "train.json")
ANNOTATIONS_VAL_PATH = os.path.join(ANNOTATIONS, "val.json")
OUTPUT_PATH = "./Output/baseline/"
MODEL_NAME = "ViT-L/14@336px"

def _train_once(config: dict, use_wandb: bool, num_classes: int, training_dataloader: Optional[DataLoader] = None, validation_dataloader: Optional[DataLoader] = None, test_dataloader: Optional[DataLoader] = None) -> VQAModel:
    # --- Device selecting ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: ", DEVICE)

    # Initialize random seeds for reproducibility
    _seed_everything(int(config.get("seed", 42)))

    # --- Model ---

    # Configuring training hyperparameters
    NUM_EPOCHS = int(config.get("epochs", 50))
    LR = float(config.get("lr", 5e-4))
    WEIGHT_DECAY = float(config.get("weight_decay", 0.0))
    HIDDEN_SIZE = int(config.get("hidden_size", 512))
    NUM_CLASSES = num_classes
    SAVE_PATH = OUTPUT_PATH
    SAVE_EVERY = int(config.get("save_every", 5))

    # Initializing the model
    model = VQAModel(
        num_classes=NUM_CLASSES,
        hidden_size=HIDDEN_SIZE,
        model_name=MODEL_NAME,
        device=DEVICE,
    ).to(DEVICE)
    model.print_CLIP_model()

    # Initializing the loss function and optimizer
    loss_function = torch.nn.CrossEntropyLoss().to(DEVICE)
    optimizer = _build_optimizer(str(config.get("optimizer", "adam")), model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = _build_scheduler(config, optimizer)

    # Initialize W&B run if enabled
    wandb_run = None
    if use_wandb and bool(config.get("wandb", True)):
        wandb_run = _try_init_wandb(
            config={
                **config,
                "device": str(DEVICE),
                "num_classes": NUM_CLASSES,
                "model_name": MODEL_NAME,
                "output_path": OUTPUT_PATH,
            },
            project=str(config.get("wandb_project", "vizwiz-vqa")),
            entity=config.get("wandb_entity"),
            tags=config.get("wandb_tags"),
            run_name=config.get("wandb_run_name"),
        )

    # --- Training loop
    t0 = time.time()
    model.train_model(
        training_dataloader,
        validation_dataloader,
        test_dataloader,
        loss_function,
        optimizer,
        epochs=NUM_EPOCHS,
        save_path=SAVE_PATH,
        save_every=SAVE_EVERY,
        wandb_run=wandb_run,
        scheduler=scheduler,
        scheduler_metric=str(config.get("scheduler_metric", "val/loss")),
        early_stopping=bool(config.get("early_stopping", True)),
        early_stopping_patience=int(config.get("early_stopping_patience", 5)),
        early_stopping_min_delta=float(config.get("early_stopping_min_delta", 0.0)),
        early_stopping_save_best=bool(config.get("early_stopping_save_best", True)),
    )
    
    if wandb_run is not None:
        try:
            wandb_run.log({"train/elapsed_sec": time.time() - t0})
            # wandb_run.save(OUTPUT_PATH + "vizwiz_model.pth")
            wandb_run.finish()
        except Exception:
            pass

    # Save model
    # torch.save(model.state_dict(), OUTPUT_PATH + "vizwiz_model.pth")
    # print("Training completed. Model saved.")

    return model


def main():
    parser = argparse.ArgumentParser(description="VizWiz VQA training with W&B + tuning stages + Optuna automation.")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "optuna"], help="Run mode.")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4], help="Tuning stage (manual or for optuna search-space).")

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    # Scheduler strategies
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine", "plateau"])
    # StepLR
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.1)
    # CosineAnnealingLR
    parser.add_argument("--t-max", type=int, default=0, help="If 0, defaults to --epochs.")
    parser.add_argument("--eta-min", type=float, default=0.0)
    # ReduceLROnPlateau
    parser.add_argument("--factor", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--plateau-mode", type=str, default="min", choices=["min", "max"])
    parser.add_argument("--scheduler-metric", type=str, default="val/loss", choices=["train/loss", "val/loss", "train/acc", "val/acc", "val/vizwiz_acc"])

    # Early stopping (stop when val loss doesn't improve)
    parser.add_argument("--early-stopping", action="store_true", help="Enable early stopping on val loss.", default=True)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--early-stopping-save-best", action="store_true", help="Save best checkpoint as best_val_loss.pth.", default=True)

    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default="vizwiz-vqa")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-tags", type=str, default=None, help="Comma-separated tags.")

    # Optuna automation (Step 5)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--trial-epochs", type=int, default=8, help="Epochs per trial (keep small for faster search).")

    args = parser.parse_args()

    run_time_str = time.strftime("%Y%m%d")
    default_wandb_run_name = f"{args.wandb_project}_{run_time_str}"

    base_config = {
        "stage": args.stage,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": 32,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "hidden_size": args.hidden_size,
        "save_every": args.save_every,
        "seed": args.seed,
        "scheduler": args.scheduler,
        "step_size": args.step_size,
        "gamma": args.gamma,
        "t_max": (args.t_max if args.t_max and args.t_max > 0 else args.epochs),
        "eta_min": args.eta_min,
        "factor": args.factor,
        "patience": args.patience,
        "min_lr": args.min_lr,
        "plateau_mode": args.plateau_mode,
        "scheduler_metric": args.scheduler_metric,
        "early_stopping": bool(args.early_stopping),
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "early_stopping_save_best": bool(args.early_stopping_save_best),
        "wandb": bool(args.wandb),
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "wandb_run_name": (args.wandb_run_name if args.wandb_run_name else default_wandb_run_name),
        "wandb_tags": args.wandb_tags.split(",") if args.wandb_tags else None,
    }

    # --- Load DataFrames ---
    preprocess = Preprocess()
    train_df = preprocess.read_dataframe(ANNOTATIONS_TRAIN_PATH)
    validation_df = preprocess.read_dataframe(ANNOTATIONS_VAL_PATH)
    train_df, test_df = preprocess.split_train_test(train_df, 0.05)
    ANSWER_SPACE = preprocess.get_number_of_distinct_answers(train_df)
    print("Number of distinct answers: ", ANSWER_SPACE)

    training_images = preprocess.process_images(train_df, TRAIN_PATH)
    training_questions = preprocess.process_questions(train_df)
    validation_images = preprocess.process_images(validation_df, VALIDATION_PATH)
    validation_questions = preprocess.process_questions(validation_df)
    test_images = preprocess.process_images(test_df, TRAIN_PATH)
    test_questions = preprocess.process_questions(test_df)

    training_dataset = VizWizDataset(train_df, None, None, MODEL_NAME, training_images, training_questions)
    ANSWER_ONEHOTENCODER = training_dataset.answer_onehotencoder
    ANSWER_TYPE_ONEHOTENCODER = training_dataset.answer_type_onehotencoder
    validation_dataset = VizWizDataset(validation_df, ANSWER_TYPE_ONEHOTENCODER, ANSWER_ONEHOTENCODER, MODEL_NAME, validation_images, validation_questions)
    test_dataset = VizWizDataset(test_df, ANSWER_TYPE_ONEHOTENCODER, ANSWER_ONEHOTENCODER, MODEL_NAME, test_images, test_questions)
    num_classes = len(training_dataset.get_answer_vocab())
    
    # --- Dataloader ---
    BATCH_SIZE = args.batch_size
    training_dataloader = DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_dataloader = DataLoader(validation_dataset, batch_size=BATCH_SIZE)
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # modified param for _train_once function

    if args.mode == "train":
        _train_once(base_config, use_wandb=bool(args.wandb), num_classes=num_classes, training_dataloader=training_dataloader, validation_dataloader=validation_dataloader, test_dataloader=test_dataloader)
        return

    # Optuna mode (Step 5 - automation)
    try:
        import optuna  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Optuna is not installed. Install it first (pip install optuna). Root error: {e}")

    search = _make_search_space(args.stage)
    #load best config từ stage trước (nếu có)
    if args.stage > 1:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        input_path = os.path.join(base_dir, f"best_config_{args.stage - 1}.yaml")
        best_config = load_yaml(input_path)
        # merge
        config = merge_config(base_config, best_config)
    else:
        config = base_config
    
    def objective(trial: "optuna.Trial"):
        cfg = dict(config)
        cfg["epochs"] = int(args.trial_epochs)
        cfg["save_every"] = args.save_every
        cfg["wandb_run_name"] = f"{default_wandb_run_name}_s{args.stage}_trial{trial.number}"

        # Apply hyperparameter search space defined by _make_search_space(stage)
        for key, spec in search.items():
            # Categorical choices: ["adam", "adamw", ...] or [16, 32, 64]
            if isinstance(spec, (list, tuple)) and len(spec) > 0 and not (
                isinstance(spec, tuple) and len(spec) == 3 and isinstance(spec[2], str)
            ):
                cfg[key] = trial.suggest_categorical(key, list(spec))
                continue

            # Continuous float range: (low, high, "log"|"linear")
            if isinstance(spec, tuple) and len(spec) == 3 and isinstance(spec[2], str):
                low, high, scale = spec
                cfg[key] = trial.suggest_float(key, float(low), float(high), log=(scale == "log"))
                continue

            raise ValueError(f"Unsupported search spec for '{key}': {spec!r}")

        if cfg["scheduler"] == "step":
            cfg["step_size"] = trial.suggest_int("step_size", 2, 10)
            cfg["gamma"] = trial.suggest_float("gamma", 0.1, 0.9)

        elif cfg["scheduler"] == "cosine":
            cfg["t_max"] = cfg["epochs"]

        elif cfg["scheduler"] == "plateau":
            cfg["patience"] = trial.suggest_int("sched_patience", 2, 5)
        
        model = _train_once(cfg, use_wandb=bool(args.wandb), num_classes=num_classes, training_dataloader=training_dataloader, validation_dataloader=validation_dataloader, test_dataloader=test_dataloader)

        model_path = f"./Output/baseline/stage{args.stage}_trial_{trial.number}.pth"
        shutil.copyfile("./Output/baseline/best_val_acc.pth", model_path)
        print(f"Saved trial model checkpoint to: {model_path}")
        
        # Use best validation VizWiz accuracy as optimization target
        if hasattr(model, "vizwiz_validation_accuracies") and len(model.vizwiz_validation_accuracies) > 0:
            return float(max(model.vizwiz_validation_accuracies))
        if hasattr(model, "validation_accuracies") and len(model.validation_accuracies) > 0:
            return float(max(model.validation_accuracies))
        return 0.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=int(args.trials))

    print("Best trial:")
    print(study.best_trial.number)
    print("Best value:", study.best_value)
    print("Best params:", study.best_params)

    #lưu lại best model checkpoint
    best_model_path = f"./Output/baseline/stage{args.stage}_trial_{study.best_trial.number}.pth"
    shutil.copyfile(best_model_path, "./Output/baseline/best_model.pth")
    print(f"Saved best model checkpoint to: ./Output/baseline/best_model.pth")

    #lưu lại best params
    updated_config = merge_config(config, study.best_params)
    save_yaml(updated_config, f"best_config_{args.stage}.yaml")
    print("Saved best_config.yaml")


if __name__ == "__main__":
    main()
