from cba.har.models.encoder import Encoder
from cba.har.models.classifier import Classifier
from cba.har.models.net import Net
from cba.har.dataset import MyDataset
import torch
import typer
import numpy as np
import os
from cba.har.pseudolabel_generation.__main__ import (
    get_representations_y_for_dataset,
)
from cba.har.utils.types import EncoderType
from cba.har.self_training.self_training_loop import (
    loop_over_all_datapoints,
    loop_over_all_epochs,
)
import matplotlib.pylab as plt
from cba.har.utils.utils import *
from cba.har.transformations import *
import copy
from cba.har.models.simclr_projector import SimCLRProjector
import copy
from cba.har.dataset import MyDataset, apply_augmentations
import omegaconf

app = typer.Typer(pretty_exceptions_show_locals=False)


def select_pseudolabels(
    dataset, encoder_type, net, pseudolabel_selection_threshold, device, phase
):
    ### PSEUDOLABEL GENERATION FOR TRAIN

    X_weak = noise_transform_vectorized(dataset.X)
    dataset_weak = copy.deepcopy(dataset)

    dataset_weak.X = X_weak
    (
        representations_weak,
        pseudolabels,
    ) = get_representations_y_for_dataset(dataset_weak, encoder_type, net, device)

    if phase == "val" or phase == "test":
        print(f"Not filtering pseudolabels in {phase}")
        dataset.y = pseudolabels
        return dataset

    confidence_scores = pseudolabels.max(axis=1)[0]

    confident_samples_indices = np.argwhere(
        confidence_scores >= pseudolabel_selection_threshold
    )[0]

    print(
        f"Count of samples with model confidence greater than {pseudolabel_selection_threshold} is {confident_samples_indices.shape[0]}"
    )

    confident_pseudolabels = pseudolabels[confident_samples_indices]

    confident_X = dataset.X[confident_samples_indices]

    dataset.X = confident_X

    np.testing.assert_array_equal(dataset.X, confident_X)

    dataset.y = confident_pseudolabels

    return dataset


def run_single_fold(exp_config):

    num_of_features = exp_config["num_of_features"]
    num_of_base_classes = exp_config["num_of_base_classes"]
    target_data_filepath = exp_config["target_data_filepath"]
    base_data_filepath = exp_config["base_data_filepath"]
    encoder_type = EncoderType[exp_config["encoder_type"]]
    model_save_path = exp_config["model_save_path"]
    num_of_epochs = exp_config["num_of_epochs"]
    trained_teacher_models_path= exp_config["trained_teacher_models_path"]
    learning_rate = exp_config["learning_rate"]
    weight_decay = exp_config["weight_decay"]
    gpu_device = exp_config["gpu_device"]
    batch_size = exp_config["batch_size"]
    embedding_dim: int = exp_config["embedding_dim"]
    kl_weight = exp_config["kl_weight"]
    sim_weight = exp_config["sim_weight"]
    pseudolabel_selection_threshold: float = exp_config[
        "pseudolabel_selection_threshold"
    ]
    backbone_random_init = exp_config["backbone_random_init"]
    data_augmentation = exp_config["data_augmentation"]
    log_dir = exp_config["log_dir"]

    set_all_seeds(42)

    device = torch.device(
        "cuda:" + str(gpu_device) if torch.cuda.is_available() else "cpu"
    )

    ## CREATE MODEL ##

    # TODO: make this user defined as in CPC model

    encoder = Encoder(
        num_of_features,
        embedding_dim,
        encoder_type,
    )

    classifier = Classifier(embedding_dim, num_of_base_classes, encoder_type)
    net = Net([encoder, classifier])

    # transfer net to device
    net.to(device)

    simclr_head = SimCLRProjector(
        embedding_dim, batch_size=batch_size, device=device, encoder_type=encoder_type
    )
    simclr_head.to(device)

    initial_sd = copy.deepcopy(net.state_dict())

    print(f"Models will be stored in {model_save_path}")
    os.makedirs(model_save_path, exist_ok=True)

    print(f"Target File {target_data_filepath}, Base File {base_data_filepath}")

    ### NET IS LOADED WITH TEACHER WEIGHTS HERE

    # Load Encoder and Classifier weights from Tecaher model
    train_target_teacher_sd = load(
        net, trained_teacher_models_path, device=device, encoder=True, classifier=True
    )

    train_base_dataset = MyDataset(phase="train", filepath=base_data_filepath)

    if data_augmentation:
        train_base_dataset.X, train_base_dataset.y = apply_augmentations(
            train_base_dataset
        )

    trainloader_base = torch.utils.data.DataLoader(
        train_base_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    val_base_dataset = MyDataset(phase="val", filepath=base_data_filepath)
    valloader_base = torch.utils.data.DataLoader(
        val_base_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    test_base_dataset = MyDataset(phase="test", filepath=base_data_filepath)
    testloader_base = torch.utils.data.DataLoader(
        test_base_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    ### TARGET DATA SETS & DATALOADERS ###
    train_target_dataset = MyDataset(phase="train", filepath=target_data_filepath)

    val_target_dataset = MyDataset(phase="val", filepath=target_data_filepath)

    test_target_dataset = MyDataset(phase="test", filepath=target_data_filepath)

    # print(f"Net state before pseudolabeling {[(k,torch.sum(net.state_dict()[k].data).data ) for k in net.state_dict()]}")
    train_target_dataset = select_pseudolabels(
        train_target_dataset,
        encoder_type,
        net,
        pseudolabel_selection_threshold,
        device,
        phase="train",
    )
    val_target_dataset = select_pseudolabels(
        val_target_dataset,
        encoder_type,
        net,
        pseudolabel_selection_threshold,
        device,
        phase="val",  # Val loss should be on whole dataset
    )
    test_target_dataset = select_pseudolabels(
        test_target_dataset,
        encoder_type,
        net,
        pseudolabel_selection_threshold,
        device,
        phase="test",  # Test loss should be on whole dataset
    )

    trainloader_target = torch.utils.data.DataLoader(
        train_target_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    # TODO: select pseudolabels .else val loss will be high

    valloader_target = torch.utils.data.DataLoader(
        val_target_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    testloader_target = torch.utils.data.DataLoader(
        test_target_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    # TRAIN & VALIDATE

    print(f"Teacher Filepath {trained_teacher_models_path}")
    print(
        f"Train Target Dataset Satistics: X shape {train_target_dataset.X.shape} , y shape {train_target_dataset.y.shape}"
    )
    print(
        f"Val Target Dataset Satistics: X shape {val_target_dataset.X.shape} , y shape {val_target_dataset.y.shape}"
    )
    print(
        f"Test Target Dataset Satistics: X shape {test_target_dataset.X.shape} , y shape {test_target_dataset.y.shape}"
    )

    print(
        f"Train base Dataset Satistics: X shape {train_base_dataset.X.shape} , y shape {train_base_dataset.y.shape}"
    )
    print(
        f"Val base Dataset Satistics: X shape {val_base_dataset.X.shape} , y shape {val_base_dataset.y.shape}"
    )
    print(
        f"Test base Dataset Satistics: X shape {test_base_dataset.X.shape} , y shape {test_base_dataset.y.shape}"
    )

    print("Training the student model")

    if backbone_random_init:
        net.load_state_dict(initial_sd)

    epoch_losses = loop_over_all_epochs(
        target_dataloaders=[trainloader_target, valloader_target],
        num_of_epochs=num_of_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        net=net,
        device=device,
        phase="train",
        model_save_path=model_save_path,
        base_dataloaders=[trainloader_base, valloader_base],
        base_data_filepath=base_data_filepath,
        simclr_head=simclr_head,
        sim_weight=sim_weight,
        kl_weight=kl_weight,
    )

    # plot total loss

    train_epoch_losses = epoch_losses["Total train loss"]
    val_epoch_losses = epoch_losses["Total val loss"]
    plt.plot(train_epoch_losses, "-b", label="Train Loss")
    plt.plot(val_epoch_losses, "-r", label="Val Loss")
    plt.legend(loc="best")
    fig_filepath = log_dir + "/" + "total_loss.png"
    plt.title("Total Train & Val Losses")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig(fig_filepath)
    plt.clf()

    # plot CE loss
    train_epoch_losses = epoch_losses["Train base loss"]
    val_epoch_losses = epoch_losses["Val base loss"]
    plt.plot(train_epoch_losses, "-b", label="Train Loss")
    plt.plot(val_epoch_losses, "-r", label="Val Loss")
    plt.legend(loc="best")
    fig_filepath = log_dir + "/" + "base_ce_loss.png"
    plt.title("Base CE Train & Val Losses")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig(fig_filepath)
    plt.clf()

    # plot KL loss
    train_epoch_losses = epoch_losses["Train KL loss"]
    val_epoch_losses = epoch_losses["Val KL loss"]
    plt.plot(train_epoch_losses, "-b", label="Train Loss")
    plt.plot(val_epoch_losses, "-r", label="Val Loss")
    plt.legend(loc="best")
    fig_filepath = log_dir + "/" + "kl_loss.png"
    plt.title("KL Train & Val Losses")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig(fig_filepath)
    plt.clf()

    # plot KL loss
    train_epoch_losses = epoch_losses["Train SimCLR loss"]
    val_epoch_losses = epoch_losses["Val SimCLR loss"]
    plt.plot(train_epoch_losses, "-b", label="Train Loss")
    plt.plot(val_epoch_losses, "-r", label="Val Loss")
    plt.legend(loc="best")
    fig_filepath = log_dir + "/" + "simclr_loss.png"
    plt.title("SimCLR Train & Val Losses")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig(fig_filepath)
    plt.clf()

    # TEST
    # print(f"Net state before testing {[(k,torch.sum(net.state_dict()[k].data).data ) for k in net.state_dict()]}")
    test_loss = loop_over_all_epochs(
        target_dataloaders=[testloader_target],
        num_of_epochs=1,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        net=net,
        device=device,
        phase="test",
        model_save_path=model_save_path,
        base_dataloaders=[testloader_base],
        base_data_filepath=base_data_filepath,
        simclr_head=simclr_head,
        sim_weight=sim_weight,
        kl_weight=kl_weight,
    )

    test_total_loss = test_loss["Test total loss"]
    test_base_loss = test_loss["Test base loss"]
    test_kl_loss = test_loss["Test KL loss"]
    test_sim_loss = test_loss["Test SimCLR loss"]

    print(f"Test Metrics")
    print(
        "{} Total Loss: {:.4f} , Base CE Loss:{:.4f},  KL Divergence Loss:{:.4f}, SimCLR Loss:{:.4f},".format(
            "train", test_total_loss, test_base_loss, test_kl_loss, test_sim_loss
        )
    )

    return


@app.command()
def run_per_random_seed(config_filepath: str = typer.Option(...)):

    # Load the YAML file into an OmegaConf configuration
    exp_config = omegaconf.OmegaConf.load(config_filepath)
    model_save_path = exp_config["model_save_path"]
    set_all_seeds(42)

    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)

    log_dir = os.path.join(model_save_path, "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    exp_config["log_dir"] = log_dir

    print("Parameters passed", locals())
    run_single_fold(exp_config)


if __name__ == "__main__":
    app()
