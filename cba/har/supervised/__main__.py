from cba.har.models.encoder import Encoder
from cba.har.models.classifier import Classifier
from cba.har.models.net import Net
from cba.har.dataset import MyDataset, apply_augmentations
import torch
import typer
import numpy as np
import os
from cba.har.utils.types import EncoderType
from cba.har.supervised.supervised_loop import (
    loop_over_all_datapoints,
    loop_over_all_epochs,
)
import matplotlib.pyplot as plt
from torch import nn
from cba.har.utils.utils import *
import sys
import copy
import omegaconf
import pprint
import joblib
app = typer.Typer(pretty_exceptions_show_locals=False)


def run_single_fold(exp_config):

    # Access variables from the exp config dictionary
    num_of_features = exp_config["num_of_features"]
    num_of_classes = exp_config["num_of_classes"]
    encoder_type = EncoderType[exp_config["encoder_type"]]
    base_data_filepath = exp_config["base_data_filepath"]
    model_save_path = exp_config["model_save_path"]
    data_augmentation = exp_config["data_augmentation"]
    learning_rate = exp_config["learning_rate"]
    weight_decay = exp_config["weight_decay"]
    batch_size = exp_config["batch_size"]
    gpu_device = exp_config["gpu_device"]
    num_of_epochs = exp_config["num_of_epochs"]
    embedding_dim = exp_config["embedding_dim"]
    log_dir=exp_config["log_dir"]

    set_all_seeds(42)
    # Define net
    encoder = Encoder(
        num_of_features,
        embedding_dim,
        encoder_type,
    )
    classifier = Classifier(embedding_dim, num_of_classes, encoder_type)
    net = Net([encoder, classifier])

    device = torch.device(
        "cuda:" + str(gpu_device) if torch.cuda.is_available() else "cpu"
    )

    # transfer net to device
    net.to(device)

    initial_sd = copy.deepcopy(net.state_dict())

    optimizer = define_optimizer([net], learning_rate, weight_decay)

    os.makedirs(model_save_path, exist_ok=True)

    # load initial state dict before training for a new fold
    net.load_state_dict(initial_sd)

    # TRAIN & VALIDATE
    train_dataset = MyDataset(phase="train", filepath=base_data_filepath)

    ## apply data augmentation to train data
    if data_augmentation:
        train_dataset.X, train_dataset.y = apply_augmentations(train_dataset)

    trainloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )

    val_dataset = MyDataset(phase="val", filepath=base_data_filepath)

    valloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    (epoch_losses, epoch_accs, epoch_f1macro, epoch_f1weighted,) = loop_over_all_epochs(
        dataloaders=[trainloader, valloader],
        num_of_epochs=num_of_epochs,
        net=net,
        device=device,
        phase="train",
        model_save_path=model_save_path,
        optimizer=optimizer,
        base_data_filepath=base_data_filepath,
    )

    train_epoch_losses = epoch_losses[0]
    val_epoch_losses = epoch_losses[1]
    
    metrics = {'train_loss': np.asarray(epoch_losses[0]), 
                'train_accuracy': np.asarray(epoch_accs[0]),
                'train_f1macro': np.asarray(epoch_f1macro[0]),
                'train_f1weighted':np.asarray(epoch_f1weighted[0]),
                'val_loss': np.asarray(epoch_losses[1]), 
                'val_accuracy': np.asarray(epoch_accs[1]),
                'val_f1macro': np.asarray(epoch_f1macro[1]),
                'val_f1weighted':np.asarray(epoch_f1weighted[1]),}
    
    
    plt.plot(train_epoch_losses)
    plt.plot(val_epoch_losses)

    fig_filepath = log_dir + "/loss.png"
    plt.title("Train & Val Losses")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig(fig_filepath)
    plt.clf()
    # plt.show()

    # TEST
    test_dataset = MyDataset(phase="test", filepath=base_data_filepath)

    testloader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )

    (test_loss, test_acc, test_f1macro, test_f1weighted,) = loop_over_all_epochs(
        dataloaders=[testloader],
        num_of_epochs=1,
        net=net,
        device=device,
        phase="test",
        model_save_path=model_save_path,
        optimizer=optimizer,
        base_data_filepath=base_data_filepath,
    )

    print("Test Metrics ")
    print(
        "{} Loss: {:.4f} Acc: {:.4f}".format(
            "test",
            np.asarray(test_loss)[0],
            np.asarray(test_acc)[0],
        )
    )
    print(
        "{} F1 score weighted: {:.4f}, F1 score macro: {:.4f}".format(
            "test",
            np.asarray(test_f1weighted)[0],
            np.asarray(test_f1macro)[0],
        )
    )
    metrics['test_loss'] =np.asarray(test_loss)[0]
    metrics['test_acc'] = np.asarray(test_acc)[0]
    metrics['test_f1weighted'] =np.asarray(test_f1weighted)[0]
    metrics['test_f1macro'] = np.asarray(test_f1macro)[0]
    
    joblib.dump(metrics, log_dir + "/metrics.joblib")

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
        
    exp_config["log_dir"]=log_dir

    print("Parameters passed", locals())

    run_single_fold(exp_config)


if __name__ == "__main__":
    app()
