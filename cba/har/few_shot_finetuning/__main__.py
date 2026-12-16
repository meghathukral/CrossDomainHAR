import numpy as np
import torch
import torch.nn as nn
import torch.optim
from cba.har.models.encoder import Encoder
from cba.har.models.classifier import Classifier
from cba.har.models.net import Net
from cba.har.dataset import MyDataset
import torch
import numpy as np
from cba.har.utils.types import EncoderType
from torch import nn
from cba.har.utils.utils import *
from torch.autograd import Variable
from sklearn.metrics import f1_score
import typer
import os
import joblib
from typing import List
import omegaconf

app = typer.Typer(pretty_exceptions_show_locals=False)


def pick_few_shots(data, labels, shots=0):
    unique_labels = np.unique(labels)

    collated_frames = np.zeros(
        (len(unique_labels) * shots, data.shape[1], data.shape[2])
    )
    collated_labels = np.zeros((len(unique_labels) * shots,))

    for i in range(0, len(unique_labels)):
        # Obtaining the locations of the particular label
        locs = np.array(np.where(labels == unique_labels[i])).flatten()
        np.random.shuffle(locs)

        # Picking locations based on the number of shots of learning
        picked = locs[:shots]
        frames = data[picked, :, :]

        collated_frames[i * shots : (i + 1) * shots, :, :] = frames
        collated_labels[i * shots : (i + 1) * shots] = np.repeat(
            unique_labels[i], shots
        )

    collated_frames = collated_frames.astype(np.float32)
    collated_labels = collated_labels.astype(np.uint8)
    collated_frames = torch.from_numpy(collated_frames)
    collated_labels = torch.from_numpy(collated_labels)
    return collated_frames, collated_labels


def fsl(exp_config):

    shot = exp_config["shot"]
    seed = exp_config["seed"]
    num_of_classes = exp_config["num_of_classes"]
    num_of_features = exp_config["num_of_features"]
    embedding_load_path = exp_config["embedding_load_path"]
    target_data_filepath = exp_config["target_data_filepath"]
    learning_rate = exp_config["learning_rate"]
    weight_decay = exp_config["weight_decay"]
    num_of_epochs = exp_config["num_of_epochs"]
    random_initialize = exp_config["random_initialize"]
    encoder_type = EncoderType[exp_config["encoder_type"]]
    embedding_dim = exp_config["embedding_dim"]
    gpu_device = exp_config["gpu_device"]
    save_path = exp_config["save_path"]

    device = torch.device(
        "cuda:" + str(gpu_device) if torch.cuda.is_available() else "cpu"
    )

    seed = int(seed)

    set_all_seeds(seed)

    print(f"Seed {seed} shots {shot}")

    trainset = MyDataset(filepath=target_data_filepath, phase="train")
    testset = MyDataset(filepath=target_data_filepath, phase="test")
    valset = MyDataset(filepath=target_data_filepath, phase="val")

    print("Train Dataset :", trainset.X.shape, trainset.y.shape)

    print("Test Dataset :", testset.X.shape, testset.y.shape)

    print("val Dataset :", valset.X.shape, valset.y.shape)

    print("Random Initialization", random_initialize)

    additional_params = {}
    if encoder_type == EncoderType.CPCENC:
        classifier_embedding_dim = 2 * embedding_dim
        additional_params["num_steps_prediction"] = 28
    else:
        classifier_embedding_dim = embedding_dim

    encoder = Encoder(
        num_of_features=num_of_features,
        embedding_dim=embedding_dim,
        encoder_type=encoder_type,
        additional_params=additional_params,
    )

    classifier = Classifier(
        embedding_dim=classifier_embedding_dim,
        num_of_classes=num_of_classes,
        encoder_type=encoder_type,
    )
    net = Net([encoder, classifier])

    ## cuda

    encoder = encoder.to(device)
    classifier = classifier.to(device)

    # Pick random shots from TRAIN datasets

    ################################
    picked_train_data = pick_few_shots(data=trainset.X, labels=trainset.y, shots=shot)

    total_data_size = picked_train_data[0].shape[0]
    X = picked_train_data[0].to(device)
    y = picked_train_data[1].to(device)

    batch_sizes = {1: 4, 2: 6, 5: 5, 10: 10, 20: 20, 50: 25, 100: 50}
    batch_size = batch_sizes[shot]
    # batch_size = shot * 2
    print(f"Batch size {batch_size}")

    total_epoch = num_of_epochs

    loss_fn = nn.CrossEntropyLoss().to(device)

    opt = torch.optim.Adam(
        [{"params": encoder.parameters()}, {"params": classifier.parameters()}],
        lr=learning_rate,
        weight_decay=float(weight_decay),
    )

    train_loss_epoch = []
    val_loss_epoch = []
    valloader = torch.utils.data.DataLoader(valset, batch_size=50, shuffle=False)
    max_fscore = 0.0
    best_epoch = -1

    if not random_initialize:
        student_sd = load(net, embedding_load_path, classifier=False, device=device)

    torch.save(net.state_dict(), save_path)

    for epoch in range(total_epoch):

        rand_id = np.random.permutation(total_data_size)

        ########## MODEL TRAINING ####################
        encoder.train()
        classifier.train()

        ## freeze encoder if not random initialization
        if not random_initialize:
            encoder.eval()
            for param in encoder.parameters():
                param.requires_grad = False

        # TRAIN LOOP
        running_loss = 0.0
        actual_labels = []
        pred_labels = []
        total_size = 0
        # loop over all data points
        for j in range(0, total_data_size, batch_size):  # dataloader

            selected_id = torch.from_numpy(
                rand_id[j : min(j + batch_size, total_data_size)]
            ).to(device)
            opt.zero_grad()

            with torch.set_grad_enabled(True):

                X_batch = X[selected_id]
                X_batch = X_batch.to(device)
                X_batch = Variable(X_batch).float()
                if encoder_type == EncoderType.CPCENC:
                    features_batch = encoder.predict_features(X_batch)
                else:
                    features_batch = encoder(X_batch)

                y_batch = y[selected_id]
                y_batch = y_batch.type(torch.LongTensor)
                y_batch = y_batch.to(device)

                outputs = classifier(features_batch)

                loss = loss_fn(outputs, y_batch)

                loss.backward()

                opt.step()

                running_loss += loss.item() * X_batch.size(0)
                _, predicted = torch.max(outputs.data, 1)
                actual_labels.extend(y_batch.cpu().data.numpy())
                pred_labels.extend(predicted.cpu().data.numpy())
                total_size += X_batch.size(0)
        train_fscore = f1_score(actual_labels, pred_labels, average="macro")
        train_loss_epoch.append(running_loss / total_size)

        ########## MODEL EVALUATION ####################

        total_size = 0
        actual_labels = []
        pred_labels = []
        encoder.eval()
        classifier.eval()
        running_loss = 0.0
        for i, data in enumerate(valloader):
            with torch.no_grad():

                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device)
                inputs = Variable(inputs).float()
                labels = Variable(labels).long()

                if encoder_type == EncoderType.CPCENC:
                    features = encoder.predict_features(inputs)
                else:
                    features = encoder(inputs)
                outputs = classifier(features)

                loss = loss_fn(outputs, labels)
                running_loss += loss.item() * inputs.size(0)

                _, predicted = torch.max(outputs.data, 1)
                actual_labels.extend(labels.cpu().data.numpy())
                pred_labels.extend(predicted.cpu().data.numpy())
                total_size += inputs.size(0)

        val_loss = running_loss / total_size
        val_fscore = f1_score(actual_labels, pred_labels, average="macro")
        val_loss_epoch.append(val_loss)

        if val_fscore >= max_fscore:
            max_fscore = val_fscore
            best_epoch = epoch
            cur_sd = net.state_dict()
            torch.save(cur_sd, save_path)

        print(
            "Train Loss: {:.4f} ,  Train FScore : {:.4f}, Val Loss: {:.4f},  Val FScore : {:.4f}".format(
                train_loss_epoch[epoch], train_fscore, val_loss_epoch[epoch], val_fscore
            )
        )

    print("Best Val Fscore: {:.4f} at epoch: {}".format(max_fscore, best_epoch))

    # "Test Phase"
    ######### MODEL TEST ####################
    encoder.eval()
    classifier.eval()

    testloader = torch.utils.data.DataLoader(testset, batch_size=50, shuffle=False)

    total_size = 0
    running_loss = 0.0
    actual_labels = []
    pred_labels = []

    best_model_sd = torch.load(save_path)
    net.load_state_dict(best_model_sd)

    for data in testloader:
        with torch.no_grad():

            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = Variable(inputs).float()
            labels = Variable(labels).long()

            if encoder_type == EncoderType.CPCENC:
                features = encoder.predict_features(inputs)
            else:
                features = encoder(inputs)
            outputs = classifier(features)

            _, predicted = torch.max(outputs.data, 1)

            loss = loss_fn(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            actual_labels.extend(labels.cpu().data.numpy())
            pred_labels.extend(predicted.cpu().data.numpy())
            total_size += inputs.size(0)

    test_fscore = f1_score(actual_labels, pred_labels, average="macro")
    test_loss = running_loss / total_size

    print("Test Loss: {:.4f}, Test Fscore: {:.4f}".format(test_loss, test_fscore))

    return {
        "test_fscore": test_fscore,
        "test_loss": test_loss,
        "best_val_fscore": max_fscore,
        "best_epoch": best_epoch,
        "train_loss": np.array(train_loss_epoch),
        "val_loss": np.array(val_loss_epoch),
    }


@app.command()
def main(config_filepath: str = typer.Option(...)):

    # Load the YAML file into an OmegaConf configuration
    exp_config = omegaconf.OmegaConf.load(config_filepath)
    seeds = exp_config["seeds"]
    shots = exp_config["shots"]
    working_dir = exp_config["working_dir"]

    os.makedirs(working_dir, exist_ok=True)
    results = {}

    for shot in shots:
        for seed in seeds:
            save_path = os.path.join(
                working_dir,
                "_".join(["seed", str(seed), "shot", str(shot), "best_model.pkl"]),
            )
            exp_config["save_path"] = save_path
            exp_config["seed"] = seed
            exp_config["shot"] = shot
            results[(shot, seed)] = fsl(exp_config)

    # Persist per-(shot, seed) metrics. The pipeline scripts and the README
    # point users at this file for the final numbers.
    metrics_path = os.path.join(working_dir, "metrics.joblib")
    joblib.dump(
        {
            "per_run": results,
            "config": omegaconf.OmegaConf.to_container(exp_config, resolve=True),
        },
        metrics_path,
    )

    print("")
    print("Mean test macro-F1 over seeds, per shot count:")
    for shot in shots:
        vals = [results[(shot, sd)]["test_fscore"] for sd in seeds]
        print("  K = {:<4d} {:.4f}  (n = {} seeds)".format(shot, float(np.mean(vals)), len(vals)))
    print("")
    print(f"Metrics written to {metrics_path}")

    # Drop the per-run checkpoints (large, not needed downstream) but keep
    # the metrics file itself.
    for fname in os.listdir(working_dir):
        if fname.endswith("best_model.pkl"):
            os.remove(os.path.join(working_dir, fname))


if __name__ == "__main__":
    app()
