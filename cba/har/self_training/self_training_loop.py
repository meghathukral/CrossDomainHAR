""" This script is based on https://github.com/cpphoo/STARTUP """



from typing import List, Any, Tuple
import torch
import copy
from torch.autograd import Variable
from torch import nn
import os
from cba.har.utils.utils import *
from torch.nn import functional as F
import sys
from torch.optim.lr_scheduler import ReduceLROnPlateau

from cba.har.transformations import *
import copy
import numpy as np

# `train.report({...})` is a no-op stand-in for the optional ray.tune
# integration used during hyperparameter search; the public release does
# not depend on ray.
class _NoOpReporter:
    @staticmethod
    def report(metrics):
        return
train = _NoOpReporter


def loop_over_all_epochs(
    target_dataloaders: List,
    num_of_epochs: int,
    learning_rate: float,
    weight_decay: float,
    net: nn.Module,
    device: str,
    phase: str,
    model_save_path,
    base_dataloaders: List,
    base_data_filepath,
    simclr_head,
    sim_weight: float,
    kl_weight: float,
) -> dict:

    if phase == "train":
        optimizer = define_optimizer([net, simclr_head], learning_rate, weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, "min")

        train_epoch_losses = []
        val_epoch_losses = []

        # BASE CE LOSS
        train_epoch_base_losses = []
        val_epoch_base_losses = []

        # DL LOSS
        train_epoch_dl_losses = []
        val_epoch_dl_losses = []

        # SIM LOSS
        train_epoch_sim_losses = []
        val_epoch_sim_losses = []

        min_val_loss = 100.0
        for epoch in range(num_of_epochs):

            print("Optimiser params group", optimizer.param_groups[0]["lr"])
            print("Epoch", epoch)
            print(
                f"Phase {phase} Target Dataloader  {len(target_dataloaders[0])}, Base Dataloader {len(base_dataloaders[0])}"
            )

            net.train()

            if simclr_head is not None:
                simclr_head.train()

            (
                train_running_loss,
                train_running_base_loss,
                train_running_dl_loss,
                train_running_sim_loss,
                train_dataset_size,
                train_running_loss_no_wt,
            ) = loop_over_all_datapoints(
                target_dataloader=target_dataloaders[0],
                device=device,
                net=net,
                phase="train",
                base_dataloader=base_dataloaders[0],
                simclr_head=simclr_head,
                sim_weight=sim_weight,
                kl_weight=kl_weight,
                optimizer=optimizer,
            )

            train_epoch_loss = train_running_loss / train_dataset_size
            train_epoch_loss_no_wt = train_running_loss_no_wt / train_dataset_size
            train_epoch_base_loss = train_running_base_loss / train_dataset_size
            train_epoch_dl_loss = train_running_dl_loss / train_dataset_size
            train_epoch_sim_loss = train_running_sim_loss / train_dataset_size

            train_epoch_losses.append(train_epoch_loss)
            train_epoch_base_losses.append(train_epoch_base_loss)
            train_epoch_dl_losses.append(train_epoch_dl_loss)
            train_epoch_sim_losses.append(train_epoch_sim_loss)

            # print("{} Total Loss: {:.4f} , Base CE Loss:{:.4f},  KL Divergence Loss:{:.4f}, SimCLR Loss:{:.4f},"\
            #     .format("train", train_epoch_loss, train_epoch_base_loss, train_epoch_dl_loss, train_epoch_sim_loss))
            # print(f"Phase Val Target Dataloader  {len(dataloader[1])}, Base Dataloader {len(base_dataloaders[1])}")

            net.eval()

            if simclr_head is not None:
                simclr_head.eval()

            (
                val_running_loss,
                val_running_base_loss,
                val_running_dl_loss,
                val_running_sim_loss,
                val_dataset_size,
                val_running_loss_no_wt,
            ) = loop_over_all_datapoints(
                target_dataloader=target_dataloaders[1],
                device=device,
                net=net,
                phase="val",
                base_dataloader=base_dataloaders[1],
                simclr_head=simclr_head,
                sim_weight=sim_weight,
                kl_weight=kl_weight,
                optimizer=optimizer,
            )

            val_epoch_loss = val_running_loss / val_dataset_size
            val_epoch_loss_no_wt = val_running_loss_no_wt / val_dataset_size

            val_epoch_base_loss = val_running_base_loss / val_dataset_size
            val_epoch_dl_loss = val_running_dl_loss / val_dataset_size
            val_epoch_sim_loss = val_running_sim_loss / val_dataset_size

            scheduler.step(val_epoch_loss)
            train.report(
            {
                'training_iteration':epoch, 
                'train_loss':train_epoch_loss, 
                'train_loss_no_wt':train_epoch_loss_no_wt, 
                'train_ce_loss':train_epoch_base_loss, 
                'train_kl_loss':train_epoch_dl_loss, 
                'train_sim_loss':train_epoch_sim_loss, 
                'val_loss':val_epoch_loss, 
                'val_loss_no_wt':val_epoch_loss_no_wt, 
                'val_ce_loss':val_epoch_base_loss, 
                'val_kl_loss': val_epoch_dl_loss, 
                'val_sim_loss':val_epoch_sim_loss, 
            }
            )
            ## SAVE THE BEST MODEL
            if val_epoch_loss <= min_val_loss:
                path = os.path.join(model_save_path, "student_model_best.pkl")
                save(net, optimizer, epoch, path, base_data_filepath)

                path = os.path.join(
                    model_save_path, "simclrhead_student_model_best.pkl"
                )
                torch.save(simclr_head.state_dict(), path)

                min_val_loss = val_epoch_loss

            val_epoch_losses.append(val_epoch_loss)
            val_epoch_base_losses.append(val_epoch_base_loss)
            val_epoch_dl_losses.append(val_epoch_dl_loss)
            val_epoch_sim_losses.append(val_epoch_sim_loss)

            print("{} Total Loss: {:.4f} , Base CE Loss:{:.4f},  KL Divergence Loss:{:.4f}, SimCLR Loss:{:.4f},"\
                .format("val", val_epoch_loss, val_epoch_base_loss, val_epoch_dl_loss, val_epoch_sim_loss))

        loss = {
            "Total train loss": train_epoch_losses,
            "Total val loss": val_epoch_losses,
            "Train base loss": train_epoch_base_losses,
            "Val base loss": val_epoch_base_losses,
            "Train KL loss": train_epoch_dl_losses,
            "Val KL loss": val_epoch_dl_losses,
            "Train SimCLR loss": train_epoch_sim_losses,
            "Val SimCLR loss": val_epoch_sim_losses,
        }

    else:
        # load net with best params
        load(
            net,
            os.path.join(model_save_path, "student_model_best.pkl"),
            encoder=True,
            classifier=True,
        )

        # load simclr head with best params
        if simclr_head is not None:
            path = os.path.join(model_save_path, "simclrhead_student_model_best.pkl")
            sd = torch.load(path, map_location=device)
            simclr_head.load_state_dict(sd)

        # print(f"Phase {phase} Target Dataloader  {len(dataloader[0])}, Base Dataloader {len(base_dataloaders[0])}")

        net.eval()
        if simclr_head is not None:
            simclr_head.eval()
        (
            test_loss,
            test_base_loss,
            test_dl_loss,
            test_sim_loss,
            test_dataset_size,
            test_loss_no_wt,
        ) = loop_over_all_datapoints(
            target_dataloader=target_dataloaders[0],
            device=device,
            net=net,
            phase="test",
            base_dataloader=base_dataloaders[0],
            simclr_head=simclr_head,
            sim_weight=sim_weight,
            kl_weight=kl_weight,
        )

        loss = {
            "Test total loss": test_loss / test_dataset_size,
            "Test base loss": test_base_loss / test_dataset_size,
            "Test KL loss": test_dl_loss / test_dataset_size,
            "Test SimCLR loss": test_sim_loss / test_dataset_size,
        }

    return loss


# TODO: change name
def loop_over_all_datapoints(
    target_dataloader: Any,
    device: str,
    net: Any,
    phase: str,
    base_dataloader: Any,
    simclr_head: Any,
    sim_weight: float,
    kl_weight: float,
    optimizer: Any = None,
):
    running_loss = 0.0
    running_loss_no_wt = 0.0
    total_size = 0
    running_base_loss = 0.0
    running_sim_loss = 0.0
    running_dl_loss = 0.0

    base_loader_iter = iter(base_dataloader)
    distillation_loss_criteria = nn.KLDivLoss(reduction="batchmean")
    base_loss_criteria = nn.CrossEntropyLoss()

    for i, (X_target, y_target) in enumerate(target_dataloader):

        # y target - pseduolabel generated from teacher model
        X_target = Variable(X_target).float()
        y_target = Variable(y_target).type(torch.float32)  # note

        X_target = X_target.to(device)
        y_target = y_target.to(device)

        if phase == "train":
            optimizer.zero_grad()

        with torch.set_grad_enabled(phase == "train"):

            try:
                X_base, y_base = next(base_loader_iter)
            except StopIteration:
                base_loader_iter = iter(base_dataloader)
                X_base, y_base = next(base_loader_iter)

            X_base = Variable(X_base).float()
            y_base = Variable(y_base).type(torch.LongTensor)  # note

            X_base = X_base.to(device)
            y_base = y_base.to(device)

            logits_base = net(X_base)

            ## LOSS 1
            loss_on_base = base_loss_criteria(logits_base, y_base)

            X_target_copy = copy.deepcopy(X_target.detach().cpu().numpy())

            ## apply strong augmentation

            X_strong = Variable(
                torch.tensor(
                    negate_transform_vectorized(
                        rotation_transform_vectorized(
                            noise_transform_vectorized(X_target_copy)
                        )
                    )
                )
            ).float()

            X_strong = X_strong.to(device)

            ## logits on strongly augmented data. This is for consistency regularization

            logits_target = net(X_strong)
            log_prob_target = F.log_softmax(logits_target, dim=1)

            ## LOSS 2

            dl_loss = distillation_loss_criteria(log_prob_target, y_target) * kl_weight

            dl_loss_no_wt = distillation_loss_criteria(log_prob_target, y_target)

            loss = loss_on_base + dl_loss
            ########### self supervised loss ########

            transformation_list = [
                "noise_transform_vectorized",
                "scaling_transform_vectorized",
                "rotation_transform_vectorized",
                "negate_transform_vectorized",
                "time_flip_transform_vectorized",
                "channel_shuffle_transform_vectorized",
                "time_segment_permutation_transform_improved",
                "time_warp_transform_improved",
            ]
            ## do permutation instead of choice
            selected_transformations = np.random.permutation(transformation_list)[:2]

            X_t1 = Variable(
                torch.tensor(eval(selected_transformations[0])(X_target_copy))
            ).float()
            X_t2 = Variable(
                torch.tensor(eval(selected_transformations[1])(X_target_copy))
            ).float()

            X_t1 = X_t1.to(device)
            X_t2 = X_t2.to(device)

            ## pass the transformed data through encoder of net which net.model[0]

            logits_t1 = net.model[0](X_t1)
            logits_t2 = net.model[0](X_t2)

            ## project the logist using simclr head
            simclr_t1 = simclr_head(logits_t1)
            simclr_t2 = simclr_head(logits_t2)

            ## LOSS 3
            sim_loss = simclr_head.loss(simclr_t1, simclr_t2) * sim_weight

            sim_loss_no_wt = simclr_head.loss(simclr_t1, simclr_t2)

            # TOTAL LOSS
            loss += sim_loss

            loss_no_wt = loss_on_base + sim_loss_no_wt + dl_loss_no_wt

            if phase == "train":
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * X_target.size(0)
        running_loss_no_wt += loss_no_wt.item() * X_target.size(0)
        running_base_loss += loss_on_base.item() * X_target.size(0)
        running_dl_loss += dl_loss.item() * X_target.size(0)
        running_sim_loss += sim_loss.item() * X_target.size(0)

        total_size += X_target.size(0)

    return (
        running_loss,
        running_base_loss,
        running_dl_loss,
        running_sim_loss,
        total_size,
        running_loss_no_wt,
    )
