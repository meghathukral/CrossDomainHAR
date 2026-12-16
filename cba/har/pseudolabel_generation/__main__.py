import numpy as np
from cba.har.dataset import MyDataset
import typer
import torch
from torch.autograd import Variable
from typing import Any
from torch.nn import functional as F
from cba.har.utils.utils import *
from cba.har.utils.types import EncoderType
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import omegaconf
import socket 
import os 
from cba.har.models.encoder import Encoder
from cba.har.models.classifier import Classifier
from cba.har.models.net import Net
from sklearn.decomposition import PCA
import sklearn.metrics as metrics
import pandas as pd 
import paths


app = typer.Typer(pretty_exceptions_show_locals=False)

def get_representations_y_for_dataset(dataset, encoder_type, net, device):
  

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=50, shuffle=False, drop_last=False
    )
    net.eval()
    features_all = []
    probs_all = []
    for X, y in loader:
        X = Variable(X).float()
      

        X = X.to(device)
        y = y.to(device)
        net = net.to(device)

        with torch.no_grad():
            
            if encoder_type == EncoderType.CPCENC:
                features = net.model[0].predict_features(X)
            else:
                features = net.model[0](X)
                
            logits = net.model[1](features)
            probs = F.softmax(logits, dim=1)
            probs += 1e-6

            # to take care of window size issue
            probs = probs[:, None, :].repeat(1, dataset.sliding_window_length, 1)
            probs_all.append(probs)

            features_all.append(features)

    representations = torch.cat(features_all, dim=0)

    probs_all = torch.cat(probs_all, dim=0).cpu()
    y = probs_all[:, -1, :]

    return representations.cpu().detach().numpy(), y


def get_target_filepath(base, target, fold):
    fold = str(fold)
    target_dir = os.path.join(paths.data_root(), target, "all_data", base + "_scaler")
    
    if target=="hhar":
        target_filename = "hhar_watch_sr_50_fold_{}.joblib".format(fold)
        
    elif target=="mhealth":
        target_filename = "mhealth_3_sr_50_fold_{}.joblib".format(fold)
        
    elif target=="mobiact":
        target_filename = "mobiactv2_6_sr_50_fold_{}.joblib".format(fold)
    
    elif target=="motionsense":
        target_filename = "motionsense_3_sr_50_fold_{}.joblib".format(fold)
    
    elif target=="myogym":
        target_filename = "myogym_3_sr_50_fold_{}.joblib".format(fold)
    
    elif target=="pamap":
        target_filename = "pamap2_3_sr_50_fold_{}.joblib".format(fold)
    
    elif target=="rwhar":
        target_filename = "rwhar_3_sr_50_fold_{}.joblib".format(fold)
        
    target_data_filepath = os.path.join(target_dir, target_filename)
    
    return target_data_filepath

def get_base_classes(base):
    if base=="hhar":
        num_of_classes = 6
        
    elif base=="mhealth":
        num_of_classes = 13
        
    elif base=="mobiact":
        num_of_classes = 11
    
    elif base=="motionsense":
        num_of_classes = 6
    
    elif base=="myogym":
        num_of_classes = 31
    
    elif base=="pamap":
        num_of_classes = 12
    
    elif base=="rwhar":
        num_of_classes = 8
        
    return num_of_classes


def load_data(target_data_filepath):
    
    trainset = MyDataset(filepath=target_data_filepath, phase='train')
    testset = MyDataset( filepath=target_data_filepath,phase='test')
    valset = MyDataset( filepath=target_data_filepath,phase='val')

    
    print("Train Dataset :",trainset.X.shape, trainset.y.shape)

    print("Test Dataset :",testset.X.shape, testset.y.shape)
    
    print("val Dataset :",valset.X.shape, valset.y.shape)
        
    return trainset, testset, valset

def get_embedding_load_path( base, target, experiment, embedding_load_name):
   
    root = paths.model_root()
    if experiment =="self_training":    
        model_dir = os.path.join(root, experiment,  "{}_{}".format(base, target))
        output = os.path.join(model_dir, embedding_load_name, "student_model_best.pkl")
    if experiment =="cpc" or experiment =="simclr": 
        
        model_dir = os.path.join(root, experiment, "hyperparam", base)
        
        output = os.path.join(model_dir, embedding_load_name, "teacher_model_best.pkl")
        
    if experiment =="naive": 
        
        model_dir = os.path.join(root, "sup")
        
        output = os.path.join(model_dir, embedding_load_name, "teacher_model_best.pkl")
    
    return output

def visualize_rep(embeddings,labels, base, target, experiment):
    pca = PCA(n_components=0.95)
    embeddings = pca.fit_transform(embeddings)
    
    tsne = TSNE(n_components=2, init="pca")
    embeddings_2d = tsne.fit_transform(embeddings)
    
    
    plt.figure(figsize=(10, 6))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],  c=labels, cmap='tab10')
    plt.title('2D Visualization of High-Dimensional Embeddings')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    
    save_name = os.path.join("viz", "{}_{}_{}.png".format(base,target,experiment))
    plt.savefig(save_name)
    
    
def visualize_rep_wpseudo(embeddings,actual_labels, pseudo_labels, base, target, experiment):
    
    pca = PCA(n_components=0.95)
    embeddings = pca.fit_transform(embeddings)
    
    tsne = TSNE(n_components=2, init="pca", random_state=42, learning_rate='auto')
    embeddings_2d = tsne.fit_transform(embeddings)
    
    actual_labels = np.random.randint(0, 3, 100)  # Assuming three classes: 0, 1, 2
    pseudo_labels = np.random.randint(0, 3, 100)  # Generated by your encoder

    # Visualization
    plt.figure(figsize=(10, 6))

    # Plot actual labels
    for i in range(3):  # Loop over each class
        idx = actual_labels == i
        plt.scatter(embeddings_2d[idx], actual_labels[idx], label=f'Actual Class {i}')

    # Overlay pseudo-labels using different markers
    marker_types = ['x', '+', '1']  # Different marker for each pseudo-class
    for i in range(3):
        idx = pseudo_labels == i
        plt.scatter(embeddings_2d[idx], pseudo_labels[idx], marker=marker_types[i], alpha=0.5, label=f'Pseudo Class {i}')

    plt.title('Actual vs. Pseudo Labels')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.show()

@app.command()
def main(config_filepath: str = typer.Option(...)):
    # Load the YAML file into an OmegaConf configuration
    exp_config = omegaconf.OmegaConf.load(config_filepath)
    set_all_seeds(42)
    

    num_of_features = exp_config["num_of_features"]
    embedding_dim = exp_config["embedding_dim"]
    num_of_epochs = exp_config["num_of_epochs"]
    enc_type = EncoderType[exp_config["enc_type"]]
    target = exp_config["target"]
    base = exp_config["base"]
    fold = 0
    experiment = exp_config["experiment"]
    embedding_load_name =  exp_config["embedding_load_name"]
    
    target_data_filepath = get_target_filepath(base,target, fold)
    
    
    trainset, valset, testset = load_data(target_data_filepath)
    
    num_of_classes = get_base_classes(base)
    
    classifier_embedding_dim=128
    additional_params={ }
    if enc_type =="CPCENC":
        num_steps=int(embedding_load_name.split("_")[8])
        classifier_embedding_dim = classifier_embedding_dim *2
        print("num steps", num_steps)
        additional_params={ "num_steps_prediction":num_steps}
    
    enc_type =EncoderType(enc_type)
    
    
    encoder = Encoder(
    num_of_features=num_of_features,
    embedding_dim=embedding_dim,
    encoder_type=enc_type,
    additional_params=additional_params
    
    )

    classifier = Classifier(embedding_dim=classifier_embedding_dim, num_of_classes=num_of_classes,
                            encoder_type=enc_type)
    
    net = Net([encoder, classifier])
    
    
    embedding_load_path = get_embedding_load_path( base, target, experiment, embedding_load_name)
    
    print(embedding_load_path)
    
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:4"
        
        
    print(device)
    
    load(net, embedding_load_path, classifier=True, device=device)
    

    
    rep, pseudo = get_representations_y_for_dataset(testset, enc_type, net, device)
    
    if enc_type == EncoderType.CONVOLUTION:
        
        rep = torch.from_numpy(rep)
        rep = F.max_pool1d(rep, kernel_size=rep.shape[2]).squeeze(2)
        rep= rep.detach().cpu().numpy()
        
        
    elif enc_type == EncoderType.RECURRENT:
        rep = rep[:, -1, :]
        rep = rep.reshape(-1, embedding_dim)

    elif enc_type == EncoderType.CONVRECURRENT:
        rep = rep[:, -1, :]
        rep = rep.reshape(-1, embedding_dim)

    elif enc_type == EncoderType.CPCENC:
        
        rep = rep[:, -1, :]
       
        rep = rep.reshape(-1, embedding_dim*2)
        
    print(np.unique(np.argmax(pseudo, axis=1)))
    # visualize_rep(rep, testset.y, base, target, experiment)
    # visualize_rep(rep, np.argmax(pseudo, axis=1), base, target, experiment)
    

    
    # visualize_rep(testset.X.reshape(-1, 50*3), testset.y, base, target, "before")
    # visualize_rep(rep, testset.y, base, target, experiment)
    
    AMI = metrics.adjusted_mutual_info_score(testset.y, np.argmax(pseudo, axis=1))
    print("AMI ", AMI)
    
    NMI= metrics.normalized_mutual_info_score(testset.y,np.argmax(pseudo, axis=1))
    print("NMI ", NMI)
    
    Homogenity = metrics.homogeneity_score(testset.y, np.argmax(pseudo, axis=1))
    print("Homogenity ", Homogenity)
    
    Completeness =  metrics.completeness_score(testset.y,np.argmax(pseudo, axis=1))
    print("Completeness", Completeness)
    
    Silhouette = metrics.silhouette_score(testset.X.reshape(-1,50*3), np.argmax(pseudo, axis=1), metric='euclidean')
    print("Silhouette", Silhouette )
    
    metrics_dict = {
        "AMI": AMI,
        "MNI": NMI,
        "Homogenity":Homogenity,
        "Completeness": Completeness,
        "Silhouette": Silhouette
        
    }
    
    df = pd.DataFrame(metrics_dict)

    save_path = os.path.join("viz", "{}_{}_{}.png".format(base, target, experiment))
    df.to_csv(save_path, index=False)

if __name__ == "__main__":
    app()
