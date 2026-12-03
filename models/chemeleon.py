import numpy as np
import torch
from torch import nn 
from torch.utils.data import DataLoader, Dataset
from chemprop import featurizers
from models.readouts import build_readout
from chemprop import data, models, featurizers, nn as chemprop_nn

class ChempropBatchLoader:
    """Because CheMeleon does not use conformers, we need to make a different batch loader"""
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for batch in self.loader:
            yield {
                "bmg": batch.bmg,
                "V_d": batch.V_d,
                "y": batch.Y,
            }

    def __len__(self):
        return len(self.loader)


class CheMeleonModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.chemeleon_mp = torch.load("chemeleon_mp.pt", weights_only=True)    
        
        self.encoder = chemprop_nn.BondMessagePassing(**self.chemeleon_mp['hyper_parameters'])
        self.encoder.load_state_dict(self.chemeleon_mp['state_dict'])
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
        self.agg = chemprop_nn.MeanAggregation()
        #self.encoder.set_grad_checkpointing(not cfg.freeze_encoder)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.output_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        smiles_column = 'SMILES'
        target_columns = targets if isinstance(targets, list) else [targets]
        smis = frame.loc[:, smiles_column].values
        ys = frame.loc[:, target_columns].values
        datapoints = [data.MoleculeDatapoint.from_smi(smi, y) for smi, y in zip(smis, ys)]
        dataset = data.MoleculeDataset(datapoints, self.featurizer)

        loader = data.build_dataloader(dataset, 
                                       batch_size=batch_size, 
                                       num_workers=0, 
                                       shuffle=shuffle)
        return ChempropBatchLoader(loader)



    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        graph = batch["bmg"]
        graph.to(self.device)

        atom_embeddings = self.encoder(graph, batch["V_d"])
        molecule_embedding = self.agg(atom_embeddings, graph.batch)
        return self.readout(molecule_embedding)  
