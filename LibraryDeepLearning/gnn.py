import torch
from torch import Tensor
from torch_geometric.data import Data
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


sequences = [
    "ACGT",
    "ACTT",
    "AGGT"
]


# (seq1,pos1,seq2,pos2,score)

primary_library = [
    (0, 2, 1, 2, 0.90),
    (0, 2, 2, 2, 0.85),
    (1, 1, 2, 1, 0.88)
]


# Libreria extendida = función objetivo

extended_library = [
    # node1 node2 score
    (4,8,0.95),
    (3,12,0.70),
    (2,10,0.85)
]

pairs = torch.tensor([
    [4,8],
    [3,12],
    [2,10]
])

targets = torch.tensor([
    0.95,
    0.70,
    0.85
])



AA = "ACDEFGHIKLMNPQRSTVWY"

def aa_encoding(residue):

    x = torch.zeros(len(AA))

    if residue in AA:
        x[AA.index(residue)] = 1

    return x


def build_graph(sequences, primary_library):

    node_map = {}
    features = []

    node_id = 0

    for seq_id, seq in enumerate(sequences):

        L = len(seq)

        for pos, aa in enumerate(seq):

            node_map[(seq_id, pos)] = node_id

            feat = torch.cat(
                [
                    aa_encoding(aa),
                    torch.tensor([pos / L])
                ]
            )

            features.append(feat)

            node_id += 1

    edge_index = []
    edge_attr = []

    #
    # Aristas secuenciales
    #

    for seq_id, seq in enumerate(sequences):

        for pos in range(len(seq)-1):

            u = node_map[(seq_id,pos)]
            v = node_map[(seq_id,pos+1)]

            edge_index.extend([
                [u,v],
                [v,u]
            ])

            edge_attr.extend([
                [1.0,0.0],
                [1.0,0.0]
            ])

    #
    # Aristas biblioteca primaria
    #

    for s1,p1,s2,p2,score in primary_library:

        u = node_map[(s1,p1)]
        v = node_map[(s2,p2)]

        edge_index.extend([
            [u,v],
            [v,u]
        ])

        edge_attr.extend([
            [score,1.0],
            [score,1.0]
        ])

    return Data(
        x=torch.stack(features),
        edge_index=torch.tensor(edge_index).t().contiguous(),
        edge_attr=torch.tensor(edge_attr)
    ), node_map


graph, node_map = build_graph(
    sequences,
    primary_library
)

class AlignmentGNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.gat1 = GATConv(
            in_channels=21,
            out_channels=64,
            heads=4
        )

        self.gat2 = GATConv(
            in_channels=64*4,
            out_channels=64,
            heads=1
        )

    def forward(self, data):

        h = self.gat1(
            data.x,
            data.edge_index
        )

        h = F.relu(h)

        h = self.gat2(
            h,
            data.edge_index
        )

        return h



class EdgeDecoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.mlp = nn.Sequential(

            nn.Linear(128,64),
            nn.ReLU(),

            nn.Linear(64,32),
            nn.ReLU(),

            nn.Linear(32,1)
        )

    def forward(self, z, edge_pairs):

        h1 = z[edge_pairs[:,0]]
        h2 = z[edge_pairs[:,1]]

        x = torch.cat([h1,h2], dim=1)

        return self.mlp(x)


class ConsistencyPredictor(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = AlignmentGNN()
        self.decoder = EdgeDecoder()

    def forward(self, graph, pairs):

        z = self.encoder(graph)

        score = self.decoder(
            z,
            pairs
        )

        return score

        

def Library_Training():

    model = ConsistencyPredictor()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    criterion = nn.MSELoss()

    for epoch in range(100):

        model.train()

        optimizer.zero_grad()

        pred = model(
            graph,
            pairs
        ).squeeze()

        loss = criterion(
            pred,
            targets
        )

        loss.backward()

        optimizer.step()

        print(
            epoch,
            loss.item()
        )

if __name__ == "__main__":
    Library_Training()