#!/usr/bin/env python3

import argparse
import sys
import os
import numpy as np
import math
import random
from argparse import ArgumentTypeError as err
from pathlib import Path
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import Linear, Bilinear
from torch.nn import ReLU, ELU, Sigmoid, Tanh, Softmax
from torch.nn import Module
from torch.optim import SGD, Adam
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import TensorDataset
from sklearn.metrics import mean_squared_error
from torch.nn.init import xavier_uniform_
from torch.utils.data import random_split
from typing import List
from enum import Enum


# Types
class LayerType(Enum):
    Linear = 'linear'
    Bilinear = 'bilinear'
    Dropout = 'dropout'

    def __str__(self):
        return self.value

class LayerActivation(Enum):
    ReLU = 'relu'
    ELU = 'elu'
    Sigmoid = 'sigmoid'
    Tanh = 'tanh'
    Softmax = 'softmax'

    def __str__(self):
        return self.value


# Define default parameters
Debug = False
# Training parameters
BatchSize = 50 # Define data loading step
Epochs = 400 # Define number of training epochs
Random = False
RandomDropScoreEntries = True # ¿Random null entries?
RandomDropScoreEntriesProbability = 1.0  # Random null entries probability
NeuralNetworkDropProbability = 0.05
LearningRate =  1e-3
Momentum = 0.9

# Global variables
Sequences = []
Library = []
LibraryHeader = ''
LibraryFooter = ''
LibraryEntries4_5 = ''
#Library = np.array([],ndmin=2, dtype=[('Seq1', 'i4'), ('Seq2', 'i4'), ('Col1', 'i4'), ('Col2', 'i4'), ('Const1', 'c'), ('Const2', 'c'), ('Score', 'i4')])
#Library = np.empty(shape=[1,7],dtype=int)
MaxLibrary = []
LibraryNormalized = True
LibrarySorted = True

# Deep Neuronal Network
DArchAutoencoder = 'autoencoder'
DArchMLP ='mlp'
DArchGeneric = 'generic'
DNN_Architecture = DArchMLP
DNN_Dataloader = None
DNN_Model = None
DNN_Device = None
DNN_Optimizer = None
DNN_Criterion = None
DOptimizerSGD = 'sgd'
DOptimizerAdam = 'adam'
OptimizerType =  DOptimizerSGD
Inputs = 6 # Seq1, Seq2, Col1, Col2, Res1, Res2
Outputs = 1 # Consistency Score

# Autoencoder
Replicated_Entries = 0
Replicated_Columns = None
Score_Columns = [6]

# MLP Neuronal Network
MLP_Layer1_in = Inputs *2
MLP_Layer2_in = Inputs

# Generic Neuronal Network
Layers_Size = [ ]
Layers_Dropout = [ ]
Layers_Types = [ ]
Layers_Activation = [ ]


@dataclass
class Sequence:
    Name: str
    Length: int
    Seq: str

    def print(self) -> None:
        print('\tSequence:', self.Name, 'Length:', self.Length, '->', self.Seq, sep='\t')


def LoadConsistencyLibrary(Filename) -> np.array:
    global Sequences, LibraryHeader, LibraryFooter, LibraryEntries4_5

    LibraryEntries4_5 = None
    Sequences = []
    Library = []

    # Proces file
    with open(Filename) as file:
        if Debug: print("\nConsistency Library (",Filename,"):")

        # Read Foramt
        LibraryHeader = file.readline()

        # Read number sequences.
        seqn = int(file.readline())
        if Debug: print('\tSequences number:',seqn)

        # Read sequences.
        for seq in range(seqn):
            line = file.readline()
            fields = line.split()
            Sequences.append(Sequence(fields[0], int(fields[1]), fields[2]))
            if Debug: Sequences[seq].print()

        # Read library entries
        Entries = 0
        line = file.readline()
        while line and line[0]!='!':
            if (line[0]=='#'):
                # Process Pair
                pairs = line[1:].split()
                seq1 = int(pairs[0])
                seq2 = int(pairs[1])
                if Debug: print('\tProcessing pair (',seq1,',',seq2,')')

                # read library entries
                line = file.readline()
                while line and line[0]!='#' and line[0]!='!':
                    #if Debug: print('Processing line:',line, end='')
                    fields = line.split()
                    if LibraryEntries4_5==None:
                        LibraryEntries4_5 = fields[3] + '\t' + fields[4]
                    col1 = int(fields[0])
                    col2 = int(fields[1])
                    const1 = ord(Sequences[seq1-1].Seq[col1-1])
                    const2 = ord(Sequences[seq2-1].Seq[col2-1])
                    score = int(fields[2])
                    Library.append(tuple([seq1, seq2, col1, col2, const1, const2, score]))
                    Entries += 1
                    #if Debug: print('\tEntry:',seq1, seq2, col1, col2, const1, const2, score)
                    line = file.readline()

        LibraryFooter = line
        line = file.readline()
        while line:
            LibraryFooter += line
            line = file.readline()

        if LibrarySorted:
            Library.sort(key=lambda tup: (tup[2], tup[3]))

        if Debug: print("\tProcessed",Entries,'entries.')
        if Debug: print('\tLibrary',Library[0:3])

        return Library


def SaveConsistencyLibrary(Filename, library) -> None:
    global Sequences, LibraryHeader, LibraryFooter, LibraryEntries4_5

    # Process file
    with open(Filename, 'w') as file:

        if Debug: print("\nWritting Consistency Library (",Filename,"):")
        #print('library:\n',library[0:10])
        sorted_library = sorted(library, key=lambda tup: (tup[0], tup[1]))
        #print('library sorted:\n',library[0:10])

        # Read Foramt
        file.write(LibraryHeader)

        # Write number sequences.
        file.write(str(len(Sequences))+'\n')
        if Debug: print('\tSequences number:',len(Sequences))

        # Wirte sequences.
        for seq in Sequences:
            file.write(seq.Name)
            file.write(' '+str(seq.Length))
            file.write(' '+seq.Seq+'\n')

        # Write library entries
        seq1 = 0
        seq2 = 0
        for lib in sorted_library:
            if (seq1!=lib[0] or seq2!=lib[1]):
                seq1 = lib[0]
                seq2 = lib[1]
                file.write('#'+ str(int(seq1)) + ' ' + str(int(seq2)) + '\n')

            file.write('\t' + str(int(lib[2])) + '\t' + str(int(lib[3])) + '\t' + str(int(lib[Inputs-1])) + '\t' + LibraryEntries4_5 + '\n')

        file.write(LibraryFooter)
        file.close()



def NormalizeLibrary(library) -> np.array:
    global MaxLibrary

    if Debug: print("\nNormalize Library:")
    #if Debug: print(Library[0:5])
    #Library = np.array(Library, dtype=float, ndmin=2)
    if Debug: print("\t",library[0:5])
    #NormLib = np.divide(library,[1,1,1,1,1,1,20])
    NormLib = library
    if Debug: print("\t Score/20:",NormLib[0])

    #if Debug: print('Max:',np.max(NormLib, axis = 0))
    #if Debug: print('Min:',np.min(NormLib, axis = 0))
    #if Debug: print('Mean:',np.mean(NormLib, axis = 0))

    MaxLibrary = np.max(NormLib, axis = 0)
    #if Debug: print("\t",MaxLibrary)
    NormLib = NormLib/MaxLibrary
    if Debug: print("\t Lib/Max:",NormLib[0])
    if False: NormLib = NormLib+np.array([-0.5]*(Inputs+Repicated_Entries))
    if Debug: print("\t Lib-0.5:",NormLib[0])

    return NormLib


def DesnormalizeLibrary(library) -> np.array:
    global MaxLibrary

    if Debug: print("\nNormalize Library:")
    if False:
        res_unorm = library-np.array([-0.5]*(Inputs+Repicated_Entries))
    else:
        res_unorm = library
    res_unorm = res_unorm*MaxLibrary

    return res_unorm


def LibraryReplicateEntries(library) -> np.array:
    global Replicated_Entries, Score_Columns, Replicated_Library, Replicated_Columns

    Replicated_Library = library
    if Replicated_Entries>0 :
        score_col = [row[6] for row in Replicated_Library]
        if Replicated_Columns == None:
            replicated_columns = random.sample(range(Inputs), Replicated_Entries)
        else:
            replicated_columns = Replicated_Columns
        #replicated_columns.sort()
        if True or Debug: print("Original Replicated_Columns:",replicated_columns)

        for col in range(Replicated_Entries):
            Replicated_Library = np.insert(Replicated_Library, replicated_columns[col]+col, score_col, axis=1)
            replicated_columns[col] += col

#        for col in range(Replicated_Entries):
#            Replicated_Library = np.insert(Replicated_Library, replicated_columns[col], score_col, axis=1)
#            #replicated_columns[col] = col

        Score_Columns = replicated_columns
        Score_Columns.append(Inputs+Replicated_Entries-1)

        if True or Debug: print("Replicated_Entries:",Replicated_Entries)
        if True or Debug: print("Replicated_Columns:",replicated_columns)
        if True or Debug: print("Replicated_Library:",Replicated_Library[0:10])
        if True or Debug: print("Score_Columns:",Score_Columns)

    return(Replicated_Library)


# dataset definition
class LybraryDataset(Dataset):
    # load the dataset
    def __init__(self, library):
        # load the csv file as a dataframe
        #df = read_csv(path, header=None)
        # store the inputs and outputs
        self.X = library[:,0:6].astype('float32')
        self.y = library[:,6].astype('float32')
        # ensure target has the right shape
        self.y = self.y.reshape((len(self.y), 1))

    # number of rows in the dataset
    def __len__(self):
        return len(self.X)

    # get a row at an index
    def __getitem__(self, idx):
        return [self.X[idx], self.y[idx]]

    # get indexes for train and test rows
    def get_splits(self, n_test=0.33):
        # determine sizes
        test_size = round(n_test * len(self.X))
        train_size = len(self.X) - test_size
        # calculate the split
        return random_split(self, [train_size, test_size])


class MirrorLybraryDataset(Dataset):
    # load the dataset
    def __init__(self, library):
        # store the inputs and outputs
        self.X = library.astype('float32')
        self.y = library.astype('float32')
        # ensure target has the right shape
        #self.y = self.y.reshape((len(self.y), 1))

    # number of rows in the dataset
    def __len__(self):
        return len(self.X)

    # get a row at an index
    def __getitem__(self, idx):
        return [self.X[idx], self.y[idx]]

    # get indexes for train and test rows
    def get_splits(self, n_test=0.33):
        # determine sizes
        test_size = round(n_test * len(self.X))
        train_size = len(self.X) - test_size
        # calculate the split
        return random_split(self, [train_size, test_size])

def SetTrainingData(data) -> None:
    global DNN_Dataloader, DNN_Architecture

    if DNN_Architecture == DArchAutoencoder:
        DNN_Dataset = MirrorLybraryDataset(data)
        DNN_Dataloader = DataLoader(DNN_Dataset, batch_size=BatchSize, shuffle=False)
    elif DNN_Architecture == DArchMLP or DNN_Architecture == DArchGeneric:
        DNN_Dataset = LybraryDataset(data)
        DNN_Dataloader = DataLoader(DNN_Dataset, batch_size=BatchSize, shuffle=False)
    else:
        print("Error: Uknown architecture", DNN_Architecture)


def InitDeepNeuronalNetwork() -> None:
    global DNN_Device, DNN_Architecture

    DNN_Device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if DNN_Architecture == DArchAutoencoder:
        CreateAutoencoderArchitecture()
    elif DNN_Architecture == DArchMLP:
        CreateMLPArchitecture()
    elif DNN_Architecture == DArchGeneric:
        CreateGenericArchitecture()
    else:
        print("Error: Uknown architecture", DNN_Architecture)


def CreateGenericArchitecture() -> None:
    global  DNN_Device, DNN_Criterion, DNN_Model, DNN_Optimizer, LearningRate, Inputs, Outputs, Layers_Activation, \
        Layers_Types, Layers_Size, Layers_Dropout

    if Debug: print('CreateGenericArchitecture()')

    Layer = nn.ModuleList()
    Activation = nn.ModuleList()

    # model definition
    class Generic(Module):
        # define model elements
        def __init__(self):
            super(Generic, self).__init__()
            self.input_size = Inputs
            self.output_size = Outputs
            layers: List[nn.Module] = []
            for l in range(len(Layers_Size)):
                if Debug: print('Create Layer',l,'de',len(Layers_Size),':',Layers_Dropout[l], Layers_Size[l], Layers_Types[l], Layers_Activation[l] )
                # Dropout
                if Layers_Dropout[l]>0:
                    layers.append(nn.Dropout(float(Layers_Dropout[l])))
                # Layer
                layer_inputs = Inputs if l==0 else int(Layers_Size[l-1])
                layer_outputs = Outputs if l==len(Layers_Size) else int(Layers_Size[l])
                if Debug: print('Layer Type:',Layers_Types[l],LayerType.Linear)
                if (Layers_Types[l]==LayerType.Linear):
                    Layer.append(Linear(layer_inputs, layer_outputs))
                elif (Layers_Types[l]==LayerType.Bilinear):
                    Layer.append(Bilinear(layer_inputs, layer_outputs))
                else: print("Error: Uknown layer", l, " type", Layers_Types[l])
                layers.append(Layer[l])

                # Acitvation
                if Debug: print("Activation:",Layers_Activation[l])
                if l<len(Layers_Size):
                    if (Layers_Activation[l]==LayerActivation.ReLU):
                        Activation.append(ReLU())
                    elif (Layers_Activation[l]==LayerActivation.ELU):
                        Activation.append(ELU())
                    elif (Layers_Activation[l]==LayerActivation.Sigmoid):
                        Activation.append(Sigmoid())
                    elif (Layers_Activation[l]==LayerActivation.Tanh):
                        Activation.append(Tanh())
                    elif (Layers_Activation[l]==LayerActivation.Softmax):
                        Activation.append(Softmax())
                    else: print("Error: Uknown activation layer ", l, " type", Layers_Activation[l])
                layers.append(Activation[l])

            self.layers: nn.Module = nn.Sequential(*layers)


        # forward propagate input
        def forward(self, X):
            return self.layers(X)
            for l in range(len(Layer)):
                X = Layer[l](X)
                if l<len(Layer):
                    X = Activation[l](X)

            return X

    DNN_Model = Generic().to(DNN_Device)
    if Debug: print(DNN_Model)
    DNN_Criterion = nn.MSELoss()
    InitOptimizer()


def CreateMLPArchitecture() -> None:
    # https://machinelearningmastery.com/pytorch-tutorial-develop-deep-learning-models/
    global DNN_Device, DNN_Criterion, DNN_Model, DNN_Optimizer, LearningRate, Inputs, Outputs, Layers_Size

    # model definition
    class MLP(Module):
        # define model elements
        def __init__(self, n_inputs):
            super(MLP, self).__init__()
            n_inputs = Inputs
            n_outputs = Outputs
            layer1_in = Layers_Size[0]
            layer2_in = Layers_Size[1]
            layer3_in = 1
            if len(Layers_Size)>2:
                layer3_in = Layers_Size[2]
            nn.Dropout(NeuralNetworkDropProbability)
            # input to first hidden layer
            self.hidden1 = Linear(n_inputs, layer1_in)
            xavier_uniform_(self.hidden1.weight)
            self.act1 = Sigmoid()
            # second hidden layer
            self.hidden2 = Linear(layer1_in, layer2_in)
            xavier_uniform_(self.hidden2.weight)
            self.act2 = Sigmoid()
            if len(Layers_Size)>2:
                # third hidden layer
                self.hidden3 = Linear(layer2_in, layer3_in)
                xavier_uniform_(self.hidden3.weight)
                self.act3 = Sigmoid()
            else:
                layer3_in = layer2_in
            # ouput hidden layer and output
            self.output = Linear(layer3_in, n_outputs)
            xavier_uniform_(self.output.weight)

        # forward propagate input
        def forward(self, X):
            # input to first hidden layer
            X = self.hidden1(X)
            X = self.act1(X)
            # second hidden layer
            X = self.hidden2(X)
            X = self.act2(X)
            # third hidden layer and output
            if len(Layers_Size)>2:
                X = self.hidden3(X)
                X = self.act3(X)
            X = self.output(X)
            return X

    DNN_Model = MLP(Inputs).to(DNN_Device)
    DNN_Criterion = nn.MSELoss()
    InitOptimizer()


def CreateAutoencoderArchitecture() -> None:
    global DNN_Device, DNN_Criterion, DNN_Model, DNN_Optimizer, LearningRate

    # Define model architecture and reconstruction loss
    n = 7 + Replicated_Entries
    d1 = int(n*1.5)  # for denoising AE (over-complete hidden layer)
    d2 = n + 2
    d1 = int(n*1.3)
    d2 = n - 2
    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                #nn.Dropout(NeuralNetworkDropProbability),
                nn.Linear(n, d1),
                nn.Tanh(),
                nn.Linear(d1, d2),
                nn.Tanh(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(d2, d1),
                nn.Tanh(),
                nn.Linear(d1, n),
                nn.Tanh(),
            )

        def forward(self, x):
            x = self.encoder(x)
            x = self.decoder(x)
            return x

    DNN_Model = Autoencoder().to(DNN_Device)
    DNN_Criterion = nn.MSELoss()
    InitOptimizer()


def CreateOriginalAutoencoderArchitecture() -> None:
    global DNN_Device, DNN_Criterion, DNN_Model, DNN_Optimizer, LearningRate

    # Define model architecture and reconstruction loss
    n = 7
    d = 5  # for denoising AE (over-complete hidden layer)

    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                #nn.Dropout(NeuralNetworkDropProbability),
                nn.Linear(n, d),
                nn.Tanh(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(d, n),
                nn.Tanh(),
            )

        def forward(self, x):
            x = self.encoder(x)
            x = self.decoder(x)
            return x

    DNN_Model = Autoencoder().to(DNN_Device)
    DNN_Criterion = nn.MSELoss()
    InitOptimizer()

def InitOptimizer() -> None:
    global OptimizerType, DNN_Model, DNN_Optimizer, LearningRate, Momentum

    if (OptimizerType == 'adam'):
        DNN_Optimizer = Adam(DNN_Model.parameters(), lr=LearningRate)
    elif (OptimizerType == 'sgd'):
        DNN_Optimizer = SGD(DNN_Model.parameters(), lr=LearningRate, momentum=Momentum)
    else:
        print("Error: Uknown optimizer type", OptimizerType)


def TrainNeuronalNetwork() -> None:
    # Train neuronal network
    global DNN_Architecture, DNN_Optimizer, DNN_Model, DNN_Dataloader, DNN_Criterion

    if Debug: print('\nTraining Neuronal Network:')
    DNN_Model.train()
    nn.Dropout(NeuralNetworkDropProbability)
    for epoch in range(Epochs):
        batch =1
        for data, result in DNN_Dataloader:
            # ===================forward=====================
            rows = data.size(dim=0)
            data_noise = data
            if RandomDropScoreEntries:
                if RandomDropScoreEntriesProbability<1.0:
                    indices = np.random.randint(0, rows, size=int(rows * RandomDropScoreEntriesProbability))
                else:
                    indices = range(0, rows)
                for col in range(Replicated_Entries+1):
                    data_noise[indices,Score_Columns[col]] = 0.5
            output = DNN_Model(data_noise.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
            loss = DNN_Criterion(output.float(), result.float())
            if (int((epoch)%100) == 0 or epoch==Epochs) and batch==2:
                mean_error = math.sqrt(mean_squared_error(output.detach().numpy(),result.detach().numpy()))
                i =0
                for d,o,r in zip(data.detach().numpy(),output.detach().numpy(),result.detach().numpy()):
                    df = [ '%.3f' % elem for elem in d ]
                    if DNN_Architecture == DArchAutoencoder:
                        out = ''
                        for col in range(Replicated_Entries+1):
                            out = out + "{:.3f}".format(o[Score_Columns[col]])
                            if col != Replicated_Entries:
                                out += ' '
                        print("{0}:{1}{2}-> Data:{3} Out:({4}) Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(epoch,batch,i,df,out,r[Score_Columns[0]],float(r[6]-o[6]),loss.item(),mean_error))
                    else:
                        print("{0}:{1}{2}-> Data:{3} Out:{4:.3f} Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(epoch,batch,i,df,o[0],r[0],float(r[0]-o[0]),loss.item(),mean_error))
                    i += 1
            # ===================backward====================
            DNN_Optimizer.zero_grad()
            loss.backward()
            DNN_Optimizer.step()
            batch += 1
        # ===================log========================
        if int((epoch + 1)%50) == 0: print(f'epoch [{epoch + 1}/{Epochs}], loss:{loss.item():.4f}',end='\n')


def EvalutateLibrary(library, library_orig, nullScore, desnormalize):
    global DNN_Architecture, Replicated_Entries

    if DNN_Architecture == DArchAutoencoder:
        if Replicated_Entries>0:
            return EvalutateLibraryAutoencoderReplicatedEntries(library, library_orig, nullScore, desnormalize)
        else:
            return EvalutateLibraryAutoencoder(library, library_orig, nullScore, desnormalize)
    elif DNN_Architecture == DArchMLP or  DNN_Architecture == DArchGeneric:
        return EvalutateLibraryMLP(library, library_orig, nullScore, desnormalize)
    else:
        print("Error: Uknown architecture", DNN_Architecture)


def EvalutateLibraryAutoencoder(library, library_orig, nullScore, desnormalize) -> (float, list):
    global DNN_Dataloader, DNN_Model, DNN_Criterion, MaxLibrary

    if Debug: print('EvalutateLibraryAutoencoder (',library[0:2], nullScore, desnormalize,')')

    results = np.empty((0, 7))
    nn.Dropout(0)
    with torch.no_grad():
        DNN_Model.eval()
        for data, result in DNN_Dataloader:
            rows = data.size(dim=0)
            input = data
            if nullScore:
                indices = range(0, rows)
                input[indices,6] = 0.5
            #if Debug: print(input[0])
            res = DNN_Model(input.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
            loss = DNN_Criterion(res.float(), result.float())
            results = np.append(results,res.numpy(),axis=0)

    # Desnormalize results
    if desnormalize:
        if False:
            res_norm = results-np.array([-0.5, -0.5, -0.5,-0.5, -0.5, -0.5, -0.5])
            library_orig = library-np.array([-0.5, -0.5, -0.5,-0.5, -0.5, -0.5, -0.5])
        else:
            res_norm = results
            library_orig = library
        res_norm = res_norm*MaxLibrary
        library_orig = library_orig*MaxLibrary
        #res_norm = np.multiply(res_norm,[1,1,1,1,1,1,20])
        results = res_norm

    library_orig = np.array(library_orig, dtype=float, ndmin=2)
    if Debug: print('\tResults:',results[0:5])
    if Debug: print('\tLibrary:',library_orig[0:5])
    #error = results[:,6]-library[:,6]
    #error = error*error
    #if Debug: print('\tError difference:',error[0:2,])
    #if Debug: print('Error:',error[0:100])
    #mean_error = math.sqrt(float(error.sum()/len(error)))
    mean_error = math.sqrt(mean_squared_error(library_orig[:,6], results[:,6]))
    if Debug: print("\tError promedio:",mean_error)
    if Debug: print(f'\tloss:{loss.item():.4f}')

    resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[6])) for l1, l2 in zip(library_orig, results)]

    return(mean_error, resLibrary)


def EvalutateLibraryAutoencoderReplicatedEntries(library, library_orig, nullScore, desnormalize) -> (float, list):
    global DNN_Dataloader, DNN_Model, DNN_Criterion, MaxLibrary
    global mean_scores, min_scores, max_scores, max_scores, std_scores, results

    if Debug: print('EvalutateLibraryAutoencoder (',library[0:2], nullScore, desnormalize,')')

    results = np.empty((0, Inputs+Replicated_Entries))
    nn.Dropout(0)
    with torch.no_grad():
        DNN_Model.eval()
        for data, result in DNN_Dataloader:
            rows = data.size(dim=0)
            input = data
            if nullScore:
                indices = range(0, rows)
                for col in range(Replicated_Entries+1):
                    input[indices,Score_Columns[col]] = 0.5
            #if Debug: print(input[0])
            res = DNN_Model(input.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
            loss = DNN_Criterion(res.float(), result.float())
            results = np.append(results,res.numpy(),axis=0)

    # Desnormalize results
    if desnormalize:
        if False:
            results = results-np.array([-0.5]*(Inputs+Repicated_Entries))
            library = library-np.array([-0.5]*(Inputs+Repicated_Entries))
        results = results*MaxLibrary
        library = library*MaxLibrary
        #res_norm = np.multiply(res_norm,[1,1,1,1,1,1,20])

    if Debug: print('\tResults:',results[0:5])
    if Debug: print('\tLibrary:',library[0:5])
    mean_scores = np.mean(results[0:,Score_Columns], axis=1)
    min_scores = np.min(results[0:,Score_Columns], axis=1)
    max_scores = np.max(results[0:,Score_Columns], axis=1)
    median_scores = np.median(results[0:,Score_Columns], axis=1)
    std_scores = np.std(results[0:,Score_Columns], axis=1)
    if Debug: print(mean_scores[0:10])
    if Debug: print(min_scores[0:10])
    if Debug: print(max_scores[0:10])
    if Debug: print(median_scores[0:10])
    #mean_error = math.sqrt(float(error.sum()/len(error)))
    library_orig = np.array(library_orig, dtype=float, ndmin=2)
    mean_mean_error = math.sqrt(mean_squared_error(library_orig[:,6], mean_scores))
    mean_max_error = math.sqrt(mean_squared_error(library_orig[:,6], min_scores))
    mean_min_error = math.sqrt(mean_squared_error(library_orig[:,6], max_scores))
    mean_median_error = math.sqrt(mean_squared_error(library_orig[:,6], max_scores))
    if True or Debug: print("\tError promedio (mean_mean):",mean_mean_error)
    if True or Debug: print("\tError promedio (mean_max):",mean_max_error)
    if True or Debug: print("\tError promedio (mean_min):",mean_min_error)
    if True or Debug: print("\tError promedio (mean_median):",mean_median_error)
    if True or Debug: print(f'\tloss:{loss.item():.4f}')

    print('mean_scores:\n',mean_scores[0:10])
    min = np.min(mean_scores, axis = 0)
    print('Minmean_scores:\n',min)
    if min>0:
        min = 0
    else:
        min = abs(min)

    resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2+min)) for l1, l2 in zip(library_orig, mean_scores)]
    print(resLibrary[0:10])

    return(mean_mean_error, resLibrary)


def EvalutateLibraryMLP(library, library_orig, nullScore, desnormalize) -> (float, list):
    global DNN_Dataloader, DNN_Model, DNN_Criterion, MaxLibrary

    if Debug: print('EvalutateLibraryMLP (',library[0:2], nullScore, desnormalize,')')

    results = np.empty((0,1))
    nn.Dropout(0)
    if Debug: print(DNN_Model)
    with torch.no_grad():
        DNN_Model.eval()
        for data, result in DNN_Dataloader:
            input = data
            if nullScore:
                input[:,6] = 0
                #if Debug: print(input[0])
            res = DNN_Model(input.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
            loss = DNN_Criterion(res.float(), result.float())
            results = np.append(results,res.numpy(),axis=0)
            #if Debug: print('Data:',input)
            #if Debug: print('Trained:',res)
            #if Debug: print('Results:',result)


    # Desnormalize results
    if Debug: print('Results:',results[0:10])
    if desnormalize:
        if False:
            res_norm = results-np.array([-0.5])
        else:
            res_norm = results
        res_norm = res_norm*MaxLibrary[6]
        #res_norm = np.multiply(res_norm,[20])
        results = res_norm
        if Debug: print('Desnormalized Results:',results[0:10])

    library = np.array(library, dtype=float, ndmin=2)
    #if Debug: print('\tResults:',results[0:2])
    #if Debug: print('\tLibrary:',library[0:2])
    mean_error = math.sqrt(mean_squared_error(library[:,6], results))
    if Debug: print("\tError promedio:",mean_error)
    if True or Debug: print(f'\nloss:{loss.item():.4f}')

    for e in range(0,10):
        if Debug: print(e,"->",library[e],'\tLearn:',results[e], '\tError:',results[e]-library[e,6],'({:.2%})'.format(float(results[e]-library[e,6])/float(library[e,6])))

    resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library, results)]

    return(mean_error, resLibrary)



def ProcesssDatasetFile(dataset_filename, filename) -> float:
    global DNN_Architecture, Library, NewLibrary

    NewLibrary = np.empty((0,1))

    Library = LoadConsistencyLibrary(dataset_filename)
    Training_Library = LoadConsistencyLibrary(dataset_filename)

    if Replicated_Entries>0:
        Training_Library = LibraryReplicateEntries(Training_Library)

    if LibraryNormalized:
        Training_Library = NormalizeLibrary(Training_Library)

    # Training
    SetTrainingData(Training_Library)
    InitDeepNeuronalNetwork()
    TrainNeuronalNetwork()


    if DNN_Architecture == DArchAutoencoder:
        error, NewLibrary = EvalutateLibrary(Training_Library, Library, True, LibraryNormalized)
    else:
        error, NewLibrary = EvalutateLibrary(Training_Library, Library, False, LibraryNormalized)
    if True or Debug: print("Mean error (Normalized library):",error)

    SaveConsistencyLibrary(filename, NewLibrary)

    return(error)


# type = PathType(exists=True, type='dir')
class PathType(object):
    def __init__(self, exists=True, type='file', dash_ok=True):
        '''exists:
                True: a path that does exist
                False: a path that does not exist, in a valid parent directory
                None: don't care
           type: file, dir, symlink, None, or a function returning True for valid paths
                None: don't care
           dash_ok: whether to allow "-" as stdin/stdout'''

        assert exists in (True, False, None)
        assert type in ('file','dir','symlink',None) or hasattr(type,'__call__')

        self._exists = exists
        self._type = type
        self._dash_ok = dash_ok

    def __call__(self, string):
        if string=='-':
            # the special argument "-" means sys.std{in,out}
            if self._type == 'dir':
                raise err('standard input/output (-) not allowed as directory path')
            elif self._type == 'symlink':
                raise err('standard input/output (-) not allowed as symlink path')
            elif not self._dash_ok:
                raise err('standard input/output (-) not allowed')
        else:
            e = os.path.exists(string)
            if self._exists==True:
                if not e:
                    raise err("path does not exist: '%s'" % string)

                if self._type is None:
                    pass
                elif self._type=='file':
                    if not os.path.isfile(string):
                        raise err("path is not a file: '%s'" % string)
                elif self._type=='symlink':
                    if not os.path.symlink(string):
                        raise err("path is not a symlink: '%s'" % string)
                elif self._type=='dir':
                    if not os.path.isdir(string):
                        raise err("path is not a directory: '%s'" % string)
                elif not self._type(string):
                    raise err("path not valid: '%s'" % string)
            else:
                if self._exists==False and e:
                    raise err("path exists: '%s'" % string)

                p = os.path.dirname(os.path.normpath(string)) or '.'
                if not os.path.isdir(p):
                    raise err("parent path is not a directory: '%s'" % p)
                elif not os.path.exists(p):
                    raise err("parent directory does not exist: '%s'" % p)

        return string


def init_argparse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Deep neuronal network to reaplce the T-Coffee Library."
    )
    parser.add_argument(
        "-v", "--version",
        action="version",
        version = f"{parser.prog} version 1.0.0"
    )
    parser.add_argument("-V", "--verbose",
                        dest='Verbose',
                        action='store_true',
                        default=False,
                        help='Shows debugging messages'
                        )
    parser.add_argument("-r", "--random_seed",
                        dest='Random',
                        action='store_true',
                        default=Random,
                        help='Inicialices the random seed for torch and python'
                        )
    input_group = parser.add_argument_group(title='Input datasets', description='Define the inputs datasets to learn')
    input_group.add_argument('input_files',
                             type=argparse.FileType('r'),
                             nargs='*',
                             help='Input datasets'
                             )
    input_group.add_argument('-i','--input_dir',
                             dest='InputDir',
                             type = PathType(exists=True, type='dir'),
                             nargs='*',
                             help = 'Directory/ies that contains the inputs datasets to process'
                             )
    parser.add_argument('-o', '--output_file',
                        dest='OutLibraryFilename',
                        type=argparse.FileType('w'),
                        help = 'Output library filename'
                        )
    arch_group = parser.add_argument_group(title='DNN Architecture', description='Define the neuronal network architecture')
    arch_group.add_argument('-a', '--architecture',
                            dest = 'DNN_Architecture',
                            choices = ['autoencoder', 'mlp', 'generic'],
                            default = 'mlp',
                            help = 'DNN Architecture'
                            )
    arch_group.add_argument('-ai', '--arch_inputs',
                            dest='Inputs',
                            type = int,
                            default = Inputs,
                            help='Architecture Inputs'
                            )
    arch_group.add_argument('-ao', '--arch_outputs',
                            dest='Outputs',
                            type = int,
                            default = Outputs,
                            help='Architecture outputs'
                            )
    autoencoder_arch_group = arch_group.add_argument_group(title='AutoEncoder Architecture', description='Define the MLP neuronal network architecture')
    autoencoder_arch_group.add_argument('-er', '--encoder_replicated_entries',
                                        dest='Replicated_Entries',
                                        default = 0,
                                        type=int,
                                        help='AotoEncoder input data replicated entries'
                                        )
    autoencoder_arch_group.add_argument('-erc', '--encoder_replicated_columns',
                                        dest='Replicated_Columns',
                                        nargs='+',
                                        type=int,
                                        help='AotoEncoder input data replicated columns'
                                        )
    mlp_arch_group = arch_group.add_argument_group(title='MLP Architecture', description='Define the MLP neuronal network architecture')
    mlp_arch_group.add_argument('-mls', '--mlp_layers_size',
                                dest='Layers_Size',
                                nargs='+',
                                type=int,
                                help='MLP Architecture layers size'
                                )
    generic_arch_group = arch_group.add_argument_group(title='Generic Architecture', description='Define the Generic neuronal network architecture')
    generic_arch_group.add_argument('-gls', '--generic_layers_size',
                                    dest='Layers_Size',
                                    nargs='+',
                                    type=int,
                                    help='Generic Architecture layers size'
                                    )
    generic_arch_group.add_argument('-glt', '--generic_layers_types',
                                    dest='Layers_Types',
                                    nargs='+',
                                    type=LayerType,
                                    choices=list(LayerType),
                                    help='Generic Architecture layers types'
                                    )
    generic_arch_group.add_argument('-gld', '--generic_layers_dropout',
                                    dest='Layers_Dropout',
                                    nargs='+',
                                    type=float,
                                    help='Generic Architecture layers dropout probability'
                                    )
    generic_arch_group.add_argument('-gla', '--generic_layers_activation',
                                    dest='Layers_Activation',
                                    nargs='+',
                                    type=LayerActivation,
                                    choices=list(LayerActivation),
                                    help='Generic Architecture layers activation'
                                    )
    parser.add_argument('-ln', '--library_normalized',
                        dest='LibraryNormalized',
                        action='store_true',
                        default='False',
                        help='Use normalized library'
                        )
    parser.add_argument('-ls', '--library_sorted',
                        dest='LibrarySorted',
                        action='store_true',
                        default='False',
                        help='Sort library by columns'
                        )
    training_group = parser.add_argument_group(title='DNN training parameters', description='Define the neuronal network training parameters')
    training_group.add_argument('-d', '--dropout',
                                dest = 'NeuralNetworkDropProbability',
                                type=float,
                                default = 0,
                                help = 'Dropout probability'
                                )
    training_group.add_argument('-b', '--batch_size',
                                dest = 'BatchSize',
                                type=int,
                                default = BatchSize,
                                help = 'Batch size'
                                )
    training_group.add_argument('-e', '--epochs',
                                dest = 'Epochs',
                                type=int,
                                default = Epochs,
                                help = 'DNN Architecture'
                                )
    training_group.add_argument('-lr', '--learning_rate',
                                dest = 'LearningRate',
                                type=float,
                                default = LearningRate,
                                help = 'DNN Architecture'
                                )
    training_group.add_argument('-to', '--optimizer',
                                dest = 'OptimizerType',
                                choices = ['sgd', 'adam'],
                                default = 'sgd',
                                help = 'DNN Architecture'
                                )
    return parser



def main() -> None:
    global  Debug, Random, DNN_Architecture, Inputs, Outputs, NeuralNetworkDropProbability, \
        Layers_Size, Layers_Types, Layers_Dropout, Layers_Activation, LibraryNormalized, LibrarySorted, BatchSize, Epochs, \
        LearningRate, OptimizerType, Dataset, DatasetsDirectory, Replicated_Entries, Replicated_Columns

    outputLibraryFilename = ''

    parser = init_argparse()
    #args = parser.parse_args()
    args, unknown = parser.parse_known_args()
    print('Main:',args)

    if (args.Verbose):
        print('Verbose: ', args.Verbose)
        Debug = args.Verbose

    if (args.Random):
        print('Random: ', args.Random)
        Random = args.Random
    if Random:
        torch.manual_seed(0)
        random.seed(0)

    if (args.DNN_Architecture):
        print('DNN_Architecture: ', args.DNN_Architecture)
        DNN_Architecture = args.DNN_Architecture

    if (args.Inputs):
        print('Inputs: ', args.Inputs)
        Inputs = int(args.Inputs)

    if (args.Outputs):
        print('Outputs: ', args.Outputs)
        Outputs = int(args.Outputs)

    if (args.NeuralNetworkDropProbability):
        print('NeuralNetworkDropProbability: ', args.NeuralNetworkDropProbability)
        NeuralNetworkDropProbability = args.NeuralNetworkDropProbability

    if (DNN_Architecture == DArchGeneric):
        # Generic Architecture
        if (args.Layers_Size):
            print('Layers_Size: ', args.Layers_Size)
            Layers_Size = args.Layers_Size

        if (args.Layers_Types):
            print('Layers_Types: ', args.Layers_Types)
            Layers_Types = args.Layers_Types

        if (args.Layers_Dropout):
            print('Layers_Dropout: ', args.Layers_Dropout)
            Layers_Dropout = args.Layers_Dropout

        if (args.Layers_Activation):
            print('Layers_Activation: ', args.Layers_Activation)
            Layers_Activation = args.Layers_Activation

    if (DNN_Architecture == DArchMLP):
        # MLP Architecture
        if (args.Layers_Size):
            print('Layers_Size: ', args.Layers_Size)
            Layers_Size = args.Layers_Size

    if (DNN_Architecture == DArchAutoencoder):
        # Autoencoder Architecture
        if (args.Replicated_Entries):
            print('Replicated_Entries: ', args.Replicated_Entries)
            Replicated_Entries = args.Replicated_Entries
        if (args.Replicated_Columns):
            print('Replicated_Columns: ', args.Replicated_Columns)
            Replicated_Columns = args.Replicated_Columns

    if (args.LibraryNormalized):
        print('LibraryNormalized: ', args.LibraryNormalized)
        LibraryNormalized = args.LibraryNormalized

    if (args.LibrarySorted):
        print('LibrarySorted: ', args.LibrarySorted)
        LibrarySorted = args.LibrarySorted

        # Training Parameters
    if (args.BatchSize):
        print('BatchSize: ', args.BatchSize)
        BatchSize = int(args.BatchSize)

    if (args.Epochs):
        print('Epochs: ', args.Epochs)
        Epochs = int(args.Epochs)

    if (args.LearningRate):
        print('LearningRate: ', args.LearningRate)
        LearningRate = float(args.LearningRate)

    if (args.OptimizerType):
        print('OptimizerType: ', args.OptimizerType)
        OptimizerType = args.OptimizerType

    if (args.OutLibraryFilename):
        print('OutLibraryFilename: ', args.OutLibraryFilename)
        outputLibraryFilename = args.OutLibraryFilename

        # Input files
    if (args.input_files):
        print('Input files: ', args.input_files)
        for file in args.input_files:
            libdataset = file.name
            print(libdataset)
            if Path(libdataset).suffix==".tc_pri_lib":
                for x in range(1):
                    ProcesssDatasetFile(libdataset, outputLibraryFilename.name)

    if (args.InputDir):
        print('Input Dir: ', args.InputDir)
        DatasetsDirectory = args.InputDir
        #ProcesssDatasetsDirectory(DatasetsDirectory)



if __name__== "__main__":
    main()

