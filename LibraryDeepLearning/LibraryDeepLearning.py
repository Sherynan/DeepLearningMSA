#!/usr/bin/env python3

import argparse
import sys
import os
import numpy as np
import math
import random
from argparse import ArgumentTypeError as err
from pathlib import Path
from pathlib import PurePath
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import Linear, Bilinear
from torch.nn import ReLU, ELU, Sigmoid, Tanh, Softmax, Tanhshrink
from torch.nn import Module
from torch.optim import SGD, Adam,SparseAdam
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error
from torch.nn.init import xavier_uniform_
from torch.utils.data import random_split
from torchinfo import summary
from typing import List, Tuple
from enum import Enum
import shlex
import subprocess
import concurrent.futures
import multiprocessing as mp
import pandas as pd
import datetime
import re
import csv
from collections import defaultdict
import platform

import blosum as bl  # https://pypi.org/project/blosum/
import PruebaSeqFiltrado as test

import time

import Auxiliar
import Auxiliar as aux
import Local_Configuration as LocalConf
#from tqdm import tqdm

#DNotebookBar = False
if aux.is_notebook():
    from tqdm.notebook import tqdm
else:
    from tqdm import tqdm
from Errors import Error

class bcolors:
    HEADER = '\033[95m'
    BLUE = '\033[34m'
    DARKBLUE = '\033[1;34m'
    CYAN = '\033[96m'
    DARKCYAN = '\033[36m'
    CYAN_BACK = '\033[46m'
    GREEN = '\033[92m'
    GREEN_BACK = '\033[42m'
    MAGENTA = '\033[35m'
    DARKMAGENTA = '\033[95m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

#os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Types
class DnnLayerType(Enum):
    Linear = 'linear'
    Bilinear = 'bilinear'
    Dropout = 'dropout'

    def __str__(self):
        return self.value

class DnnLayerActivation(Enum):
    ReLU = 'relu'
    ELU = 'elu'
    Sigmoid = 'sigmoid'
    Tanh = 'tanh'
    Softmax = 'softmax'

    def __str__(self):
        return self.value

class DnnArchitecture(Enum):
    Unknown = 0
    Generic = 1
    Autoencoder = 2
    MLP = 3
    Classificator = 4

class DnnOptimizer(Enum):
    Unknown = 0
    SGD = 1
    ADAM = 2
    SparseADAM = 3

class TDatasetNormalizationType(Enum):
    NormNone = "None"
    NormRate = "Rate"
    NormMaxMin = "MaxMin"
    NormStdDesv = "StdDesv"

class TTrainingEndConditionType(Enum):
    EndDefault = "Default"
    EndbyEpochs = 'byEpochs'
    EndbyAccuracy = 'byAccuracy'
    EndbyLoss = 'byLoss'
    EndbyAccuracyLoss = 'byAccuracyLoss'
    EndbyAccuracyThreshold = 'byAccuracyThreshold'
    EndbyLossThreshold = 'byLossThreshold'
    EndbyAccuracyLossThreshold = 'byAccuracyLossThreshold'
    EndbyAccuracyThresholdandLoss = 'byAccuracyThreshold_&_Loss'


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


## Main Class

class LibraryDeepLearning():

    # Define default parameters
    Debug = False
    ExperimentName = "DefaultExperiment"
    # Training parameters
    DBatchSize = 50 # Define data loading step
    BatchSize = None # Define data loading step
    ShuffleTrainingData = False
    CurrentEpoch = 0
    Loss = None
    Random = False
    RandomDropScoreEntries = False # ¿Random null entries?
    RandomDropScoreEntriesProbability = 0.0  # Random null entries probability
    RandomDropSeqEntries = False
    RandomDropSeqEntriesProbability = 1.0
    DSequencesInputPos = 0
    DSequencesNumber = 2
    NeuralNetworkDropProbability = 0.0
    LearningRate =  1e-3
    Momentum = 0.9

    TrainingEndCondition: TTrainingEndConditionType = TTrainingEndConditionType.EndbyEpochs
    DEpochs = 400
    Epochs = DEpochs # Define number of training Epochs
    DMaxError = 10000.0
    DEndCondMaxValue: float = 0.05  # Max Error/Loss 5%
    EndCondMaxValue = DEndCondMaxValue
    DEndCondEpochsWithoutImprovement: int = 10  # Number of epochs without improvement
    EndCondEpochsWithoutImprovement = DEndCondEpochsWithoutImprovement
    DoOnlyNewLibraries = False
    # CheckPoints
    DOutputDirectory = LocalConf.DOutputHome + 'Output/'
    DResultsDirectory = LocalConf.DDnnLibraryHome + 'Results/'
    DCheckpointDirectory = DOutputDirectory + 'Models/CheckPoints/'
    PreviousCheckPointFile = 'None'
    # Models
    DModelsDirectory = DOutputDirectory + 'Models/'
    DModelsExtension = '.pth'

    # Remove Col 2
    DRandomDropCol2Entry = False
    DCol2InputPos = 3
    DRandomDropCol2EntriesProbability = 0.1


    # Class variables
    Sequences = []
    Library = None
    LibraryHeader = ''
    LibraryFooter = ''
    LibraryEntries4_5 = ''
    #Library = np.array([],ndmin=2, dtype=[('Seq1', 'i4'), ('Seq2', 'i4'), ('Col1', 'i4'), ('Col2', 'i4'), ('Const1', 'c'), ('Const2', 'c'), ('Score', 'i4')])
    #Library = np.empty(shape=[1,7],dtype=int)

    # Training Dataset
    DatasetName = None
    OrigDataset = []
    TrainingDataset = []
    ValidationDataset = []
    MaxDataset = []
    MinDataset = []
    MeanDataset = []
    DiffDataset = []
    DDatasetScore = 2
    DatasetNormalized = True
    DatasetNormalizationType: TDatasetNormalizationType
    DatasetNormalizeInput = True
    DatasetNormalizeOutput = True
    DNormalizeAroundZero = False
    DCalculateScaledResults = False
    DScaleLibraryScore = False
    DatasetSorted = False
    # Library Dataset
    MaxLibrary = []
    LibraryNormalized = False
    LibrarySorted = False
    DLibraryScore = 6
    InputBegin = 0
    DatasetScore = DLibraryScore

    DRemoveInput_Sequences = False
    Include_Sequences = True
    UpdatedInputs = False
    DPartialConsistencyLibrary = False
    DAverageSequences = False
    FilterLowScores = False
    FilterMinScore = 100

    # Blosum Matrix
    IncludeBlosumEntries = False
    BlosumVersion = 62
    BlosumMatrix:  bl.BLOSUM = None
    BlosumArray = []
    BlosumKeys = []
    BlosumNpArray = []
    BlosumCategoryResults = []
    Classification = False
    ExpandDatasetSize=False

    # Deep Neuronal Network
    DNN_Architecture : DnnArchitecture = DnnArchitecture.MLP
    DNN_Architecture_Size = None
    DNN_Dataloader = None
    DNN_Model: torch.nn.Module = None
    DNN_Required_Hardware = "cuda"
    DNN_Device = None
    DNN_Device_Type = None
    DNN_Optimizer = None
    DNN_Criterion = None
    OptimizerType: DnnOptimizer =  DnnOptimizer.SGD
    Inputs = 6 # Seq1, Seq2, Col1, Col2, Res1, Res2
    Outputs = 1 # Consistency Score
    DScoreEntry = Inputs

    # Embedding Layer
    EmbeddingLayer = False      # The DNN architecture uses an Embedding Layer to convert/codify input
    EmbeddingSize = 0           # Size of Embedding Layer
    EmbeddingDims = 0           # Number of dimensions of Embedding Layer
    EmbeddingPadding = False    # Use padding in the Embedding Layer
    EmbeddingPaddingIdx = None

    # Autoencoder
    Replicated_Entries = 0
    Replicated_Columns = None
    Score_Columns = [6]

    # MLP Neuronal Network
    MLP_Layer1_in = Inputs *2
    MLP_Layer2_in = Inputs
    Include_Score = False
    ScoreDropProbability = 0.2

    # Generic Neuronal Network
    Layers_Size = [ ]
    Layers_Dropout = [ ]
    Layers_Types = [ ]
    Layers_Activation = [ ]

    # Output
    DProgressSteps = 10

    # Calculate NN-Coffee Alignments and statistics
    DoAlignment = False
    DoAlignmentSteps = DProgressSteps
    CalculateAlignmentStatistics = False
    DOutputAlignmentsDirectory = DOutputDirectory + "NewAlignments/"
    AppendStatistics = False
    DStatisticsDirectory = DResultsDirectory + "Statistics/"
    StatisticsFile = DStatisticsDirectory + 'DNN_Statistics.csv'
    StatisticsTestName = ''
    IncludeNeuralNetworkStatistics = False
    StatsMutex = mp.Lock()
    DatasetOrigEntries = 0
    DatasetNoSeqEntries = 0
    DatasetFilterEntries = 0

    # Calculate T-Coffee Alignments and statistics
    TCoffee_Align_Time: float = None
    TCoffee_TCS_score: float = None
    TCoffee_Time: float = None
    DNN_TC_Score: float = None

    TrainingExecsNumber = 1
    CurrentExecNumber = 1

    # Define default parameters
    DSequencesExtension = '.tfa'
    DTfaAlignmentExtension = '.msf_aln'
    DClustalAlignmentExtension = '.aln'
    DScoreAlignmentExtension = '.score_ascii'
    DPrefixDNN = '_DNN'
    DPrefixTC = '_TC'
    DDefaultAlignmentOutput = 'msf_aln score_ascii'
    DTCoffeeNoOutput = '-quiet'
    DOtherParameters = ''
    # Statistics global variables and constants
    DStatisticsFloatFormat = '%.6f'
    DStatisticsDateFormat = '%d/%m/%Y'
    DStatisticsFieldSeparator =  ';'
    DStatisticsDecimalSeparator =  ','
    DTimeOutputExtension = ".time"


    # Training Statistics
    AlignmentStatisticsColsTypes = None
    DStatisticsMetricsFields = ['DNN_TCS_score', 'DNN_TC_Time', 'DNN_Align_Time', 'TCoffe_TCS_score', \
                                'TCoffe_Time', 'TCoffe_Align_Time', \
                                'DatasetFilterEntries', 'DatasetNoSeqEntries', \
                                'DatasetFilterValue', \
                                'TotalEpochs', 'CurrentEpoch', \
                                'Loss', 'TrainingTime','TrainingSpeed', 'TrainMeanError', \
                                'TrainMeanErrorSquared', 'TrainMeanErrorPer', 'TrainMeanSquaredErrorPer', \
                                ]
    DStatisticsMetricsVarianzaFields = [ 'DNN_TCS_score', 'Loss', 'TrainingTime', 'TrainMeanError', 'TotalEpochs']
    # DNN Library training statistics
    Current_stats = {}
    BestEpoch = 0
    Mean_mean_error = 0
    Mean_max_error = 0
    Mean_min_error = 0
    Mean_median_error = 0
    Total_percentage_mean_mean_error = 0
    Total_percentage_mean_max_error = 0
    Total_percentage_mean_min_error = 0
    Total_percentage_mean_median_error = 0
    StartTime = 0
    TrainingTime = 0
    TrainingSpeed = 0
    # Matriz Learning statistics
    TrainMeanError = 0
    TrainMeanErrorSquared = 0
    TrainMeanScaledError = 0
    TrainMeanScaledErrorSquared = 0
    TrainMeanErrorPercentage = 0
    TrainMeanErrorSquaredPercentage = 0

    # Training Testing
    TestingStatisticsColsTypes = None
    DoTestTrainingParameters = False
    DDoTesting = {  "Suffle":False, "Epochs":False, "BatchSize":False, "DropProbability":False, \
                    "LearningRate":False, "Optimizer": False, "LayerType": False, \
                    "Layers_Activation": False, "GenericNet_Layers_Size": True, \
                    "EmbeddingSize": False, "EmbeddingDims": False, "EndCondEpochs": False
                 }
    TestSectionName = None
    DTestingPartialFile = True
    TestTrainingExecsNumber = 1
    TestStatsMutex= mp.Lock()
    TestingTestName = "NormalExecution"
    TestingShowTestingStats = True
    TestingWriteTestingStats = False
    TestingStatistics_df = None
    TestingAppendStats = False
    TestingFileName = None
    TestingPartialFileName = None
    DTestingStatisticsDir = DOutputDirectory + './Testing/'
    DTestingFilePrefix = 'DNNTesting_Statistics_'
    DTestingExtension = ".csv"
    DTestingIncludeTestingStats = True
    DTestingIncludeTrainingStats = True
    DTestingIncludeArchParameters = True
    DFirstEpochRange = 100
    DLastEpochRange = 1500
    DStepEpochRange = 500
    #DBatchSizeRange = [100, 500, 1000, 5000, 10000]
    DBatchSizeRange = [100, 1000, 2500, 5000]
    #DBatchSizeRange = [8, 16, 32, 64, 128, 256]
    #DDropProbabilityRange = [-1, -0.4, 0, +0.4, +1]
    DDropProbabilityRange = [0, 0.01, 0.01, 0.05, 0.1]
    DLearningRateRange = [0.0005, 0.0001, 0.005]
    DOptimizerTypeRange = [DnnOptimizer.SGD, DnnOptimizer.ADAM]
    DLayerTypeRange = [DnnLayerType.Linear]
    DLayerActivationRange = [DnnLayerActivation.ReLU, DnnLayerActivation.ELU, DnnLayerActivation.Sigmoid, \
                             DnnLayerActivation.Tanh ]
    DEmbeddingSizeRange = [10, 15, 20, 25, 30]
    #DEmbeddingDimsRange = [1, 2, 3, 5, 8, 10, 15]
    DEmbeddingDimsRange = [20, 25, 30, 35]
    DEndCondEpochsRange = [50]

    DGenericNetworkLayersSizeRange =    [ [1000, 500, 1], \
                                          [2000, 1000, 1], \
                                          [1000, 500, 100, 1], \
                                          [2000, 1000, 500, 1], \
                                          [1000, 2000, 1000, 500, 1], \
                                          [4000, 2000, 1000, 500, 1], \
                                          [2000, 4000, 500, 100, 1], \
                                          [1000, 1000, 500, 250, 100, 1]
                                        ]
    DGenericNetworkLayersDropoutRange =   [ [0.01, 0.001, 0], \
                                            [0.01, 0.001, 0], \
                                            [0.01, 0.005, 0.001, 0], \
                                            [0.01, 0.005, 0.001, 0], \
                                            [0.01, 0.005, 0.005, 0.001, 0], \
                                            [0.01, 0.005, 0.005, 0.001, 0], \
                                            [0.01, 0.005, 0.005, 0.001, 0], \
                                            [0.02, 0.01, 0.005, 0.002, 0.001, 0]
                                        ]
    DGenericNetworkLayersDropoutRange =   [ [0.02, 0.01, 0.005, 0.002, 0.001, 0], \
                                            [0.02, 0.01, 0.005, 0.002, 0.001, 0.001, 0]
                                        ]


    DGenericNetworkLayersSizeRange =    [ [1000, 1500,  500,  100,    1], \
                                          [1000, 2000, 1000,  500,  100,    1], \
                                          [1000, 1500, 2000, 1000,  500,  100,    1], \
                                          [1000, 2000, 3000, 2000, 1000,  500,  100,   1], \
                                          [1000, 2000, 5000, 3000, 2000, 1000,  500, 100, 1]
                                        ]

    DGenericNetworkLayersDropoutRange = [ [0.01, 0.01, 0.005, 0.001,  0], \
                                          [0.01, 0.01, 0.005, 0.002, 0.001, 0], \
                                          [0.01, 0.01, 0.005, 0.005, 0.002, 0.001, 0], \
                                          [0.01, 0.01, 0.005, 0.005, 0.002, 0.001, 0.001, 0], \
                                          [0.02, 0.01, 0.005, 0.005, 0.002, 0.002, 0.001, 0.001, 0]
                                            #[0.04, 0.02, 0.01, 0.01, 0.01, 0.005, 0.002, 0.001, 0]
                                        ]

    DTestingMetricsFields = [   'Loss', 'TrainingTime', 'TrainingSpeed', \
                                'TrainMeanError', 'TrainMeanErrorSquared', 'TrainMeanScaledError', 'TrainMeanScaledErrorSquared'
                            ]


    # Input Arguments
    InputArgs: argparse.Namespace = None
    Arch_Group = None


    def __init__(self):
        """ LibraryDeepLearning class constructor
        """
        self.DatasetNormalizationType = TDatasetNormalizationType.NormRate
        self.DDatasetInputs = self.Inputs
        self.DatasetScore = self.DLibraryScore
        self.OutputAlignmentsDirectory = self.DOutputAlignmentsDirectory

        self.initTestingStatistics()
        self.initAlignmentStatistics()

    def Initialization(self) -> None:

        # Create Time output dir.
        try:
            os.makedirs(LocalConf.DTimeOutputDir)
        except FileExistsError:
            pass
        except OSError as error:
            print(error)

        self.CheckDNNDevice()

        if aux.is_notebook():
            self.DoAlignment = False

        return


    def initTestingStatistics(self) -> None:

        self.StartTime = time.time()
        self.TestingStatisticsColsTypes = np.dtype(
            [
                ('TestName', str),
                ('TestDate', np.datetime64('0000-01-01')),
                ("TestSectionName", str),
                ("TestTrainingExecsNumber", int),
                # DNN training statistics
                ("TotalEpochs", int),
                ("CurrentEpoch", int),
                ("ShuffleTrainingData", bool),
                ("BatchSize", int),
                ("Loss", float),
                ("TrainingTime", float),
                ("TrainingSpeed", float),
                ("TrainMeanError", float),
                ("TrainMeanErrorSquared", float),
                ("TrainMeanScaledError", float),
                ("TrainMeanScaledErrorSquared", float),
#                ("TrainMaxError", float),
#                ("TrainMinError", float),
#                ("TrainMedianError", float),
#                ("TrainMeanErrorPer", float),
#                ("TrainMaxErrorPer", float),
#                ("TrainMinErrorPer", float),
#                ("TrainMedianErrorPer", float),

                # DNN architecture statistics
                ("Arch_Type", str),
                ("Arch_DropProbability", float),
                ("Arch_LearningRate", float),
                ("Arch_Optimizer", str),
                ("Arch_Layers_Activation", str),
                ("Arch_EmbeddingLayer", bool),
                ("Arch_EmbeddingSize", int),
                ("Arch_EmbeddingDims", int),
                ("Arch_EmbeddingPadding", bool),
                ("Arch_EmbeddingPaddingIdx", int),
                # Generic Architecture
                ("Arch_Gen_LayersNumber", int),
                ("Arch_Gen_LayersSize", str),
                ("Arch_Gen_LayersDropout", str),
                ("Arch_Gen_LayersTypes", str)
            ]
        )
        self.TestingStatistics_df = pd.DataFrame(np.empty(0, dtype=self.TestingStatisticsColsTypes))


    def initAlignmentStatistics(self) -> None:

        self.StartTime = time.time()
        self.AlignmentStatisticsColsTypes = np.dtype(
            [
                ('TestName', str),
                ('TestDate', np.datetime64('0000-01-01')),
                ('Section', str),
                ("Subset", str),
                ("TotalExecs", int),
                ("ExecNum", int),
                ("TCoffe_TCS_score", int),
                ("TCoffe_Time", float),
                ("TCoffe_Align_Time", float),
                ("DNN_TCS_score", int),
                ("DNN_TC_Time", float),
                ("DNN_Align_Time", float),
                ("TrainingTime", float),
                ("TrainingSpeed", float),
                ("LibPairs", int),
                ("LibEntries", int),
                ("LibSize", float),
                ("DatasetOrigEntries", int),
                ("DatasetFilterEntries", int),
                ("DatasetNoSeqEntries", int),
                ("DatasetFilterValue", int),
                ("SeqNumber", int),
                ("SeqMaxLength", int),
                ("SeqMinLength", int),
                ("SeqMeanLength", float),
                ("TotalEpochs", int),
                ("CurrentEpoch", int),
                ("Loss", float),
                ("TrainMeanError", float),
                ("TrainMeanErrorSquared", float),
                ("TrainMeanErrorPer", float),
                ("TrainMeanSquaredErrorPer", float)
                #                ("TrainMaxError", float),
                #                ("TrainMinError", float),
                #                ("TrainMedianError", float),
                #                ("TrainMeanErrorPer", float),
                #                ("TrainMaxErrorPer", float),
                #                ("TrainMinErrorPer", float),
                #                ("TrainMedianErrorPer", float)
            ]
        )

        self.Current_stats = {}
        self.ResetStats(self.Current_stats)


    @dataclass
    class Sequence:
        Name: str
        Length: int
        Seq: str

        def print(self) -> None:
            print('\tSequence:', self.Name, 'Length:', self.Length, '->', self.Seq, sep='\t')


    def LoadConsistencyLibrary(self, Filename) -> np.array:

        self.LibraryEntries4_5 = None
        self.Sequences = []
        self.Library = []
        self.DatasetName = Path(Filename).stem

        # Proces file
        with open(Filename) as file:
            if self.Debug: print("\nConsistency Library (",Filename,"):")

            # Read Format
            self.LibraryHeader = file.readline()

            # Read number sequences.
            seqn = int(file.readline())
            if self.Debug: print('\tSequences number:',seqn)

            # Read sequences.
            for seq in range(seqn):
                line = file.readline()
                fields = line.split()
                self.Sequences.append(self.Sequence(fields[0], int(fields[1]), fields[2]))
                if self.Debug: self.Sequences[seq].print()

            # Read library entries
            Entries = 0
            line = file.readline()
            while line and line[0]!='!':
                if (line[0]=='#'):
                    # Process Pair
                    pairs = line[1:].split()
                    seq1 = int(pairs[0])
                    seq2 = int(pairs[1])
                    if self.Debug: print('\tProcessing pair (',seq1,',',seq2,')')

                    # read library entries
                    line = file.readline()
                    while line and line[0]!='#' and line[0]!='!':
                        #if self.Debug: print('Processing line:',line, end='')
                        fields = line.split()
                        if self.LibraryEntries4_5==None:
                            self.LibraryEntries4_5 = fields[3] + '\t' + fields[4]
                        col1 = int(fields[0])
                        col2 = int(fields[1])
                        if  self.DPartialConsistencyLibrary==False or \
                            (self.DPartialConsistencyLibrary==True and col1<20 and col2<20):
                            const1 = ord(self.Sequences[seq1-1].Seq[col1-1])
                            const2 = ord(self.Sequences[seq2-1].Seq[col2-1])
                            score = int(fields[2])
                            if True or self.Include_Score:
                                #self.Library.append(tuple([seq1, seq2, col1, col2, const1, const2, score]))
                                self.Library.append([seq1, seq2, col1, col2, const1, const2, score])
                            #else:
                            #    self.Library.append(tuple([seq1, seq2, col1, col2, const1, const2]))
                            Entries += 1
                            #if self.Debug: print('\tEntry:',seq1, seq2, col1, col2, const1, const2, score)
                        line = file.readline()

            self.LibraryFooter = line
            line = file.readline()
            while line:
                self.LibraryFooter += line
                line = file.readline()

            if self.LibrarySorted:
                self.Library.sort(key=lambda tup: (tup[2], tup[3]))

            if True: print("#\tLibrary Processed",Entries,'entries.')
            if self.Debug: print('\tLibrary',self.Library[0:3])

            # Convert to np.array
            self.Library = np.array(self.Library, dtype='float')

            return self.Library


    def SaveConsistencyLibrary(self, Filename, library) -> None:

        # Process file
        with open(Filename, 'w') as file:

            if self.Debug: print("\nWritting Consistency Library (",Filename,"):")
            #print('library:\n',library[0:10])
            sorted_library = sorted(library, key=lambda tup: (tup[0], tup[1]))
            #print('library sorted:\n',library[0:10])

            # Read Format
            file.write(self.LibraryHeader)

            # Write number sequences.
            file.write(str(len(self.Sequences))+'\n')
            if self.Debug: print('\tSequences number:',len(self.Sequences))

            # Wirte sequences.
            for seq in self.Sequences:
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
                score = int(lib[self.DLibraryScore])

                if self.DScaleLibraryScore and score < 0:
                    score = 0
                if self.DScaleLibraryScore and score>999:
                    score = 999
                file.write('\t' + str(int(lib[2])) + '\t' + str(int(lib[3])) + '\t' + str(score) + '\t' + self.LibraryEntries4_5 + '\n')

            file.write(self.LibraryFooter)
            file.close()


    def RemoveLibrarySequencesMax(self, train_lib: np.array) -> np.array:
        # Remove Sequences from Library dataset
        libDic = {}
        for entry in train_lib:
            clave = tuple(int(x) for x in entry[2:6])
            valor = entry[6]
            if False and clave in libDic:
                print(" ", entry[0:6], " -> ", libDic[clave])
                print(" ", entry[0:6], " Rep-> ", valor)
            if clave not in libDic or valor > libDic[clave]:
                libDic[clave] = valor

        # Convert dict to array.
        newLib = np.array([list(clave) + [valor] for clave, valor in libDic.items()])

        return newLib

    def RemoveLibrarySequencesAverage(self, train_lib: np.array) -> np.array:
        # Remove Sequences from Library dataset
        libDic = defaultdict(list)
        for entry in train_lib:
            clave = tuple(int(x) for x in entry[2:6])
            valor = entry[6]
            libDic[clave].append(valor)

        # Calcular promedio por clave
        newLib = []
        for clave, valores in libDic.items():
            promedio = sum(valores) / len(valores)
            newLib.append(list(clave) + [promedio])

        # Convert dict to array.
        #newLib = np.array([list(clave) + [valor] for clave, valor in libDic2.items()])

        return np.array(newLib)

    def FilterLibraryLowScores(self, train_lib: np.array, min_score:float) -> np.array:
        # Remove Sequences from Library dataset

        return test.FilterLibrarybyLowSequences(self, self.Training_Library, min_score)
        return test.FilterLibrarybyLowSequences(self, self.Training_Library, 20)

        score = train_lib[:,self.DLibraryScore]
        filter = (score > min_score)
        new_train_lib = train_lib[filter]

        if False: print("#\tFilter Library size (min score:",self.FilterMinScore,"):", len(new_train_lib), " filtered", len(self.Library)-len(new_train_lib), 'entries.')

        return new_train_lib

    import numpy as np

    def FilterLibrarySeqRepeatedLowScores(self, train_lib: np.ndarray, min_score: float) -> np.ndarray:

        # Separar score
        score = train_lib[:, self.DLibraryScore]

        # Copias separadas
        high_samples = train_lib[score > min_score].copy()
        low_samples = train_lib[score <= min_score].copy()

        # --- 1. Modificar low samples ---
        if len(low_samples) > 0:
            # poner las 2 primeras entradas a 0
            low_samples[:, 0] = 0
            low_samples[:, 1] = 0
            low_samples[:, 2] = 0
            low_samples[:, 3] = 0

            # nuevo score fijo
            low_samples[:, self.DLibraryScore] = 0.25 * min_score

        # --- 2. Concatenar ---
        new_train_lib = np.concatenate([high_samples, low_samples], axis=0)

        # --- 3. Eliminar duplicados (por las 6 entradas) ---
        # asumimos que las 6 entradas son columnas 0..5
        feature_cols = list(range(6))

        #new_train_lib = np.unique(new_train_lib[:, feature_cols + [self.DLibraryScore]], axis=0)
        _, idx = np.unique(new_train_lib[:, :6], axis=0, return_index=True)
        new_train_lib = new_train_lib[idx]

        return new_train_lib


    def LibraryIncludeBlosumEntries(self, train_lib: np.array) -> np.array:

        blosumLibrary = []

        self.LoadBlosumMatrix(self.BlosumVersion)
        self.BlosumArray = self.GenerateOriginalBlosumMatrix()

        maxScoreLibrary = np.max(self.Library, axis = 0)
        minScoreLibrary = np.min(self.Library, axis=0)
        diffScoreLibrary = maxScoreLibrary - minScoreLibrary
        maxScoreBlosum = np.max(self.BlosumArray, axis = 0)
        minScoreBlosum = np.min(self.BlosumArray, axis=0)
        diffScoreBlosum = maxScoreBlosum - minScoreBlosum
        for res1, rest in sorted(self.BlosumMatrix.items()):
            for res2 in sorted(rest):
                lib_res1 = res1
                lib_res2 = res2
                if lib_res1=='*':
                    lib_res1=0
                else:
                    lib_res1=ord(lib_res1)
                if lib_res2=='*':
                    lib_res2=0
                else:
                    lib_res2=ord(lib_res2)
                score = self.BlosumMatrix[res1][res2]
                aux_score = (score-minScoreBlosum[2])/diffScoreBlosum[2]
                lib_score = aux_score * (diffScoreLibrary[self.DLibraryScore]*0.8)+ minScoreLibrary[self.DLibraryScore]
                blosumLibrary.append([0, 0, 0, 0, lib_res1, lib_res2, int(lib_score)])

        #blosumLibrary = [(0, 0, 0, 0, res1, res2, self.BlosumMatrix[res1][res2]) for res1, res2 in sorted(self.BlosumMatrix.items())]
        new_train_lib= np.concatenate((train_lib,blosumLibrary))

        return new_train_lib



    def LoadBlosumMatrix(self, version) -> bl.BLOSUM:
        """ Load the Blodum Matrix of desired version using blosum package
        :param version: Blosum matrix version to load.
        :return: BLOSUM class object
        """

        ## Create Blosum object
        self.BlosumMatrix = bl.BLOSUM(version)

        if self.Classification:
            self.BlosumMatrix['-']['-'] = 8.0  # Add missing level for categories

        return self.BlosumMatrix


    def GenerateOriginalBlosumMatrix(self) -> []:
        """ Function for converting Blosum Matrix into an Array, using residues as keys. It removes * and J residues
        :return: blosum matrix (Array)
        """
        blosumArray = []
        for res1, rest in sorted(self.BlosumMatrix.items()):
            if (res1 == 'J'):
                continue;
            if (res1 == '*' or self.EmbeddingPadding):
                continue;
            for res2 in sorted(rest):
                try:
                    if (res2 == 'J'):
                        continue;
                    if (res2 != '*' or self.EmbeddingPadding):
                        blosumArray.append((ord(res1), ord(res2), self.BlosumMatrix[res1][res2]))

                except KeyError:
                    print("Error")

        #self.BlosumArray = blosumArray
        #self.BlosumNpArray = np.array(blosumArray)

        if (self.ExpandDatasetSize>0):
            blosumArray = self.GenerateExpandedOriginalBlosumMatrix(blosumArray)

        return blosumArray




    '''
    def SaveConsistencyLibraryWithoutSequences(self, Filename, library) -> None:

        # Process file
        with open(Filename, 'w') as file:

            if self.Debug: print("\nWritting Consistency Library (",Filename,"):")
            #print('library:\n',library[0:10])
            sorted_library = sorted(library, key=lambda tup: (tup[0], tup[1]))
            #print('library sorted:\n',library[0:10])

            # Read Format
            file.write(self.LibraryHeader)

            # Write number sequences.
            file.write(str(len(self.Sequences))+'\n')
            if self.Debug: print('\tSequences number:',len(self.Sequences))

            # Wirte sequences.
            for seq in self.Sequences:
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
                score = int(lib[self.DLibraryScore])

                if self.DScaleLibraryScore and score < 0:
                    score = 0
                if self.DScaleLibraryScore and score>999:
                    score = 999
                file.write('\t' + str(int(lib[2])) + '\t' + str(int(lib[3])) + '\t' + str(score) + '\t' + self.LibraryEntries4_5 + '\n')

            file.write(self.LibraryFooter)
            file.close()
    '''

    def NormalizeLibrary(self, library) -> np.array:
        return self.NormalizeDataset(library)


    def NormalizeDataset(self, dataset) -> np.array:
        """ Normalizes training dataset
        :param dataset: dataset to be normalized (np.array)
        :return: normalized dataset (np.array)
        """

        if self.DatasetNormalizationType == TDatasetNormalizationType.NormRate:
            return self.NormalizeRateDataset(dataset)
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormMaxMin:
            # Use MinMax normalization
            return self.NormalizeMinMaxDataset(dataset)
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormStdDesv:
            # Use StdDesv normalization
            return self.NormalizeStdDesvDataset(dataset)


    def NormalizeRateDataset(self, library) -> np.array:

        if self.Debug: print("\nNormalize Library:")
        #if self.Debug: print(Library[0:5])
        #Library = np.array(Library, dtype=float, ndmin=2)
        if self.Debug: print("\t",library[0:5])
        #NormLib = np.divide(library,[1,1,1,1,1,1,20])
        NormLib = library.copy()
        if self.Debug: print("\t Score/20:",NormLib[0])

        #if self.Debug: print('Max:',np.max(NormLib, axis = 0))
        #if self.Debug: print('Min:',np.min(NormLib, axis = 0))
        #if self.Debug: print('Mean:',np.mean(NormLib, axis = 0))

        self.MaxLibrary = np.max(NormLib, axis = 0)
        #if self.Debug: print("\t",self.MaxLibrary)
        NormLib = NormLib/self.MaxLibrary
        if self.Debug: print("\t Lib/Max:",NormLib[0])
        if False: NormLib = NormLib+np.array([-0.5]*(self.Inputs+self.Replicated_Entries))
        if self.Debug: print("\t Lib-0.5:",NormLib[0])

        return NormLib


    def NormalizeMinMaxDataset(self, dataset) -> np.array:
        """ Function to normalize a dataset inputs and outputs values calculating de max/min for each column anda
        calculating each normalized value as (value-min)/(max-min)
        if DNormalizeAroundZero is set the normalized values are transformed to value+(-0.5*value), i.e. is around 0
        Dataset Inputs and outputs are normalized independently basen on self.DatasetNormalizeInput and
        self.DatasetNormalizeOutput flags
        :param dataset: original dataset (np.array)
        :return: normalized dataset (np.array)
        """
        if self.Debug: print("\nNormalize Dataset:")
        if self.Debug: print(dataset[0:5])
        #dataset = np.array(dataset, dtype=float, ndmin=2)
        if self.Debug: print("\t",dataset[0:3])
        #normDataset = np.divide(dataset,[1,1,1,1,1,1,20])
        normDataset = dataset.copy()
        if self.Debug: print("\t Score/20:",normDataset[0])

        self.MaxDataset = np.max(normDataset, axis = 0)
        self.MinDataset = np.min(normDataset, axis=0)
        self.DiffDataset = self.MaxDataset - self.MinDataset
        #if self.Debug: print("\t",self.MaxDataset)

        # Normalize de dataset inputs
        if self.DatasetNormalizeInput:
            if self.Debug: print("\t INPUT Dataset:", normDataset[:, self.InputBegin:self.Inputs])
            normDataset[:, self.InputBegin:self.Inputs] = (normDataset[:, self.InputBegin:self.Inputs] - self.MinDataset[self.InputBegin:self.Inputs]) / self.DiffDataset[self.InputBegin:self.Inputs]
            if self.Debug: print("\t INPUT Dataset/Max:", normDataset[0, self.InputBegin:self.Inputs])
            if self.DNormalizeAroundZero:
                normDataset[:,0:self.Inputs] = normDataset[:, self.InputBegin:self.Inputs] + np.array([-0.5] * (self.Inputs))
                if self.Debug: print("\t INPUT Dataset-0.5:", normDataset[0, self.InputBegin:self.Inputs])

        # Normalize de dataset outputs
        if self.DatasetNormalizeOutput:
            outcol_begin = self.InputBegin + self.Inputs
            outcol_end = outcol_begin + self.Outputs
            if self.Debug: print("\t OUTPUT Dataset:", normDataset[0,outcol_begin:outcol_end])
            normDataset[:,outcol_begin:outcol_end] = (normDataset[:,outcol_begin:outcol_end]-self.MinDataset[outcol_begin:outcol_end])/self.DiffDataset[outcol_begin:outcol_end]
            if self.Debug: print("\t OUTPUT Dataset/Max:",normDataset[0,outcol_begin:outcol_end])
            if self.DNormalizeAroundZero:
                normDataset[:,outcol_begin:outcol_end] = normDataset[:,outcol_begin:outcol_end]+np.array([-0.5]*(self.Outputs))
                if self.Debug: print("\t OUTPUT Dataset-0.5:",normDataset[0,outcol_begin:outcol_end])

        if self.Debug: print(normDataset[0:5])

        return normDataset


    def NormalizeStdDesvDataset(self, dataset) -> np.array:
        """ Function to normalize a dataset inputs and outputs values calculating based on mean and standard deviation
        for each column and calculating each normalized value as (value-mean)/desv
        if DNormalizeAroundZero is set the normalized values are transformed to value+(-0.5*value), i.e. is around 0
        Dataset Inputs and outputs are normalized independently basen on self.DatasetNormalizeInput and
        self.DatasetNormalizeOutput flags
        :param dataset: original dataset (np.array)
        :return: normalized dataset (np.array)
        """
        if self.Debug: print("\nNormalize Dataset with Std Desv:")
        normDataset = dataset.copy()

        # Calcular la media y la desviación estándar
        self.MeanDataset = np.mean(normDataset, axis=0)
        self.StdDevDataset = np.std(normDataset, axis=0)

        if self.DatasetNormalizeInput:
            if self.Debug: print("\t INPUT Dataset:", normDataset[:, 0:self.Inputs])
            normDataset[:, 0:self.Inputs] = (normDataset[:, 0:self.Inputs]-self.MeanDataset[0:self.Inputs])/self.StdDevDataset[0:self.Inputs]
            if self.Debug: print("\t INPUT Dataset/Max:", normDataset[:, 0:self.Inputs])
            if self.DNormalizeAroundZero:
                normDataset[:, 0:self.Inputs] = normDataset[:, 0:self.Inputs]+np.array([-0.5]*(self.Inputs))
                if self.Debug: print("\t INPUT Dataset-0.5:", normDataset[:, 0:self.Inputs])

        if self.DatasetNormalizeOutput:
            outcol_begin = self.Inputs
            outcol_end = outcol_begin + self.Outputs
            if self.Debug: print("\t OUTPUT Dataset:", normDataset[:, outcol_begin:outcol_end])
            normDataset[:, outcol_begin:outcol_end] = (normDataset[:, outcol_begin:outcol_end]-self.MeanDataset[outcol_begin:outcol_end])/self.StdDevDataset[outcol_begin:outcol_end]
            if self.Debug: print("\t OUTPUT Dataset/Max:", normDataset[:, outcol_begin:outcol_end])

            if self.DNormalizeAroundZero:
                normDataset[:, outcol_begin:outcol_end] = normDataset[:, outcol_begin:outcol_end]+np.array([-0.5]*(self.Outputs))
                if self.Debug: print("\t OUTPUT Dataset-0.5:", normDataset[:, outcol_begin:outcol_end])

        if self.Debug: print(normDataset[0:5])

        return normDataset


    def NormalizeDatasetRow(self, row: np.array) -> np.array:
        norm_row = row.copy()
        incol_begin = self.InputBegin
        incol_end = incol_begin + self.Inputs
        outcol_begin = incol_end
        outcol_end = outcol_begin + self.Outputs
        if self.DatasetNormalizationType == TDatasetNormalizationType.NormRate:
            if self.DatasetNormalizeInput:
                norm_row[incol_begin:incol_end] = norm_row[incol_begin:incol_end] / self.MaxDataset[incol_begin:incol_end]
            if self.DatasetNormalizeOutput:
                norm_row[outcol_begin:outcol_end] = norm_row[outcol_begin:outcol_end] / self.MaxDataset[outcol_begin:outcol_end]
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormMaxMin:
            # Use MinMax normalization
            if self.DatasetNormalizeInput:
                norm_row[incol_begin:incol_end] = (norm_row[incol_begin:incol_end] - self.MinDataset[incol_begin:incol_end]) / self.DiffDataset[incol_begin:incol_end]
                if self.DNormalizeAroundZero:
                    norm_row[incol_begin:incol_end] = norm_row[incol_begin:incol_end] + np.array([-0.5] * (len(norm_row[incol_begin:incol_end])))
            if self.DatasetNormalizeOutput:
                norm_row[outcol_begin:outcol_end] = (norm_row[outcol_begin:outcol_end] - self.MinDataset[outcol_begin:outcol_end]) / self.DiffDataset[outcol_begin:outcol_end]
                if self.DNormalizeAroundZero:
                    norm_row[outcol_begin:outcol_end] = norm_row[outcol_begin:outcol_end] + np.array([-0.5] * (len(norm_row[outcol_begin:outcol_end])))
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormStdDesv:
            # Use StdDesv normalization
            if self.DatasetNormalizeInput:
                norm_row[incol_begin:incol_end] = (norm_row[incol_begin:incol_end]-self.MeanDataset[0:len(norm_row[incol_begin:incol_end])])/self.StdDevDataset[0:len(norm_row[incol_begin:incol_end])]
                if self.DNormalizeAroundZero:
                    norm_row[incol_begin:incol_end] = norm_row[incol_begin:incol_end]+np.array([-0.5]*(len(norm_row[incol_begin:incol_end])))
            if self.DatasetNormalizeOutput:
                norm_row[outcol_begin:outcol_end] = (norm_row[outcol_begin:outcol_end]-self.MeanDataset[0:len(norm_row[outcol_begin:outcol_end])])/self.StdDevDataset[0:len(norm_row[outcol_begin:outcol_end])]
                if self.DNormalizeAroundZero:
                    norm_row[outcol_begin:outcol_end] = norm_row[outcol_begin:outcol_end]+np.array([-0.5]*(len(norm_row[outcol_begin:outcol_end])))

        return norm_row


    def DesnormalizeLibrary(self, library) -> np.array:

        if self.Debug: print("\nNormalize Library:")
        if False:
            res_unorm = library-np.array([+0.5]*(self.Inputs+self.Replicated_Entries))
        else:
            res_unorm = library
        res_unorm = res_unorm*self.MaxLibrary

        return res_unorm


    def DenormalizeDataset(self, dataset) -> np.array:
        """ Denormalizes training dataset
        :param dataset: normalized dataset (np.array)
        :return: denormalized dataset (np.array)
        """
        if self.DatasetNormalizationType == TDatasetNormalizationType.NormRate:
            return self.DenormalizeRateDataset(dataset)
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormMaxMin:
            # Using MinMax denormalization
            return self.DenormalizeMinMaxDataset(dataset)
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormStdDesv:
            # Using stddesv denormalization
            return self.DenormalizeStdDesvDataset(dataset)

        return dataset


    def DenormalizeRateDataset(self, data) -> np.array:
        """ Function to denormalize a dataset inputs and outputs values calculating each normalized value as value*(max-min)
        :param dataset: normalized dataset (np.array)
        :return: denormalized dataset (np.array)
        """

        dataset = data.copy()
        if self.Debug: print("\nNormalize Library:")
        if self.DatasetNormalizeInput:
            if False:
                res_unorm = dataset-np.array([+0.5]*(self.Inputs+self.Replicated_Entries))
            else:
                res_unorm = dataset
            res_unorm = res_unorm*self.MaxLibrary

        # Denormalize outputs
        if self.DatasetNormalizeOutput:
            outcol_begin = self.Inputs+self.Replicated_Entries
            outcol_end = outcol_begin + self.Outputs
            if self.DNormalizeAroundZero:
                if self.Debug: print("\t OUTPUT Dataset-0.5:", dataset[:, outcol_begin:outcol_end])
                res_unorm[:, outcol_begin:outcol_end] = dataset[:, outcol_begin:outcol_end] + np.array(
                    [+0.5] * (self.Outputs))
            else:
                res_unorm = dataset
            res_unorm[:, outcol_begin:outcol_end] = (res_unorm[:, outcol_begin:outcol_end] * self.MaxLibrary[
                                                                                             outcol_begin:outcol_end])
            if self.Debug: print("\t OUTPUT Dataset:", res_unorm[:, outcol_begin:outcol_end])

        return res_unorm


    def DenormalizeMinMaxDataset(self, data) -> np.array:
        """ Function to denormalize a dataset inputs and outputs values calculating each normalized value as (value*(max-min))+min
        if DNormalizeAroundZero is set the normalized values are transformed to value+(0.5*value), i.e. is around 0
        Dataset Inputs and outputs are denormalized independently basen on self.DatasetNormalizeInput and
        self.DatasetNormalizeOutput flags
        :param dataset: original normalized dataset (np.array)
        :return: denormalized dataset (np.array)
        """
        if self.Debug: print("\nNormalize dataset:")

        dataset = data.copy()
        # Denormalize inputs
        if self.DatasetNormalizeInput:
            if self.DNormalizeAroundZero:
                if self.Debug: print("\t INPUT Dataset-0.5:", dataset[:, 0:self.Inputs])
                res_unorm = dataset[:, 0:self.Inputs] + np.array([+0.5] * (self.Inputs))
            else:
                res_unorm = dataset
            res_unorm[:, 0:self.Inputs] = (res_unorm[:, 0:self.Inputs] * self.DiffDataset[0:self.Inputs]) + self.MinDataset[0:self.Inputs]
            if self.Debug: print("\t INPUT Dataset:", res_unorm[:, 0:self.Inputs])

        # Denormalize outputs
        if self.DatasetNormalizeOutput:
            outcol_begin = self.Inputs
            outcol_end = outcol_begin + self.Outputs
            if self.DNormalizeAroundZero:
                if self.Debug: print("\t OUTPUT Dataset-0.5:", dataset[:, outcol_begin:outcol_end])
                res_unorm[:, outcol_begin:outcol_end] = dataset[:, outcol_begin:outcol_end] + np.array(
                    [+0.5] * (self.Outputs))
            else:
                res_unorm = dataset
            res_unorm[:, outcol_begin:outcol_end] = (res_unorm[:, outcol_begin:outcol_end] * self.DiffDataset[outcol_begin:outcol_end]) + self.MinDataset[outcol_begin:outcol_end]
            if self.Debug: print("\t OUTPUT Dataset:", res_unorm[:, outcol_begin:outcol_end])

        return res_unorm


    def DenormalizeStdDesvDataset(self, data) -> np.array:
        """ Function to normalize a dataset inputs and outputs values calculating based on mean and standard deviation
        for each column and calculating each normalized value as (value*desv)+mean)
        If DNormalizeAroundZero is set the normalized values are transformed to value+(0.5*value), i.e. is around 0
        Dataset Inputs and outputs are denormalized independently basen on self.DatasetNormalizeInput and
        self.DatasetNormalizeOutput flags
        :param dataset: original normalized dataset (np.array)
        :return: denormalized dataset (np.array)
        """

        if self.Debug: print("\nNormalize dataset:")

        dataset = data.copy()
        # Denormalize dateset Inputs
        if self.DatasetNormalizeInput:
            if self.DNormalizeAroundZero:
                if self.Debug: print("\t INPUT Dataset-0.5:", dataset[:, 0:self.Inputs])
                res_unorm = dataset[:, 0:self.Inputs] + np.array([+0.5] * (self.Inputs))
            else:
                res_unorm = dataset
            res_unorm[:, 0:self.Inputs] = (res_unorm[:, 0:self.Inputs]*self.StdDevdataset[0:self.Inputs]) + self.MeanDataset[0:self.Inputs]
            if self.Debug: print("\t INPUT Dataset:", res_unorm[:, 0:self.Inputs])

        # Denormalize dateset outputs
        if self.DatasetNormalizeOutput:
            outcol_begin = self.Inputs
            outcol_end = outcol_begin + self.Outputs
            if self.DNormalizeAroundZero:
                if self.Debug: print("\t OUTPUT Dataset-0.5:", dataset[:, outcol_begin:outcol_end])
                res_unorm[:, outcol_begin:outcol_end]= dataset[:, outcol_begin:outcol_end] + np.array([+0.5] * (self.Outputs))
            else:
                res_unorm = dataset
            res_unorm[:, outcol_begin:outcol_end] = (res_unorm[:, outcol_begin:outcol_end]*self.StdDevdataset[outcol_begin:outcol_end]) + self.MeanDataset[outcol_begin:outcol_end]
            if self.Debug: print("\t OUTPUT Dataset:", res_unorm[:, outcol_begin:outcol_end])

        return res_unorm



    def DenormalizeResults(self, results) -> np.array:
        """ Denormalizes training dataset results/output (scores)
        :param dataset: normalized dataset results (np.array)
        :return: denormalized dataset results (np.array)
        """

        if self.DatasetNormalizationType == TDatasetNormalizationType.NormRate:
            return self.DenormalizeRateDataset(results)
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormMaxMin:
            # Use MinMax normalization
            return self.DenormalizeMinMaxResults(results)
        elif self.DatasetNormalizationType == TDatasetNormalizationType.NormStdDesv:
            # Use StdDesv normalization
            return self.DenormalizeStdDesvResults(results)



    def DenormalizeMinMaxResults(self, results) -> np.array:
        """ Function to denormalize a dataset results values (outputs) calculating each normalized
        value as (value*(max-min))+min
        if DNormalizeAroundZero is set the normalized values are transformed to value+(0.5*value), i.e. is around 0
        :param dataset: original normalized dataset results (np.array)
        :return: denormalized dataset results (np.array)
        """
        if self.Debug: print("\nNormalize results:")

        # If output normalization in not activated return original results
        if not self.DatasetNormalizeOutput:
            return results

        if self.DNormalizeAroundZero:
            res_unorm = results + np.array([+0.5] * (self.Outputs))
        else:
            res_unorm = results
        res_unorm = (res_unorm*self.DiffDataset[self.DatasetScore]) + self.MinDataset[self.DatasetScore]

        return res_unorm


    def DenormalizeStdDesvResults(self, results) -> np.array:
        """ Function to normalize a dataset results values (outputs) calculating based on mean and standard deviation
        for each column and calculating each normalized value as (value*desv)+mean)
        If DNormalizeAroundZero is set the normalized results are transformed to value+(0.5*value), i.e. is around 0
        :param dataset: original normalized dataset (np.array)
        :return: denormalized dataset (np.array)
        """

        if self.Debug: print("\nNormalize results:")

        # If output normalization in not activated return original results
        if not self.DatasetNormalizeOutput:
            return results

        if self.DNormalizeAroundZero:
            res_unorm = results + np.array([+0.5] * (self.Outputs))
        else:
            res_unorm = results
        res_unorm = (res_unorm*self.StdDevresults[self.DatasetScore]) + self.MeanDataset[self.DatasetScore]

        return res_unorm


    def ScaleResults(self, results) -> np.array:
        '''
        Denormalize/scale results using the original dataset factors.
        :param results: results array.
        :return: scaled results array.
        '''

        if self.Debug: print("\nScaled results:")

        maxResults = np.max(results, axis = 0)
        minResults = np.min(results, axis=0)
        diffResults = maxResults - minResults

        results_scaled = results
        # First, scale the results between 1 and 0
        results_scaled = (results-minResults)/diffResults
        # Second, scale results using similar factor that in the original dataset.
        results_scaled = (results_scaled * self.DiffDataset[self.DatasetScore]) + self.MinDataset[self.DatasetScore]

        return results_scaled


    def ScaleOutput(self, results_orig, outcol_begin=None, n_outputs=None, min_scale=None, width_scale=None ) -> np.array:
        '''
        Denormalize/scale the output using the original dataset factors.
        :param results: Dataset
        :return: modify dataset.
        '''

        if outcol_begin == None:
            outcol_begin = self.Inputs

        if n_outputs == None:
            outcol_end = outcol_begin + self.Outputs
        else:
            outcol_end = outcol_begin + n_outputs

        if min_scale == None:
            min_scale = self.MinDataset[outcol_begin:outcol_end]

        if width_scale == None:
            width_scale = self.DiffDataset[outcol_begin:outcol_end]

        if self.Debug: print("\nScaled results:")

        maxResults = np.max(results_orig, axis = 0)
        minResults = np.min(results_orig, axis=0)
        diffResults = maxResults - minResults

        ##outcol_begin = self.Inputs
        ##outcol_end = outcol_begin + self.Outputs
        results = results_orig.copy()
        results_normalized = np.array(results)
        results_scaled = np.array(results)
        # First, scale the results between 1 and 0
        results_normalized[:, outcol_begin:outcol_end] = (results_orig[:, outcol_begin:outcol_end]-minResults[outcol_begin:outcol_end])/diffResults[outcol_begin:outcol_end]
        # Second, scale results using similar factor that in the original dataset.
        results_scaled[:, outcol_begin:outcol_end]= (results_normalized[:, outcol_begin:outcol_end] * width_scale ) + min_scale

        return results_scaled

    def LibraryReplicateEntries(self, library) -> np.array:

        replicated_Library = library.copy()
        if self.Replicated_Entries>0 :
            score_col = [row[6] for row in replicated_Library]
            if self.Replicated_Columns == None:
                self.Replicated_columns = random.sample(range(self.Inputs), self.Replicated_Entries)
            else:
                replicated_columns = self.Replicated_Columns
            #replicated_columns.sort()
            if self.Debug: print("Original Replicated_Columns:",replicated_columns)
            for col in range(self.Replicated_Entries):
                replicated_Library = np.insert(replicated_Library, replicated_columns[col]+col, score_col, axis=1)
                replicated_columns[col] += col

            self.Score_Columns = replicated_columns
            self.Score_Columns.append(self.Inputs+self.Replicated_Entries-1)

            if False or self.Debug: print("Replicated_Entries:",self.Replicated_Entries)
            if False or self.Debug: print("Replicated_Columns:",replicated_columns)
            if False or self.Debug: print("Replicated_Library:",replicated_Library[0:10])
            if False or self.Debug: print("Score_Columns:",self.Score_Columns)

        return(replicated_Library)


    # Library dataset definition
    class LibraryDataset(Dataset):
        # load the dataset
        def __init__(self, library):
            # load the csv file as a dataframe
            #df = read_csv(path, header=None)
            # store the inputs and outputs
            #print('[LibraryDataset] library:\n', library[0:10])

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
        def get_splits(self, n_test=1):
            # determine sizes
            test_size = round(n_test * len(self.X))
            train_size = len(self.X) - test_size
            # calculate the split
            return random_split(self, [train_size, test_size])

    # Library dataset definition without sequences
    class LibraryDatasetWithoutSequences(Dataset):
        # load the dataset
        def __init__(self, library):
            # load the csv file as a dataframe
            #df = read_csv(path, header=None)
            # store the inputs and outputs
            print('[LibraryDataset] library:\n', library[0:10])

            self.X = library[:,0:4].astype('float32')
            self.y = library[:,4].astype('float32')
            # ensure target has the right shape
            self.y = self.y.reshape((len(self.y), 1))

        # number of rows in the dataset
        def __len__(self):
            return len(self.X)

        # get a row at an index
        def __getitem__(self, idx):
            return [self.X[idx], self.y[idx]]

        # get indexes for train and test rows
        def get_splits(self, n_test=1):
            # determine sizes
            test_size = round(n_test * len(self.X))
            train_size = len(self.X) - test_size
            # calculate the split
            return random_split(self, [train_size, test_size])

    # Library dataset with Score definition
    class LibraryDatasetWithScore(Dataset):
        # load the dataset
        def __init__(self, library):
            # load the csv file as a dataframe
            #df = read_csv(path, header=None)
            # store the inputs and outputs
            self.X = library[:,0:7].astype('float32')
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


    class MirrorLibraryDataset(Dataset):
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

    def SetTrainingData(self, data) -> None:

        self.TrainingDataset = data.copy()

        if self.DNN_Architecture == DnnArchitecture.Autoencoder:
            self.DNN_Dataset = self.MirrorLibraryDataset(data)
            self.DNN_Dataloader = DataLoader(self.DNN_Dataset, batch_size=self.BatchSize, shuffle=self.ShuffleTrainingData)
        elif self.DNN_Architecture == DnnArchitecture.MLP or self.DNN_Architecture == DnnArchitecture.Generic:
            if self.Include_Score:
                self.DNN_Dataset = self.LibraryDatasetWithScore(data)
            else:
                if not self.Include_Sequences:
                    self.DNN_Dataset = self.LibraryDatasetWithoutSequences(data)
                else:
                    self.DNN_Dataset = self.LibraryDataset(data)
                self.DNN_Dataloader = DataLoader(self.DNN_Dataset, batch_size=self.BatchSize, shuffle=self.ShuffleTrainingData)
        else:
            print("Error: Uknown architecture ", self.DNN_Architecture.name)

    def CheckDNNDevice(self) -> None:

        # Check that MPS is available
        if self.DNN_Required_Hardware == "mps" and torch.backends.mps.is_available():
            self.DNN_Device = torch.device("mps")
            self.DNN_Device_Type = "mps"
        # Check that Cuda is available
        elif self.DNN_Required_Hardware == "cuda" and torch.cuda.is_available():
                self.DNN_Device = torch.device("cuda")
                self.DNN_Device_Type = "cuda"
        else:
                # CPU otherwise
                self.DNN_Device = torch.device("cpu")
                self.DNN_Device_Type = "cpu"

        print("#### MPS Available: " + str(torch.backends.mps.is_available()))
        print("#### Cuda Available: " +str(torch.cuda.is_available()))
        #print("#### CPU Available: "+ str(torch.backends.cpu.is_available()))


    def InitDeepNeuronalNetwork(self) -> Error:

        self.CheckDNNDevice()
        print("DNN Device: "+self.DNN_Device_Type.upper())

        if self.DNN_Architecture == DnnArchitecture.Autoencoder:
            self.CreateAutoencoderArchitecture()
        elif self.DNN_Architecture == DnnArchitecture.MLP:
            self.CreateMLPArchitecture()
        elif self.DNN_Architecture == DnnArchitecture.Generic:
            self.CreateGenericArchitecture()
        else:
            return Error.ErrUnknownArchitecture

        print("DNN Architecture:")
        print(self.DNN_Model)
        self.DNN_Architecture_Size = self.CalculateArchitectureSize(self.DNN_Model)
        print("DNN Architecture Size: {:.3f}MB".format(self.DNN_Architecture_Size))

        summary(self.DNN_Model, input_size=(self.BatchSize, self.Inputs), dtypes=[torch.long])

        return Error.Ok


    def CreateGenericArchitecture(mainself) -> None:

        if mainself.Debug: print('CreateGenericArchitecture()')

        Layers = nn.ModuleList()
        Activations = nn.ModuleList()

        # model definition
        class Generic(Module):
            # define model elements
            def __init__(self):
                super(Generic, self).__init__()
                self.input_size = mainself.Inputs
                self.output_size = mainself.Outputs
                layers: List[nn.Module] = []

                # Embedding layers
                if (mainself.EmbeddingLayer):
                    if (mainself.OptimizerType == DnnOptimizer.SparseADAM):
                        self.embedding = torch.nn.Embedding(mainself.EmbeddingSize, mainself.EmbeddingDims,
                                                            mainself.EmbeddingPaddingIdx, sparse=True)
                    else:
                        self.embedding = torch.nn.Embedding(mainself.EmbeddingSize, mainself.EmbeddingDims, mainself.EmbeddingPaddingIdx)
                    self.input_size =  mainself.EmbeddingDims

                # Inners layers
                for l in range(len(mainself.Layers_Size)):
                    if True or mainself.Debug: print('Create Layer',l,'de',len(mainself.Layers_Size),':',mainself.Layers_Dropout[l], mainself.Layers_Size[l], mainself.Layers_Types[l], mainself.Layers_Activation[l] )
                    # Dropout
                    if mainself.Layers_Dropout[l]>0:
                        layers.append(nn.Dropout(float(mainself.Layers_Dropout[l])))
                    # Layer
                    if mainself.EmbeddingLayer and l==0:
                        layer_inputs = mainself.Inputs * mainself.EmbeddingDims
                    else:
                        layer_inputs = mainself.Inputs if l == 0 else int(mainself.Layers_Size[l - 1])
                    layer_outputs = mainself.Outputs if l==len(mainself.Layers_Size) else int(mainself.Layers_Size[l])
                    if True or mainself.Debug: print('Layer Type:',mainself.Layers_Types[l])
                    if (mainself.Layers_Types[l]==DnnLayerType.Linear):
                        Layers.append(Linear(layer_inputs, layer_outputs))
                    elif (mainself.Layers_Types[l] == DnnLayerType.Bilinear):
                        Layers.append(Bilinear(layer_inputs, layer_outputs))
                    else:
                        print("Error: Uknown layer", l, " type", mainself.Layers_Types[l])
                    layers.append(Layers[l])

                    # Acitvation
                    if True or mainself.Debug: print("Activation:",mainself.Layers_Activation[l])
                    if l<len(mainself.Layers_Size):
                        if (mainself.Layers_Activation[l]==DnnLayerActivation.ReLU):
                            Activations.append(ReLU())
                        elif (mainself.Layers_Activation[l] == DnnLayerActivation.ELU):
                            Activations.append(ELU())
                        elif (mainself.Layers_Activation[l] == DnnLayerActivation.Sigmoid):
                            Activations.append(Sigmoid())
                        elif (mainself.Layers_Activation[l] == DnnLayerActivation.Tanh):
                            Activations.append(Tanh())
                        elif (mainself.Layers_Activation[l] == DnnLayerActivation.Softmax):
                            Activations.append(Softmax())
                        else:
                            print("Error: Uknown activation layer ", l, " type", mainself.Layers_Activation[l])
                    layers.append(Activations[l])

                self.layers: nn.Module = nn.Sequential(*layers)

            # forward propagate input
            def forward(self, X):
                #return self.layers(X)

                # Embedding layers
                if (mainself.EmbeddingLayer):
                    #X1 = self.embedding(X).view((1, -1))
                    X2 = self.embedding(X).view((-1, mainself.Inputs * mainself.EmbeddingDims))
                    X=X2
                # Inners layers
                Xnext = X
                for layer, activ in zip(Layers, Activations):
                  X = Xnext
                  Xlayer = layer(X)
                  Xnext = activ(Xlayer)
                X = layer(X)

                return X

        mainself.DNN_Model = Generic().to(mainself.DNN_Device)
        if mainself.Debug: print(mainself.DNN_Model)
        mainself.DNN_Criterion = nn.MSELoss()
        mainself.InitOptimizer()


    def CreateMLPArchitecture(mainself) -> None:
    # https://machinelearningmastery.com/pytorch-tutorial-develop-deep-learning-models/

        # model definition
        class MLP(Module):
            # define model elements
            def __init__(self, n_inputs):
                super(MLP, self).__init__()
                n_inputs = mainself.Inputs
                n_outputs = mainself.Outputs
                layer1_in = mainself.Layers_Size[0]
                layer2_in = mainself.Layers_Size[1]
                layer3_in = 1
                if len(mainself.Layers_Size)>2:
                    layer3_in = mainself.Layers_Size[2]
                nn.Dropout(mainself.NeuralNetworkDropProbability)
                # input to first hidden layer
                self.hidden1 = Linear(n_inputs, layer1_in)
                xavier_uniform_(self.hidden1.weight)
                self.act1 = Sigmoid()
                # second hidden layer
                self.hidden2 = Linear(layer1_in, layer2_in)
                xavier_uniform_(self.hidden2.weight)
                self.act2 = Sigmoid()
                if len(mainself.Layers_Size)>2:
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
                if len(self.self.Layers_Size)>2:
                    X = self.hidden3(X)
                    X = self.act3(X)
                X = self.output(X)
                return X

        mainself.DNN_Model = MLP(mainself.Inputs).to(mainself.DNN_Device)
        mainself.DNN_Criterion = nn.MSELoss()
        mainself.InitOptimizer()


    def CreateAutoencoderArchitecture(mainself) -> None:

        # Define model architecture and reconstruction loss
        n = 7 + mainself.Replicated_Entries
        d1 = int(n*1.5)  # for denoising AE (over-complete hidden layer)
        d2 = n + 2
        d1 = int(n*1.3)
        d2 = n - 2

        class Autoencoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    #nn.Dropout(self.NeuralNetworkDropProbability),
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

        mainself.DNN_Model = Autoencoder().to(mainself.DNN_Device)
        mainself.DNN_Criterion = nn.MSELoss()
        mainself.InitOptimizer()


    def CreateOriginalAutoencoderArchitecture(mainself) -> None:

        # Define model architecture and reconstruction loss
        n = 7
        d = 5  # for denoising AE (over-complete hidden layer)

        class Autoencoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    #nn.Dropout(self.NeuralNetworkDropProbability),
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

        mainself.DNN_Model = Autoencoder().to(mainself.DNN_Device)
        mainself.DNN_Criterion = nn.MSELoss()
        mainself.InitOptimizer()


    def CalculateArchitectureSize(self, model) -> float:
        '''
        Function to estimate DNN architecture size
        :return:  Architecture size in MBs (float)
        '''
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        size_all_mb = (param_size + buffer_size) / (1024**2)
        return size_all_mb


    def InitOptimizer(self) -> None:

        if (self.OptimizerType == DnnOptimizer.ADAM):
          self.DNN_Optimizer = Adam(self.DNN_Model.parameters(), lr=self.LearningRate)
        elif (self.OptimizerType == DnnOptimizer.SparseADAM):
          # Optimizador SparseAdam
          self.DNN_Optimizer = SparseAdam(self.DNN_Model.embedding.parameters(), lr=self.LearningRate)
        elif (self.OptimizerType == DnnOptimizer.SGD):
          self.DNN_Optimizer = SGD(self.DNN_Model.parameters(), lr=self.LearningRate, momentum=self.Momentum)
        else:
          print("Error: Uknown optimizer type", self.OptimizerType.name)

    # Save & Restore DNN model
    def CheckpointModel(self, epoch: int):
        filename = self.DCheckpointDirectory + self.ExperimentName + '_' + self.DatasetName + "_Exec" + str(self.CurrentExecNumber) + '_Epoch' + str(epoch) + self.DModelsExtension
        self.SaveModel(self.DNN_Model, filename)
        self.RemoveFileCheckpoint(self.PreviousCheckPointFile)
        self.PreviousCheckPointFile = filename

    def ResumeModel(self, epoch: int):
        filename = self.DCheckpointDirectory + self.ExperimentName + '_' + self.DatasetName + "_Exec" + str(self.CurrentExecNumber)  + '_Epoch' + str(epoch) + self.DModelsExtension
        self.LoadModel(self.DNN_Model, filename)

    def RemoveFileCheckpoint(self, checkpoint_filename):
        if os.path.exists(checkpoint_filename):
            os.remove(checkpoint_filename)
        else:
            print(f"Checkpoint not found '{checkpoint_filename}' not found.")

    def RemoveEpochCheckpointFile(self, epoch: int):
        filename = self.DCheckpointDirectory + self.ExperimentName + '_' + self.DatasetName + "_Exec" + str(self.CurrentExecNumber) + '_Epoch' + str(epoch) + self.DModelsExtension
        if os.path.exists(filename):
            os.remove(filename)
        else:
            print(f"Checkpoint not found '{filename}' not found.")

    def SaveDnnModel(self, epoch: int):
        if self.DatasetName is None:
            filename = self.DModelsDirectory + self.ExperimentName + "_Exec" + str(self.CurrentExecNumber)  + '_Epoch' + str(epoch)  + self.DModelsExtension
        else:
            filename = self.DModelsDirectory + self.ExperimentName + '_' + self.DatasetName + "_Exec" + str(self.CurrentExecNumber)  + '_Epoch' + str(epoch) + self.DModelsExtension
        self.SaveModel(self.DNN_Model, filename)

    def LoadDnnModel(self):
        filename = self.DModelsDirectory + self.ExperimentName  + '_' + self.DatasetName + self.DModelsExtension
        self.LoadModel(self.DNN_Model, filename)

    def SaveModel(self, model, filename):
        torch.save(model.state_dict(), filename)

    def LoadModel(self, model, filename):
        model.load_state_dict(torch.load(filename))


    def TrainNeuronalNetwork(self, library_filename, dnn_library_filename) -> None:
        # Train neuronal network
        if self.Debug: print('\nTraining Neuronal Network:')
        # init progress bar
        progress_bar = tqdm(total=self.Epochs, desc="Processing")
        progress_bar.set_description(f"\nEpochs ")
        X_size = self.TrainingDataset.shape[0]
        self.DNN_TC_Score = 0

        # Init training
        startTrainingTime = time.time()
        TrainingSpeed = 0
        TrainingError = self.DMaxError
        BestAccuraccy = self.DMaxError
        BestLost = self.DMaxError
        BestEpoch = 0
        BestEpochAccuracy = 0
        BestEpochLoss = 0
        BestEpochAccuracyLoss = 0
        self.DNN_Model.train()  # Activate training mode
        nn.Dropout(self.NeuralNetworkDropProbability)  # Set inputs dropout probability

        # Do training for N epochs
        for self.CurrentEpoch in range(1,self.Epochs+1):
            batch = 1
            totalLoss = 0
            totalAcc = 0
            mean_error = 0

            for data, result in self.DNN_Dataloader:
                # ===================forward=====================
                # Train batch and obtain error, loss and accuracy
                (error, loss, acc) = self.TrainBatch(batch, data, result, "Before Training")
                totalLoss += loss * len(data)
                totalAcc += acc  * len(data)
                mean_error += error  * len(data)
                '''                
                rows = data.size(dim=0)
                data_noise = data
                if self.RandomDropScoreEntries:
                    if self.RandomDropScoreEntriesProbability<1.0:
                        indices = np.random.randint(0, rows, size=int(rows * self.RandomDropScoreEntriesProbability))
                    else:
                        indices = range(self.DScoreEntry, rows)
                    if not self.Include_Score:
                        for col in range(self.Replicated_Entries+1):
                            data_noise[indices,self.Score_Columns[col]] = 0.5
                    else:
                        data_noise[indices, self.DScoreEntry] = 0.5
                if self.DNN_Required_Hardware != "cpu":
                    data_noise = data_noise.to(self.DNN_Device)
                    result = result.to(self.DNN_Device)
                # To-Do: Random Score
                output = self.DNN_Model(data_noise.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
                self.Loss = self.DNN_Criterion(output.float(), result.float())
                if batch==1:
                    torch.set_printoptions(threshold=10_000)
                    torch.set_printoptions(linewidth=self.BatchSize)
                    if self.Debug: print(f'Output {batch}: \t {output}')
                    if self.Debug: print(f'Result {batch}: \t {result}')
                if (int((self.CurrentEpoch)%500) == 0 or self.CurrentEpoch==self.Epochs) and batch==2:
                    if self.DNN_Required_Hardware != "cpu":
                        mean_error = math.sqrt(mean_squared_error(output.cpu().detach().numpy(),result.cpu().detach().numpy()))
                    else:
                        mean_error = math.sqrt(
                            mean_squared_error(output.detach().numpy(), result.detach().numpy()))
                    i =0
                    for d,o,r in zip(data.detach().numpy(),output.cpu().detach().numpy(),result.cpu().detach().numpy()):
                        df = [ '%.3f' % elem for elem in d ]
                        if self.DNN_Architecture == DnnArchitecture.Autoencoder:
                            out = ''
                            for col in range(self.Replicated_Entries+1):
                                out = out + "{:.3f}".format(o[self.Score_Columns[col]])
                                if col != self.Replicated_Entries:
                                    out += ' '
                            if self.Debug: print("{0}:{1}{2}-> Data:{3} Out:({4}) Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(self.CurrentEpoch,batch,i,df,out,r[self.Score_Columns[0]],float(r[6]-o[6]),self.Loss.item(),mean_error))
                        else:
                            if self.Debug: print("{0}:{1}{2}-> Data:{3} Out:{4:.3f} Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(self.CurrentEpoch,batch,i,df,o[0],r[0],float(r[0]-o[0]),self.Loss.item(),mean_error))
                        i += 1
                '''
                # ===================backward====================
                self.DNN_Optimizer.zero_grad()
                self.Loss.backward()
                self.DNN_Optimizer.step()
                batch += 1

            # ===================log========================
            endTrainingTime = time.time()
            slapsedTrainingTime = endTrainingTime - startTrainingTime
            if self.DoAlignment and (self.CurrentEpoch==1 or int((self.CurrentEpoch) % self.DoAlignmentSteps)==0):
                TrainingError, self.DNN_TC_Score = self.Do_DNN_Alignment(library_filename, dnn_library_filename+'_tmp', False)
                if self.Debug: print(f'[{slapsedTrainingTime:.3f}] Epoch [{self.CurrentEpoch}/{self.Epochs}], loss:{self.Loss.item():.4f}, Error:{TrainingError:.3f}% ==> TCoffe Score:{self.DNN_TC_Score}/{self.TCoffee_TCS_score}', end='\n')
            elif int((self.CurrentEpoch)%10) == 0 and self.Debug:
                print(f'[{slapsedTrainingTime:.3f}] Epoch [{self.CurrentEpoch}/{self.Epochs}], loss:{self.Loss.item():.4f}', end='\n')

            loss = totalLoss / X_size
            acc = totalAcc / X_size
            error = mean_error / X_size
            bestA=''
            bestL=''
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyEpochs and
                error < BestAccuraccy):
                    BestAccuraccy = error
                    BestEpoch = self.CurrentEpoch
                    self.CheckpointModel(self.CurrentEpoch)
                    bestA="***"
            if ((self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyThreshold or
                   self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracy or
                   self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyLoss or
                   self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyLossThreshold or
                   self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyThresholdandLoss)
                  and error < BestAccuraccy):
                    BestAccuraccy = error
                    BestEpoch = self.CurrentEpoch
                    BestEpochAccuracy = self.CurrentEpoch
                    self.CheckpointModel(self.CurrentEpoch)
                    bestA="***"
            if ( (self.TrainingEndCondition == TTrainingEndConditionType.EndbyLossThreshold or
                    self.TrainingEndCondition == TTrainingEndConditionType.EndbyLoss or
                    self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyLoss or
                   self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyLossThreshold or
                   (self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyThresholdandLoss and  BestEpoch != self.CurrentEpoch ) )
                   and loss < BestLost):
                    BestLost = loss
                    BestEpoch = self.CurrentEpoch
                    BestEpochLoss = self.CurrentEpoch
                    self.CheckpointModel(self.CurrentEpoch)
                    bestL="***"
            if (bestA=='***' and bestL=='***'):
                BestEpochAccuracyLoss = self.CurrentEpoch

            if self.CurrentEpoch==1 or int((self.CurrentEpoch) % self.DProgressSteps)==0:
                #progress_bar.set_description(f"\nEpoch [{self.CurrentEpoch}/{self.Epochs}]")
                #progress_bar.update(self.DProgressSteps)
                progress_bar.n = self.CurrentEpoch

                progress_bar.set_postfix(
                    DatasetName=self.DatasetName,
                    loss=float(loss*100),
                    error=float(error * 100),
                    DNN_TC_Score=self.DNN_TC_Score,
                    TC_Score=self.TCoffee_TCS_score,
                    errorBest=BestAccuraccy*100,
                    lossBest=BestLost,
                    errorThr=(BestEpochAccuracy-self.CurrentEpoch),
                    lossThr=(BestEpochLoss-self.CurrentEpoch),
                    zA=bestA,
                    zL=bestL,
                )

            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracy and
                error<self.EndCondMaxValue):
                break
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyLoss and
                (loss*100)<self.EndCondMaxValue):
                break
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyLoss and
                bestA=='***' and bestL=='***'):
                break
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyThreshold and
                (self.CurrentEpoch-BestEpoch) > self.EndCondEpochsWithoutImprovement):
                break
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyLossThreshold and
                (self.CurrentEpoch-BestEpoch) > self.EndCondEpochsWithoutImprovement):
                break
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyLossThreshold and
                ((self.CurrentEpoch-BestEpochAccuracy) > self.EndCondEpochsWithoutImprovement and
                 (self.CurrentEpoch-BestEpochLoss) > self.EndCondEpochsWithoutImprovement ) ):
                break
            if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyAccuracyThresholdandLoss and
                ((self.CurrentEpoch-BestEpochAccuracy) > self.EndCondEpochsWithoutImprovement or
                 ((loss*100)<self.EndCondMaxValue)) ):
                break


        # Reload Best Model
        if (self.TrainingEndCondition == TTrainingEndConditionType.EndbyEpochs):
            self.ResumeModel(BestEpoch)
        elif (self.TrainingEndCondition != TTrainingEndConditionType.EndbyEpochs):
            self.ResumeModel(BestEpoch)

        if (BestEpoch >0):
          self.BestEpoch = BestEpoch
        else:
            self.BestEpoch = self.CurrentEpoch

        endTrainingTime = time.time()
        self.TrainingTime = endTrainingTime - startTrainingTime
        self.TrainingSpeed = self.CurrentEpoch / self.TrainingTime
        print(f'[{self.TrainingTime:.3f}] Epoch [{self.CurrentEpoch + 1}/{self.Epochs}], Loss:{self.Loss.item():.4f}, Performance:{self.TrainingSpeed:.3f}',end='\n')



    def TrainBatch(self, batch, data, result, title) -> (float, float, float):
        """ Train a batch of data for the current neuronal network.
        :param batch: batch number (int)
        :param data: input data for the batch (tensor array)
        :param result: output/result data for the batch (tensor array)
        :param title: Training Title (string)
        :return: {mean_error, loss, acc} triplet with the mean error, loss and accuracy  for this batch
        """

        rows = data.size(dim=0)
        data_noise = data.clone()
        if self.RandomDropScoreEntries:
            if self.RandomDropScoreEntriesProbability < 1.0:
                indices = np.random.randint(0, rows, size=int(rows * self.RandomDropScoreEntriesProbability))
            else:
                indices = range(self.DScoreEntry, rows)
            if not self.Include_Score:
                for col in range(self.Replicated_Entries + 1):
                    data_noise[indices, self.Score_Columns[col]] = 0.5
            else:
                data_noise[indices, self.DScoreEntry] = 0.5

        if self.RandomDropSeqEntries:
            mask_shape = data_noise[...,self.DSequencesInputPos:(self.DSequencesInputPos+self.DSequencesNumber)].shape
            mask = (torch.rand(mask_shape) > self.RandomDropSeqEntriesProbability).float().to(data_noise.device)
            data_noise[...,self.DSequencesInputPos:(self.DSequencesInputPos+self.DSequencesNumber)] *= mask
            if self.DRandomDropCol2Entry:
                mask_shape = data_noise[...,self.DCol2InputPos].shape
                mask = (torch.rand(mask_shape) > self.DRandomDropCol2EntriesProbability).float().to(data_noise.device)
                data_noise[...,self.DCol2InputPos] *= mask

        if True or self.DNN_Required_Hardware != "cpu":
            data_noise = data_noise.to(self.DNN_Device)
            result = result.to(self.DNN_Device)
        if self.EmbeddingLayer:
            output = self.DNN_Model(data_noise.int())
        else:
            output = self.DNN_Model(data_noise.float())
        #output = self.DNN_Model(data_noise.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
        self.Loss = self.DNN_Criterion(output.float(), result.float())
        loss = self.Loss.item()
        acc = 0
        if batch == 1:
            torch.set_printoptions(threshold=10_000)
            torch.set_printoptions(linewidth=self.BatchSize)
            if self.Debug: print(f'Output {batch}: \t {output}')
            if self.Debug: print(f'Result {batch}: \t {result}')

        if self.DNN_Required_Hardware != "cpu":
            mean_error = math.sqrt(mean_squared_error(output.cpu().detach().numpy(), result.cpu().detach().numpy()))
        else:
            mean_error = math.sqrt(
                mean_squared_error(output.detach().numpy(), result.detach().numpy()))

        if (False and (int((self.CurrentEpoch) % 500) == 0 or self.CurrentEpoch == self.Epochs)) and batch == 2:
            i = 0
            for d, o, r in zip(data.detach().numpy(), output.cpu().detach().numpy(), result.cpu().detach().numpy()):
                df = ['%.3f' % elem for elem in d]
                if self.DNN_Architecture == DnnArchitecture.Autoencoder:
                    out = ''
                    for col in range(self.Replicated_Entries + 1):
                        out = out + "{:.3f}".format(o[self.Score_Columns[col]])
                        if col != self.Replicated_Entries:
                            out += ' '
                    if self.Debug: print(
                        "{0}:{1}{2}-> Data:{3} Out:({4}) Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(
                            self.CurrentEpoch, batch, i, df, out, r[self.Score_Columns[0]], float(r[6] - o[6]),
                            self.Loss.item(), mean_error))
                else:
                    if self.Debug: print(
                        "{0}:{1}{2}-> Data:{3} Out:{4:.3f} Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(
                            self.CurrentEpoch, batch, i, df, o[0], r[0], float(r[0] - o[0]), self.Loss.item(), mean_error))
                i += 1

        return mean_error, loss, acc



    def EvalutateLibrary(self, library, library_orig, nullScore, desnormalize, msg=False):
        if self.DNN_Architecture == DnnArchitecture.Autoencoder:
            if self.Replicated_Entries>0:
                return self.EvalutateLibraryAutoencoderReplicatedEntries(library, library_orig, nullScore, desnormalize, msg)
            else:
                return self.EvalutateLibraryAutoencoder(library, library_orig, nullScore, desnormalize, msg)
        elif self.DNN_Architecture == DnnArchitecture.MLP or self.DNN_Architecture == DnnArchitecture.Generic:
            if True or not self.FilterLowScores:
                return self.EvalutateLibraryMLP(library, library_orig, nullScore, desnormalize, msg)
            else:
                return self.GenerateTrainedLibrary(library, library_orig, nullScore, desnormalize, msg)
        else:
            print("Error: Uknown architecture ", self.DNN_Architecture.name)



    def EvalutateLibraryAutoencoder(self, library, library_orig, nullScore, desnormalize, msg=False) -> (float, list):

        if self.Debug and msg: print('EvalutateLibraryAutoencoder (',library[0:2], nullScore, desnormalize,')')

        results = np.empty((0, 7))
        #nn.Dropout(0)
        self.DNN_Model.eval()
        with torch.no_grad():
            #DNN_Model.eval()
            for data, result in self.DNN_Dataloader:
                rows = data.size(dim=0)
                input = data
                if nullScore:
                    indices = range(0, rows)
                    input[indices,6] = 0.5
                  #if self.Debug: print(input[0])
                if self.DNN_Required_Hardware != "cpu":
                    input = input.to(self.DNN_Device)
                res = self.DNN_Model(input.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
                #loss = self.DNN_Criterion(res.float(), result.float())
                if self.DNN_Required_Hardware != "cpu":
                    results = np.append(results,res.cpu().numpy(),axis=0)
                else:
                    results = np.append(results, res.numpy(), axis=0)

        # Desnormalize results
        if desnormalize:
            if False:
                res_norm = results-np.array([-0.5, -0.5, -0.5,-0.5, -0.5, -0.5, -0.5])
                library_orig = library-np.array([-0.5, -0.5, -0.5,-0.5, -0.5, -0.5, -0.5])
            else:
                res_norm = results
                library_orig = library
            res_norm = res_norm*self.MaxLibrary
            library_orig = library_orig*self.MaxLibrary
            #res_norm = np.multiply(res_norm,[1,1,1,1,1,1,20])
            results = res_norm

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        nn.Dropout(self.NeuralNetworkDropProbability)

        library_orig = np.array(library_orig, dtype=float, ndmin=2)
        if self.Debug and msg: print('\tResults:',results[0:5])
        if self.Debug and msg: print('\tLibrary:',library_orig[0:5])
        #error = results[:,6]-library[:,6]
        #error = error*error
        #if self.Debug: print('\tError difference:',error[0:2,])
        #if self.Debug: print('Error:',error[0:100])
        #mean_error = math.sqrt(float(error.sum()/len(error)))
        mean_error = math.sqrt(mean_squared_error(library_orig[:,6], results[:,6]))
        if self.Debug and msg: print("\tError promedio:",mean_error)
        #if self.Debug and msg: print(f'\tloss:{loss.item():.4f}')

        resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[6])) for l1, l2 in zip(library_orig, results)]

        return(mean_error, resLibrary)



    def EvalutateLibraryAutoencoderReplicatedEntries(self, library, library_orig, nullScore, desnormalize, msg=False) -> (float, list):

        if False or self.Debug: print('EvalutateLibraryAutoencoderReplicatedEntries (',library[0:2], nullScore, desnormalize,')')

        samples = 0
        results = np.empty((0, self.Inputs+self.Replicated_Entries))
        #nn.Dropout(0)
        with torch.no_grad():
            self.DNN_Model.eval()
            for data, result in self.DNN_Dataloader:
                rows = data.size(dim=0)
                input = data
                if nullScore:
                    indices = range(0, rows)
                    for col in range(self.Replicated_Entries+1):
                        input[indices,self.Score_Columns[col]] = 0.5
                  #if self.Debug: print(input[0])
                if self.DNN_Required_Hardware != "cpu":
                    input = input.to(self.DNN_Device)
                res = self.DNN_Model(input.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
                #loss = self.DNN_Criterion(res.float(), result.float())
                if self.DNN_Required_Hardware != "cpu":
                    results = np.append(results,res.cpu().numpy(),axis=0)
                else:
                    results = np.append(results, res.numpy(), axis=0)

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        #nn.Dropout(self.NeuralNetworkDropProbability)

        # Desnormalize results
        results = self.DenormalizeResults(results)
        deslibrary = self.DesnormalizeLibrary(library)
        '''
        if desnormalize:
            if False:
                results = results-np.array([-0.5]*(self.Inputs+self.Replicated_Entries))
                library = library-np.array([-0.5]*(self.Inputs+self.Replicated_Entries))
            results = results*self.MaxLibrary
            deslibrary = library*self.MaxLibrary
            #res_norm = np.multiply(res_norm,[1,1,1,1,1,1,20])
        '''
        auxScore_Columns = self.Score_Columns.copy()
        prev = auxScore_Columns[0]
        for col in range(1,self.Replicated_Entries+1):
            if (auxScore_Columns[col]==prev):
                auxScore_Columns[col]+=1
            prev = auxScore_Columns[col]
        #print("Real Score Columns: ",auxScore_Columns)
        if False or self.Debug: print('\tResults:',results[0:5])
        if False or self.Debug: print('\tLibrary:',deslibrary[0:5])
        mean_scores = np.mean(results[0:,auxScore_Columns], axis=1)
        min_scores = np.min(results[0:,auxScore_Columns], axis=1)
        max_scores = np.max(results[0:,auxScore_Columns], axis=1)
        median_scores = np.median(results[0:,auxScore_Columns], axis=1)
        std_scores = np.std(results[0:,auxScore_Columns], axis=1)
        if False or self.Debug: print(mean_scores[0:10])
        if False or self.Debug: print(min_scores[0:10])
        if False or self.Debug: print(max_scores[0:10])
        if False or self.Debug: print(median_scores[0:10])
        #mean_error = math.sqrt(float(error.sum()/len(error)))
        library_orig = np.array(library_orig, dtype=float, ndmin=2)
        self.Mean_mean_error = math.sqrt(mean_squared_error(library_orig[:,6], mean_scores))
    #mean_scores2 = mean_scores[0:5]
    #library_orig2 = library_orig[0:5,]
    #if True or self.Debug: print('\tResults 2:',library_orig2)
    #if True or self.Debug: print('\tLibrary 2:',mean_scores2)
    #mean_mean_error2 = math.sqrt(mean_squared_error(library_orig2[:,6], mean_scores2))
    #total_percentage_mean_mean_error =  mean_mean_error2 /  np.mean(mean_scores2)
    #print("mean_mean_error_2: ",mean_mean_error2)
    #print("total_percentage_mean_mean_error:",total_percentage_mean_mean_error)
        self.Mean_max_error = math.sqrt(mean_squared_error(library_orig[:,6], min_scores))
        self.Mean_min_error = math.sqrt(mean_squared_error(library_orig[:,6], max_scores))
        self.Mean_median_error = math.sqrt(mean_squared_error(library_orig[:,6], max_scores))
    #print("Score Columns: ",self.Score_Columns)
    #print("Mean mean error: ",mean_mean_error)
    #print("Mean Scores: ",mean_scores)
        self.Total_percentage_mean_mean_error =  self.Mean_mean_error /  np.mean(mean_scores)
        if msg: print("\tError promedio (mean_mean): {:.3f} ({:.2f}%)".format(self.Mean_mean_error,100*self.Total_percentage_mean_mean_error))
        self.Total_percentage_mean_max_error =  self.Mean_max_error /  np.mean(mean_scores)
        if msg: print("\tError promedio (mean_max): {:.3f} ({:.2f}%)".format(self.Mean_max_error,100*self.Total_percentage_mean_max_error))
        self.Total_percentage_mean_min_error =  self.Mean_min_error /  np.mean(mean_scores)
        if msg: print("\tError promedio (mean_min): {:.3f} ({:.2f}%)".format(self.Mean_min_error,100*self.Total_percentage_mean_min_error))
        self.Total_percentage_mean_median_error =  self.Mean_median_error /  np.mean(mean_scores)
        if msg: print("\tError promedio (mean_median): {:.3f} ({:.2f}%)".format(self.Mean_median_error,100*self.Total_percentage_mean_median_error))
        #if msg: print(f'\tloss:{loss.item():.4f}')

        if self.Debug: print('mean_scores:\n',mean_scores[0:10])
        min = np.min(mean_scores, axis = 0)
        if self.Debug: print('Minmean_scores:\n',min)
        if min>0:
            min = 0
        else:
            min = abs(min)

        resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2+min)) for l1, l2 in zip(library_orig, mean_scores)]
        if self.Debug: print(resLibrary[0:10])

        return(self.Mean_mean_error, resLibrary)



    def EvalutateLibraryMLP(self, library, library_orig, nullScore, desnormalize, msg=False) -> (float, float, float, float, list):

        if self.Debug: print('EvalutateLibraryMLP (',library[0:2], nullScore, desnormalize,')')

        results = np.empty((0,1))
        inputs = np.empty((0, self.Inputs))
        '''
        if (self.RandomDropSeqEntries and self.DAverageSequences):
            results2 = np.empty((0, 1))
            results3 = np.empty((0, 1))
            results4 = np.empty((0, 1))
            results_pond = np.empty((0, 1))
        '''

        nn.Dropout(0)
        if self.Debug: print(self.DNN_Model)
        with torch.no_grad():
            self.DNN_Model.eval()
            for data, result in self.DNN_Dataloader:
                input = data.clone().detach()
                if nullScore and self.Inputs>self.DatasetScore:
                  input[:,6] = 0
                  #if self.Debug: print(input[0])

                if (self.RandomDropSeqEntries):
                    input[..., self.DSequencesInputPos:(self.DSequencesInputPos + self.DSequencesNumber)] *= 0.0

                if self.DNN_Required_Hardware != "cpu":
                    input = input.to(self.DNN_Device)
                    result = result.to(self.DNN_Device)
                if self.EmbeddingLayer:
                    res = self.DNN_Model(input.int())
                else:
                    res = self.DNN_Model(input.float())

                '''
                if (self.RandomDropSeqEntries and self.DAverageSequences):
                    input2 = data.clone().detach()
                    input2[..., self.DSequencesInputPos] *= 0.0
                    input3 = data.clone().detach()
                    input3[..., self.DSequencesInputPos+1] *= 0.0
                    input4 = data.clone().detach()
                    input4[..., self.DSequencesInputPos:(self.DSequencesInputPos + self.DSequencesNumber)] *= 0.0
                    if self.DNN_Required_Hardware != "cpu":
                        input2 = input2.to(self.DNN_Device)
                        input3 = input3.to(self.DNN_Device)
                        input4 = input4.to(self.DNN_Device)
                    if self.EmbeddingLayer:
                        res2 = self.DNN_Model(input2.int())
                    else:
                        res2 = self.DNN_Model(input2.float())
                    if self.EmbeddingLayer:
                        res3 = self.DNN_Model(input3.int())
                    else:
                        res3 = self.DNN_Model(input3.float())
                    if self.EmbeddingLayer:
                        res4 = self.DNN_Model(input4.int())
                    else:
                        res4 = self.DNN_Model(input4.float())

                    if self.DNN_Required_Hardware != "cpu":
                        results2 = np.append(results2, res2.cpu().numpy(), axis=0)
                    else:
                        results2 = np.append(results2, res2.numpy(), axis=0)
                    if self.DNN_Required_Hardware != "cpu":
                        results3 = np.append(results3, res3.cpu().numpy(), axis=0)
                    else:
                        results3 = np.append(results3, res3.numpy(), axis=0)
                    if self.DNN_Required_Hardware != "cpu":
                        results4 = np.append(results4, res4.cpu().numpy(), axis=0)
                    else:
                        results4 = np.append(results4, res4.numpy(), axis=0)

                    pond_res = (res * 0.6) + (res2 * 0.1)  + (res3 * 0.1) + (res4 * 0.2)
                    if self.DNN_Required_Hardware != "cpu":
                        results_pond = np.append(results_pond, pond_res.cpu().numpy(), axis=0)
                    else:
                        results_pond = np.append(results_pond, pond_res.numpy(), axis=0)
                '''

                #res = self.DNN_Model(input.float())  # feed <img> (for std AE) or <img_bad> (for denoising AE)
                self.Loss = self.DNN_Criterion(res.float(), result.float())
                if self.DNN_Required_Hardware != "cpu":
                    results = np.append(results, res.cpu().numpy(), axis=0)
                    inputs = np.append(inputs, data.cpu().numpy(), axis=0)
                else:
                    results = np.append(results,res.numpy(),axis=0)
                    inputs = np.append(inputs, data.numpy(), axis=0)
                #if self.Debug: print('Data:',input)
                #if self.Debug: print('Trained:',res)
                #if self.Debug: print('Results:',result)

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        nn.Dropout(self.NeuralNetworkDropProbability)

        # Desnormalize results & library
        if self.Debug: print('Results:',results[0:10])
        if desnormalize:
            x_results = self.DenormalizeResults(results)
            if self.Debug: print('Desnormalized Results:', x_results[0:10])
            '''
            if (self.RandomDropSeqEntries and self.DAverageSequences):
                results2 = self.DenormalizeResults(results2)
                results3 = self.DenormalizeResults(results3)
                results4 = self.DenormalizeResults(results4)
                results_pond = self.DenormalizeResults(results_pond)
            '''

            if self.DCalculateScaledResults:
                x_results_scaled = self.ScaleOutput(x_results, 0, 1, self.MinDataset[self.Inputs], self.DiffDataset[self.Inputs])
                '''
                if (self.RandomDropSeqEntries and self.DAverageSequences):
                    results2_scaled = self.ScaleOutput(results2, 0, 1, self.MinDataset[self.Inputs],
                                                        self.DiffDataset[self.Inputs])
                    results3_scaled = self.ScaleOutput(results3, 0, 1, self.MinDataset[self.Inputs],
                                                        self.DiffDataset[self.Inputs])
                    results4_scaled = self.ScaleOutput(results4, 0, 1, self.MinDataset[self.Inputs],
                                                        self.DiffDataset[self.Inputs])
                    results_pond_scaled = self.ScaleOutput(results_pond, 0, 1, self.MinDataset[self.Inputs],
                                                        self.DiffDataset[self.Inputs])
                '''

            x_lib = self.DenormalizeDataset(library)
            x_mean_error = mean_absolute_error(x_lib[:,self.DatasetScore], x_results)
            mean_error_squared = math.sqrt(mean_squared_error(x_lib[:,self.DatasetScore], x_results))
            if (int((self.CurrentEpoch) % (self.DProgressSteps*10))==0) or self.Debug: print(
                "\nMean Error (Normalized:{}): {:.3f}\t Squared Error (Normalized:{}): {:.3f}".format(
                    self.DatasetNormalized, x_mean_error, self.DatasetNormalized, mean_error_squared), end="")
            #
            if self.Debug: print("Error promedio:", x_mean_error)
            if self.Debug: print(f'loss:{self.Loss.item():.4f}')

            if self.DCalculateScaledResults:
                results = x_results_scaled
            else:
                results = x_results

        '''
        # Desnormalize results & library
        if self.Debug: print('Results:',results[0:10])
        if desnormalize:
            if False:
                res_norm = results-np.array([-0.5])
            else:
                res_norm = results
            res_norm = res_norm*self.MaxLibrary[6]
            #res_norm = np.multiply(res_norm,[20])
            results = res_norm
            if self.Debug: print('Desnormalized Results:',results[0:10])
        '''

        #if self.Debug: print('\tResults:',results[0:2])
        #if self.Debug: print('\tLibrary:',library[0:2])
        if desnormalize:
            lib = library_orig.copy()
            #lib = np.array(library_orig, dtype=float, ndmin=2)
        else:
            lib = library.copy()
            #lib = np.array(library, dtype=float, ndmin=2)
        if self.FilterLowScores:
            lib = self.FilterLibraryLowScores(lib, self.FilterMinScore)
        if self.IncludeBlosumEntries:
            lib = self.LibraryIncludeBlosumEntries(lib)
        if not self.Include_Sequences:
            #lib = self.RemoveLibrarySequencesMax(lib)
            lib = self.RemoveLibrarySequencesAverage(lib)
        mean_error = mean_absolute_error(lib[:,self.DatasetScore], results)
        mean_error_squared = math.sqrt(mean_squared_error(lib[:,self.DatasetScore], results))
        if self.Debug: print("Error promedio:",mean_error)
        if self.Debug: print(f'loss:{self.Loss.item():.4f}')

        for e in range(0,10):
            if self.Debug: print(e,"->",library[e],'\tLearn:',results[e], '\tError:',results[e]-library[e,6],'({:.2%})'.format(float(results[e]-library[e,6])/float(library[e,6])))


        #resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library_orig, results)]
        input_res = [list(a) + list(b) for a, b in zip(inputs, results)]
        resLibrary = self.BuildTrainedLibrary(library_orig, input_res)

        '''
        if (self.RandomDropSeqEntries and self.DAverageSequences):
            res2_Library = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library_orig, results2)]
            res3_Library = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library_orig, results3)]
            res4_Library = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library_orig, results4)]
            res_pond_Library = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library_orig, results_pond)]

        if ((self.CurrentEpoch%500)==0 and self.RandomDropSeqEntries and self.DAverageSequences):
            for lib_org, lib_res, lib_res2, lib_res3, lib_res4, lib_res_pond in zip(library_orig,resLibrary,res2_Library,res3_Library,res4_Library,res_pond_Library):
                if (lib_res[2]==1 and lib_res[3]==1):
                    print("\tSeq1:{0} Seq2:{1} Col1:{2} Col2:{3} Res1:{4} Res2:{5} => LIB_ORG:{6} \tRES:{7} \tRES2:{8} \tRES3:{9} \tRES4:{10} \tPOND:{11}".format(lib_org[0],lib_org[1],lib_org[2],lib_org[3],lib_org[4],lib_org[5],lib_org[6],lib_res[6],lib_res2[6],lib_res3[6],lib_res4[6],lib_res_pond[6]))
                    #print("RES-->  \tSeq1:{0} Seq2:{1} Col1:{2} Col2:{3} Res1:{4} Res2:{5} => {6}".format(lib_res[0],lib_res[1],lib_res[2],lib_res[3],lib_res[4],lib_res[5],lib_res[6]))
                    #print("RES2--> \tSeq1:{0} Seq2:{1} Col1:{2} Col2:{3} Res1:{4} Res2:{5} => {6}".format(lib_res2[0],lib_res2[1],lib_res2[2],lib_res2[3],lib_res2[4],lib_res2[5],lib_res2[6]))
                    #print("RES3--> \tSeq1:{0} Seq2:{1} Col1:{2} Col2:{3} Res1:{4} Res2:{5} => {6}".format(lib_res3[0],lib_res3[1],lib_res3[2],lib_res3[3],lib_res3[4],lib_res3[5],lib_res3[6]))
                    #print("RES4--> \tSeq1:{0} Seq2:{1} Col1:{2} Col2:{3} Res1:{4} Res2:{5} => {6}".format(lib_res4[0],lib_res4[1],lib_res4[2],lib_res4[3],lib_res4[4],lib_res4[5],lib_res4[6]))
                    #print("RESPOND--> \tSeq1:{0} Seq2:{1} Col1:{2} Col2:{3} Res1:{4} Res2:{5} => {6}".format(lib_res_pond[0],lib_res_pond[1],lib_res_pond[2],lib_res_pond[3],lib_res_pond[4],lib_res_pond[5],lib_res_pond[6]))
                    #print()
            print()
        '''

        mean_error_percentage = (mean_error / self.MaxDataset[self.DatasetScore])
        mean_error_squared_percentage = (mean_error_squared / self.MaxDataset[self.DatasetScore])

        return(mean_error, mean_error_squared, mean_error_percentage, mean_error_squared_percentage, resLibrary)


    def BuildTrainedLibrary(self, library_orig, results) -> list:

        lib_org = library_orig.copy()
        idx_valor_A = 6
        clave_indices_A = [0, 1, 2, 3, 4, 5]
        clave_indices_B = [0, 1, 2, 3, 4, 5]
        idx_valor_B = 6
        if not self.Include_Sequences:
            clave_indices_A = [2, 3, 4, 5]
            clave_indices_B = [0, 1, 2, 3]
            idx_valor_B = 4

        return self.actualizar_tuplas_dinamico(lib_org, results, clave_indices_A,
                                               clave_indices_B, idx_valor_A, idx_valor_B)

    def actualizar_tuplas_dinamico(self, A, B, clave_indices_A, clave_indices_B, idx_valor_A, idx_valor_B):
        """
        A, B: listas de tuplas
        clave_indices_A: lista de índices para formar la clave en A
        clave_indices_B: lista de índices para formar la clave en B
        idx_valor_A: índice del valor a reemplazar en A
        idx_valor_B: índice del valor en B que se usará
        """
        # Crear diccionario B: claves -> valor
        dict_B = {
            tuple(b[i] for i in clave_indices_B): b[idx_valor_B]
            for b in B
        }

        # Crear lista de salida con tuplas actualizadas
        resultado = []
        for a in A:
            clave = tuple(a[i] for i in clave_indices_A)
            if clave in dict_B:
                # Construir nueva tupla con el valor reemplazado
                nueva_tupla = tuple(
                    int(dict_B[clave]) if i == idx_valor_A else a[i]
                    for i in range(len(a))
                )
            else:
                score = self.GetModelResult(np.array(clave))
                a[-1] = int(score)
                nueva_tupla = tuple(a)                #nueva_tupla = a
            resultado.append(nueva_tupla)

        return resultado


    def GetModelResult(self, input):
        """
            Calculate the score for a library entry using de current trained DNN_Model
            :param input: input list with seq1, seq2, col1, col2, res1 y res2
            :return: DNN generated score
        """

        incol_begin = self.InputBegin
        incol_end = incol_begin + self.Inputs
        outcol_begin = self.InputBegin + self.Inputs
        outcol_end = outcol_begin + self.Outputs

        nn.Dropout(0)
        with torch.no_grad():
            self.DNN_Model.eval()
            '''
            if not self.Include_Sequences:
                nlib_entry = self.NormalizeDatasetRow(input[2:2 + self.Inputs + self.Outputs])
            else:
            '''
            nlib_entry = self.NormalizeDatasetRow(input)

            input = torch.from_numpy(nlib_entry[incol_begin:incol_end])

            if self.EmbeddingLayer:
                res = self.DNN_Model(input.int())
            else:
                res = self.DNN_Model(input.float())

            if self.DNN_Required_Hardware != "cpu":
                score = res.cpu().numpy()
            else:
                score = res.numpy()

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        nn.Dropout(self.NeuralNetworkDropProbability)

        score = self.DenormalizeResults(score)

        return score


    def GenerateTrainedLibrary(self, library, library_orig, nullScore, desnormalize, msg=False) -> (float, float, float, float, list):

        if self.Debug: print('GenerateTrainedLibrary (',library[0:2], nullScore, desnormalize,')')

        model_results = np.empty((0, 1))
        loss = 0
        incol_begin = self.InputBegin
        incol_end = incol_begin + self.Inputs
        outcol_begin = self.InputBegin + self.Inputs
        outcol_end = outcol_begin + self.Outputs

        nn.Dropout(0)
        with torch.no_grad():
            self.DNN_Model.eval()
            for lib_entry in library_orig:
                # Divide lib entry between input and result
                if not self.Include_Sequences:
                    nlib_entry = self.NormalizeDatasetRow(lib_entry[2:2+self.Inputs+self.Outputs])
                else:
                    nlib_entry = self.NormalizeDatasetRow(lib_entry)
                '''
                if self.DatasetNormalizeInput:
                    entry_inputs = nlib_entry[self.InputBegin:self.Inputs]
                else:
                    entry_inputs = lib_entry[self.InputBegin:self.Inputs]

                if self.DatasetNormalizeOutput:
                    entry_results = nlib_entry[outcol_begin:outcol_end]
                else:
                    entry_results = lib_entry[outcol_begin:outcol_end]
                '''
                input = torch.from_numpy(nlib_entry[incol_begin:incol_end])
                result = torch.from_numpy(nlib_entry[outcol_begin:outcol_end]).unsqueeze(1)

                # Clear sequences from input.
                if (self.RandomDropSeqEntries):
                    input[..., self.DSequencesInputPos:(self.DSequencesInputPos + self.DSequencesNumber)] *= 0.0

                if self.EmbeddingLayer:
                    res = self.DNN_Model(input.int())
                else:
                    res = self.DNN_Model(input.float())

                loss = loss + self.DNN_Criterion(res.float(), result.float())
                if self.DNN_Required_Hardware != "cpu":
                    model_results = np.append(model_results, res.cpu().numpy(), axis=0)
                else:
                    model_results = np.append(model_results, res.numpy(), axis=0)

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        nn.Dropout(self.NeuralNetworkDropProbability)

        # Desnormalize results & library
        if desnormalize:
            model_results = self.DenormalizeResults(model_results)
            if self.Debug: print('Desnormalized Results:', model_results[0:10])

            if self.DCalculateScaledResults:
                model_results_scaled = self.ScaleOutput(model_results, 0, 1, self.MinDataset[self.Inputs], self.DiffDataset[self.Inputs])

        mean_loss = loss/len(library_orig)
        mean_error = mean_absolute_error(library_orig[:,self.DLibraryScore], model_results)
        mean_error_squared = math.sqrt(mean_squared_error(library_orig[:,self.DLibraryScore], model_results))
        mean_error_percentage = (mean_error / self.MaxDataset[self.DatasetScore])
        mean_error_squared_percentage = (mean_error_squared / self.MaxDataset[self.DatasetScore])

        if True or self.Debug: print("\nMean Error (Normalized:{}): {:.3f}\t Squared Error (Normalized:{}): {:.3f}".format(self.DatasetNormalized, mean_error, self.DatasetNormalized, mean_error_squared),end="")

        resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in
                      zip(library_orig, model_results)]

        return(mean_error, mean_error_squared, mean_error_percentage, mean_error_squared_percentage, resLibrary)


    # Generar la libreria DNN  y realizar alineamiento con resultants parciales.
    def Do_DNN_Alignment(self, library_filename, dnn_library_filename, do_statistics):

        if self.DNN_Architecture == DnnArchitecture.Autoencoder:
            error, NewLibrary = self.EvalutateLibrary(self.Training_Library, self.Library, True, self.LibraryNormalized, False)
        else:
            self.TrainMeanError, self.TrainMeanErrorSquared, self.TrainMeanErrorPercentage, self.TrainMeanErrorSquaredPercentage, NewLibrary = self.EvalutateLibrary(self.Training_Library, self.Library, self.Include_Score, self.LibraryNormalized, False)
            error = self.TrainMeanError
        #error, NewLibrary = EvalutateLibrary(Training_Library, Library, True, LibraryNormalized, False)
        self.SaveConsistencyLibrary(dnn_library_filename, NewLibrary)

        sequence_filename = os.path.splitext(library_filename)[0] + self.DSequencesExtension
        return error, self.DNN_TCoffee_Alignment(sequence_filename, dnn_library_filename, do_statistics)

    def ProcesssDatasetsDirectory(self, datasets_directory, output_directory):

        input_path = Path(datasets_directory)
        for dataset_filename in sorted(input_path.glob('*.tc_pri_lib')):
            library_file = datasets_directory + dataset_filename.name
            dnnlibrary_file = output_directory + dataset_filename.stem + '.dnn_pri_lib'
            if not Path(dnnlibrary_file).is_file() or not self.DoOnlyNewLibraries:
                for x in range(1):
                    self.MultipleProcessDatasetFile(library_file, dnnlibrary_file)

    def MultipleProcessDatasetFile(self, library_filename, dnn_library_filename):

        total_stats = {}
        self.ResetStats(self.Current_stats)
        self.ResetStats(total_stats)
        self.Current_stats['TotalExecs'] = self.TrainingExecsNumber
        self.SetArchitectureParams(total_stats)
        for self.CurrentExecNumber in range(1,self.TrainingExecsNumber+1):
            #self.Current_stats['ExecNum'] = self.CurrentExecNumber
            self.ProcessDatasetFile(library_filename, dnn_library_filename)
            self.addStats(total_stats,self.Current_stats)

        self.AverageStats(total_stats, self.TrainingExecsNumber)
        self.WriteTotalStats(total_stats)
        print(bcolors.CYAN + f'Training Summary {self.DatasetName} with {self.TrainingExecsNumber} execs: \tAlignment score: {total_stats["DNN_TCS_score"]:.3f}/{total_stats["TCoffe_TCS_score"]:.3f} with {total_stats["CurrentEpoch"]:.1f} epochs.  ' + bcolors.ENDC, end='\n')
        print(bcolors.CYAN + f'Training Summary {self.DatasetName} with {self.TrainingExecsNumber} execs: \tAlignment time: {total_stats["DNN_Align_Time"]:.3f}/{total_stats["TCoffe_Align_Time"]:.3f} .  ' + bcolors.ENDC,end='\n')
        print(bcolors.CYAN + f'Training Summary {self.DatasetName} with {self.TrainingExecsNumber} execs: \tTraining time: {total_stats["TrainingTime"]:.3f} sec \tTraining speed: {total_stats["TrainingSpeed"]:.3f} it/sec \tLIbSize: {total_stats["LibSize"]:.3f} MB.  LibEntries: {len(self.Training_Library)}  TrainMeanError: {total_stats["TrainMeanError"]:.6f}  TrainMeanErrorSquared: {total_stats["TrainMeanErrorSquared"]:.4f}  Loss: {total_stats["Loss"]:.4f}.  ' + bcolors.ENDC,end='\n')

    def ResetStats(self, stat) -> None:
        # General statistics
        stat['TestName'] = None
        stat['TestDate'] = None
        stat['Section'] = None
        stat['Subset'] = None
        stat['TotalExecs'] = 1
        stat['ExecNum'] = 1
        # Alignment statistics
        stat['TCoffe_TCS_score'] = 0
        stat['TCoffe_Time'] = 0
        stat['TCoffe_Align_Time'] =0
        stat['DNN_TCS_score'] = 0
        stat['DNN_TC_Time'] = 0
        stat['DNN_Align_Time'] = 0
        stat['TrainingTime'] = 0.0
        stat['TrainingSpeed'] = 0.0
        # Library statistics
        stat['LibPairs'] = 0
        stat['LibEntries'] = 0
        stat['LibSize'] = 0
        # Dataset Statistics
        stat['DatasetOrigEntries'] = 0
        stat['DatasetFilterEntries'] = 0
        stat['DatasetNoSeqEntries'] = 0
        stat['DatasetFilterValue'] = 0
        # Sequences statistics
        stat['SeqNumber'] = 0
        stat["SeqMaxLength"] = 0
        stat["SeqMinLength"] = 0
        stat["SeqMeanLength"] = 0
        # DNN Library training statistics
        stat['TotalEpochs'] = 0
        stat['CurrentEpoch'] = 0
        stat['ShuffleTrainingData'] = 0
        stat['BatchSize'] = 0
        stat['Loss'] = 0.0
        stat['TrainMeanError'] = 0.0
        stat['TrainMeanErrorSquared'] = 0.0
        stat['TrainMeanErrorPer'] = 0.0
        stat['TrainMeanSquaredErrorPer'] = 0.0

        self.ResetVarianceStats(stat)

    def ResetVarianceStats(self, stat: {}) -> None:
        for key in self.DStatisticsMetricsVarianzaFields:
            stat[f"#{key}_Sum"] = 0
            stat[f"#{key}_Sum_p2"] = 0
            stat[f"{key}_Mean"] = 0
            stat[f"{key}_Variance"] = 0
            stat[f"{key}_Desviation"]  = 0
            stat[f"{key}_Desviation_%"] = 0

    def SetArchitectureParams(self, stat: {}) -> None:
        # DNN architecture statistics
        stat['Arch_Type'] = self.DNN_Architecture.name
        stat['Arch_Size'] = self.DNN_Architecture_Size
        stat['Arch_DropProbability'] = self.NeuralNetworkDropProbability
        stat['Arch_LearningRate'] = self.LearningRate
        stat['Arch_Optimizer'] = self.OptimizerType.name
        stat['Arch_Layers_Activation'] = str(self.Layers_Activation)
        stat['Arch_EmbeddingLayer'] = self.EmbeddingLayer
        stat['Arch_EmbeddingSize'] = self.EmbeddingSize
        stat['Arch_EmbeddingDims'] = self.EmbeddingDims
        stat['Arch_EmbeddingPadding'] = self.EmbeddingPadding
        stat['Arch_EmbeddingPaddingIdx'] = self.EmbeddingPaddingIdx
        if  self.DNN_Architecture==DnnArchitecture.Generic:
            stat['Arch_Gen_LayersNumber'] = len(self.Layers_Size)
            stat['Arch_Gen_LayersSize'] = str(self.Layers_Size)
            stat['Arch_Gen_LayersDropout'] = str(self.Layers_Dropout)
            stat['Arch_Gen_LayersTypes'] = str(self.Layers_Types)

    def addStats(self, total: {}, stat: {}) -> None:
        for key in self.AlignmentStatisticsColsTypes.fields:
            if key in self.DStatisticsMetricsFields:
                total[key] = total[key] + stat[key]
            else:
                total[key] = stat[key]

        for key in self.DStatisticsMetricsVarianzaFields:
            value = total[key] -total[f"#{key}_Sum"]
            total[f"#{key}_Sum"] = total[f"#{key}_Sum"] + value
            total[f"#{key}_Sum_p2"] = total[f"#{key}_Sum_p2"] + (value ** 2)
            #print(f"@@ {key}:" + str(value))
            #print(f"@@ #{key}_Sum: "+ str(total[f"#{key}_Sum"])+"  "+f"@@ #{key}_Sum_p2: "+ str(total[f"#{key}_Sum_p2"]))

    def AverageStats(self, total: {}, n_execs: int) -> None:
        for key in self.DStatisticsMetricsFields:
            total[key] = total[key] / n_execs
        # Calculate variances and desviations
        self.VarianceStats(total,n_execs)

    def VarianceStats(self, total: {}, n_execs: int) -> None:
        for key in self.DStatisticsMetricsVarianzaFields:
            total[f"{key}_Mean"] = total[f"#{key}_Sum"] / n_execs
            total[f"{key}_Variance"] = (total[f"#{key}_Sum_p2"] / n_execs) - (total[f"{key}_Mean"] ** 2)
            total[f"{key}_Desviation"]  = math.sqrt(total[f"{key}_Variance"])
            total[f"{key}_Desviation_%"] = (total[f"{key}_Desviation"] / total[f"{key}_Mean"]) * 100
            #print(f"@@ #{key}_Sum: " + str(total[f"#{key}_Sum"]) + "  " + f"@@ #{key}_Sum_p2: " + str(total[f"#{key}_Sum_p2"]))
            #print(f"@@ {key}_Mean:" + str(total[f"{key}_Mean"]))
            #print(f"@@ {key}_Variance:" + str(total[f"{key}_Variance"]))
            #print(f"@@ {key}_Desviation:" + str(total[f"{key}_Desviation"]))

    def RemoveAuxiliarFieldsStats(self, stat: {}) -> dict:
        clean_stat = {k: v for k, v in stat.items() if not k.startswith("#")}
        return clean_stat

    def ShowStats(self, stat:{}) -> None:
        print(stat)

    def WriteTotalStats(self, total_stats) -> None:

        ctotal_stats = self. RemoveAuxiliarFieldsStats(total_stats)
        total_stats_df = pd.DataFrame([ctotal_stats])

        # Get total stats file name
        name = self.StatisticsFile.stem
        extension = self.StatisticsFile.suffix
        directory = self.StatisticsFile.parent
        new_name = f"{name}_Mean{extension}"
        totalStatisticsFileName = Path(directory / new_name)

        if not totalStatisticsFileName.is_file() or not self.AppendStatistics:
            file = open(totalStatisticsFileName, 'w')
            file.close()

        if totalStatisticsFileName.is_file():
            if self.AppendStatistics and not totalStatisticsFileName.stat().st_size == 0:
                total_stats_df.to_csv( totalStatisticsFileName, mode='a', sep=self.DStatisticsFieldSeparator, index=False, \
                                header=False, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                decimal=self.DStatisticsDecimalSeparator)
            else:
                total_stats_df.to_csv( totalStatisticsFileName, mode='w', sep=self.DStatisticsFieldSeparator, index=False, \
                                header=True, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                decimal=self.DStatisticsDecimalSeparator)
        else:
            Auxiliar.printWarning('Total Statistics Warnning 1 '+ self.TestingFileName+' not found')



    def ProcessDatasetFile(self, library_filename, dnn_library_filename) -> float:

        Phase0_Time = time.time()
        Phase1_Time = Phase0_Time
        # Calculate T-Coffee Alignment
        if self.DoAlignment:
            sequence_filename = os.path.splitext(library_filename)[0] + self.DSequencesExtension
            self.TCoffee_Align_Time,  self.TCoffee_TCS_score, self.TCoffee_Time = self.TCoffee_Alignment(sequence_filename)
            print(f'TCoffee Alignment score: {self.TCoffee_TCS_score} with {0} self.Epochs. ', end='\n')
            Phase1_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase1_DoAligment] TC_Score: {self.TCoffee_TCS_score} \tExecution time: {Phase1_Time-Phase0_Time:.3f} secs.'+bcolors.ENDC,end='\n')

        NewLibrary = np.empty((0,1))


        self.Library = self.LoadConsistencyLibrary(library_filename)
        Phase2a_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase2a_LoadConsistencyLibrary] Execution time: {Phase2a_Time - Phase1_Time:.3f} secs.'+bcolors.ENDC, end='\n')
        self.Training_Library = self.LoadConsistencyLibrary(library_filename)
        self.DatasetOrigEntries = len(self.Training_Library)
        print("Original Library entries: ",self.DatasetOrigEntries)
        Phase2b_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase2b_LoadConsistencyLibrary] Execution time: {Phase2b_Time - Phase2a_Time:.3f} secs.'+bcolors.ENDC, end='\n')

        if self.FilterLowScores:
            self.Training_Library =self.FilterLibraryLowScores(self.Training_Library, self.FilterMinScore)
            self.SaveConsistencyLibrary(dnn_library_filename+"_Filter",self.Training_Library)
            Phase3_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase3_FilterLowScores] Execution time: {Phase3_Time - Phase2b_Time:.3f} secs.'+bcolors.ENDC, end='\n')
            print("Filtered Library entries (min="+str(self.FilterMinScore)+"): ", len(self.Training_Library))
        else:
            Phase3_Time = time.time()
        self.DatasetFilterEntries = len(self.Training_Library)

        if self.IncludeBlosumEntries:
            self.Training_Library =self.LibraryIncludeBlosumEntries(self.Training_Library)
            print("Blosum + Library entries: ", len(self.Training_Library))
            Phase4_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase4_IncludeBlosumEntries] Execution time: {Phase4_Time - Phase3_Time:.3f} secs.'+bcolors.ENDC, end='\n')
        else:
            Phase4_Time = time.time()

        if not self.Include_Sequences:
            #self.Training_Library = self.RemoveLibrarySequencesMax(self.Training_Library)
            self.Training_Library = self.RemoveLibrarySequencesAverage(self.Training_Library)
            if not self.UpdatedInputs:
                self.Inputs = self.Inputs - 2
                self.DatasetScore = self.DatasetScore - 2
                self.UpdatedInputs = True
            print("Remove Sequences Library entries: ", len(self.Training_Library))
            Phase5_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase5_RemoveLibrarySequences] Execution time: {Phase5_Time - Phase4_Time:.3f} secs.'+bcolors.ENDC, end='\n')
        else:
            Phase5_Time = time.time()

        self.DatasetNoSeqEntries = len(self.Training_Library)

        if self.Replicated_Entries>0:
            self.Training_Library = self.LibraryReplicateEntries(self.Training_Library)
            Phase6_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase6_LibraryReplicateEntries] Execution time: {Phase6_Time - Phase5_Time:.3f} secs.'+bcolors.ENDC, end='\n')
        else:
            Phase6_Time = time.time()

        if self.EmbeddingLayer:
            # If embedding layer used, does not normalize the input
            self.DatasetNormalizeInput = False

        if self.LibraryNormalized:
            self.Training_Library = self.NormalizeLibrary(self.Training_Library)
            Phase7_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase7_NormalizeLibrary] Execution time: {Phase7_Time - Phase6_Time:.3f} secs.'+bcolors.ENDC, end='\n')
        else:
            Phase7_Time = time.time()

        '''
        if self.EmbeddingLayer and self.LibraryR:
            self.Training_Library = self.NormalizeLibrary(self.Training_Library)
        '''
        auxEmbeddingSize = self.EmbeddingSize
        if self.EmbeddingLayer and self.EmbeddingSize==0:
            maxInputs = np.max(self.Training_Library[:, self.InputBegin:self.InputBegin+self.Inputs], axis=0)
            minInputs = np.min(self.Training_Library[:, self.InputBegin:self.InputBegin+self.Inputs], axis=0)
            diffInputs = maxInputs - minInputs
            max1 = max(maxInputs)
            max2 = max(diffInputs)
            self.EmbeddingSize = int(max(maxInputs+1))
            print("# Embendings Size: "+str(self.EmbeddingSize)+"("+str(maxInputs+1)+")")
            diffsSize = int(max(diffInputs+1))
            print("# Diffs Embendings Size: "+str(diffsSize)+"("+str(diffInputs+1)+")")


        # Training
        self.SetTrainingData(self.Training_Library)
        Phase8_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase8_SetTrainingData] Execution time: {Phase8_Time - Phase7_Time:.3f} secs.'+bcolors.ENDC, end='\n')

        self.InitDeepNeuronalNetwork()
        Phase9_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase9_InitDeepNeuronalNetwork] Execution time: {Phase9_Time - Phase8_Time:.3f} secs.'+bcolors.ENDC, end='\n')


        self.TrainNeuronalNetwork(library_filename, dnn_library_filename)
        Phase10_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase10_TrainNeuronalNetwork] Execution time: {Phase10_Time - Phase9_Time:.3f} secs.'+bcolors.ENDC, end='\n')

        # Save model
        if self.Debug:  summary(self.DNN_Model, input_size=(self.BatchSize, 6), dtypes=[torch.long])
        '''
        if self.DatasetName is None:
            self.SaveModel(self.DNN_Model, self.DModelsDirectory+self.ExperimentName+'.pth')
        else:
            self.SaveModel(self.DNN_Model, self.DModelsDirectory + self.ExperimentName +'_' + self.DatasetName + '.pth')
        '''
        self.SaveDnnModel(self.BestEpoch)
        self.RemoveEpochCheckpointFile(self.BestEpoch)

        Phase11_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase11_SaveModel] Execution time: {Phase11_Time - Phase10_Time:.3f} secs.'+bcolors.ENDC, end='\n')

        if self.DNN_Architecture == DnnArchitecture.Autoencoder:
            error, NewLibrary = self.EvalutateLibrary(self.Training_Library, self.Library, True, self.LibraryNormalized, True)
        else:
            self.TrainMeanError, self.TrainMeanErrorSquared, self.TrainMeanErrorPercentage, self.TrainMeanErrorSquaredPercentage, NewLibrary = self.EvalutateLibrary(self.Training_Library, self.Library, self.Include_Score, self.LibraryNormalized, True)
            error = self.TrainMeanError
        if True or self.Debug: print("Mean error (Normalized library):",error)
        Phase12_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase12_EvalutateLibrary] Execution time: {Phase12_Time - Phase11_Time:.3f} secs.'+bcolors.ENDC, end='\n')

        self.SaveConsistencyLibrary(dnn_library_filename, NewLibrary)
        Phase13_Time = time.time()
        print(bcolors.DARKBLUE+f'[Phase13_SaveConsistencyLibrary] Execution time: {Phase13_Time - Phase12_Time:.3f} secs.'+bcolors.ENDC, end='\n')


        # Calculate DNN Alignment
        if self.DoAlignment:
            sequence_filename = os.path.splitext(library_filename)[0] + self.DSequencesExtension
            self.DNN_TC_Score = self.DNN_TCoffee_Alignment(sequence_filename, dnn_library_filename, True)
            print(bcolors.GREEN+f'DNN {self.DatasetName} Alignment score: {self.DNN_TC_Score}/{self.TCoffee_TCS_score} with {self.CurrentEpoch} epochs (loss:{self.Loss.item():.4f}). '+bcolors.ENDC, end='\n')
            Phase14_Time = time.time()
            print(bcolors.DARKBLUE+f'[Phase14_DoDnnAlignment] Execution time: {Phase14_Time - Phase13_Time:.3f} secs.'+bcolors.ENDC, end='\n')
        else:
            Phase14_Time = time.time()

        Phase15_Time = time.time()
        print(bcolors.CYAN_BACK+f'[PhaseAll_TotalTraining] Execution time: {Phase15_Time -Phase0_Time:.3f} secs.'+bcolors.ENDC, end='\n')

        self.EmbeddingSize = auxEmbeddingSize
        
        return(error)



    # Calculate NN-Coffee Alignments and statistics
    ##############################################
    def CalculateSequencesStatistics(self, seqfile, stat) -> None:
        if self.Debug: print("CalculateSequencesStatistics(",seqfile, stat,")")

        # Calculate sequences statistics
        with open(seqfile) as file:
            lines = file.readlines()
            lines = [line.rstrip() for line in lines]

        Sequences = 0
        SeqLength = 0
        Max = 0
        Min = 0
        TotalLength = 0
        for line in lines:
            if self.Debug: print(line)
            if (len(line)>0 and line[0]=='>' and SeqLength>0):
                # Completed sequence
                Sequences +=1
                TotalLength += SeqLength
                if SeqLength > Max:
                    Max = SeqLength
                if SeqLength < Min or Min==0:
                    Min = SeqLength
                #if self.Debug: print("Sequence",Sequences, 'size:',SeqLength)
                SeqLength = 0
            elif len(line)>0 and line[0]!='>':
                SeqLength += len(line)

        # Last sequence
        Sequences +=1
        TotalLength += SeqLength
        if SeqLength > Max:
            Max = SeqLength
        if SeqLength < Min or Min==0:
            Min = SeqLength
        Mean = TotalLength / Sequences

        stat['SeqNumber'] = Sequences
        stat["SeqMaxLength"] = Max
        stat["SeqMinLength"] = Min
        stat["SeqMeanLength"] = Mean



    def CalculateDNNAlignmentStatisticsFile(self, Dataset_filename, Library_filename, fut, alignStartTime) -> float:

        if self.Debug: print("CalculateAlignmentStatisticsFile(",Dataset_filename, Library_filename, fut,")")
        #if filename=='BB11001': print("self.CalculateAlignmentStatisticsFile(",seqfile, dir, reference, dataset, filename, fut,")")

        Statistics_df = pd.DataFrame(np.empty(0, dtype=self.AlignmentStatisticsColsTypes))

        self.Current_stats['TestName'] = self.StatisticsTestName
        self.Current_stats['TestDate'] = datetime.datetime.now()
        self.Current_stats['Section'] = self.TestSectionName
        self.Current_stats['Subset'] = os.path.splitext(Path(Dataset_filename).name)[0]
        self.Current_stats['TotalExecs'] = self.TrainingExecsNumber
        self.Current_stats['ExecNum'] = self.CurrentExecNumber
        # Alignment statistics
        self.Current_stats['TCoffe_TCS_score'] = self.TCoffee_TCS_score
        self.Current_stats['TCoffe_Time'] = self.TCoffee_Time
        self.Current_stats['TCoffe_Align_Time'] = self.TCoffee_Align_Time
        self.Current_stats['DNN_TCS_score'] = 0
        self.Current_stats['DNN_TC_Time'] = 0
        self.Current_stats['DNN_Align_Time'] = 0
        # Library statistics
        self.Current_stats['LibPairs'] = 0
        self.Current_stats['LibEntries'] = 0
        self.Current_stats['LibSize'] = 0
        # Dataset Statistics
        self.Current_stats['DatasetOrigEntries'] = self.DatasetOrigEntries
        self.Current_stats['DatasetFilterEntries'] = self.DatasetFilterEntries
        self.Current_stats['DatasetNoSeqEntries'] = self.DatasetNoSeqEntries
        self.Current_stats['DatasetFilterValue'] = self.FilterMinScore if self.FilterLowScores else -1
        # Sequences statistics
        self.Current_stats['SeqNumber'] = 0
        self.Current_stats["SeqMaxLength"] = 0
        self.Current_stats["SeqMinLength"] = 0
        self.Current_stats["SeqMeanLength"] = 0
        # DNN Library training statistics
        self.Current_stats['TotalEpochs'] = self.Epochs
        self.Current_stats['CurrentEpoch'] = self.CurrentEpoch
        self.Current_stats['ShuffleTrainingData'] = self.ShuffleTrainingData
        self.Current_stats['BatchSize'] = self.BatchSize
        self.Current_stats['Loss'] = self.Loss.item()
        self.Current_stats['TrainingTime'] = self.TrainingTime
        self.Current_stats['TrainingSpeed'] = self.TrainingSpeed
        self.Current_stats['TrainMeanError'] = self.TrainMeanError
        self.Current_stats['TrainMeanErrorSquared'] = self.TrainMeanErrorSquared
        self.Current_stats['TrainMeanErrorPer'] = self.TrainMeanErrorPercentage
        self.Current_stats['TrainMeanSquaredErrorPer'] = self.TrainMeanErrorSquaredPercentage

        Dataset_filename_WithouttExt = os.path.splitext(Dataset_filename)[0]
        Dataset_Name_WithouttExt = os.path.splitext(Path(Dataset_filename).name)[0]
        Library_filename_WithouttExt = os.path.splitext(Library_filename)[0]

        # Waitng for the alignment finish
        if fut:
            fut.result()
            self.AlignmentTime = time.time() - alignStartTime


        if fut.result().returncode:
            Auxiliar.printError('TCoffee Alignment Error ' + fut.result().returncode)
            Auxiliar.printError(fut.result().stderr)
            return

        # Calculate sequences statistics
        self.CalculateSequencesStatistics(Dataset_filename, self.Current_stats)

        # Get alignment date
        alignmentfilename = None
        if os.path.isfile(Dataset_filename_WithouttExt+self.DTfaAlignmentExtension):
            alignmentfilename = Dataset_filename_WithouttExt+self.DTfaAlignmentExtension
        elif os.path.isfile(Dataset_filename_WithouttExt+self.DClustalAlignmentExtension):
            alignmentfilename = Dataset_filename_WithouttExt+self.DClustalAlignmentExtension
        if alignmentfilename:
            # get modification time
            m_timestamp = Path(alignmentfilename).stat().st_mtime
            # convert ti to dd-mm-yyyy hh:mm:ss
            self.Current_stats['TestDate'] = datetime.datetime.fromtimestamp(m_timestamp)
        else: Auxiliar.printWarning('Statistics Warnning 2 ' + Dataset_filename_WithouttExt + self.DTfaAlignmentExtension + ' not found')

        float_regexp = re.compile(r'[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?')
        #Auxiliar.printself.Debug("Output file: "+LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DTimeOutputExtension)
        timefile = open(LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixDNN + self.DTimeOutputExtension)
        if timefile:
            time_text = timefile.read()
            matches = float_regexp.findall(time_text)
            #print(matches)
            if len(matches)==3:
                user_time = float(matches[1][0])
                sys_time = float(matches[2][0])
                total_time = user_time + sys_time
                #print("User Time: ", user_time," Sys Time: ", sys_time," Total Time: ", total_time)
                self.Current_stats['DNN_Align_Time'] = total_time
                if self.Current_stats['DNN_Align_Time']==0:
                    self.Current_stats['DNN_Align_Time'] = self.AlignmentTime
                timefile.close()
        else: Auxiliar.printWarning('Statistics Warnning '+ LocalConf.DTimeOutputDir + Dataset_filename + self.DTimeOutputExtension +' not found')

        # Read TCS score and time
        score_regexp = re.compile(r'SCORE=([0-9.-]+)')
        cputime_regexp = re.compile(r'CPU TIME:([0-9.-]+)')
        scorefile = None
        if os.path.isfile(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixDNN+self.DScoreAlignmentExtension):
            scorefile = open(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixDNN+self.DScoreAlignmentExtension)
        elif os.path.isfile(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixDNN+self.DClustalAlignmentExtension+self.DScoreAlignmentExtension):
            scorefile = open(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixDNN+self.DClustalAlignmentExtension+self.DScoreAlignmentExtension)
        if scorefile:
            for line in scorefile:
                match = score_regexp.match(line)
                if match:
                    if self.Debug: print("DNN_TCS_score",match.group(1))
                    self.Current_stats['DNN_TCS_score'] = float(match.group(1))
                match = cputime_regexp.match(line)
                if match:
                    if self.Debug: print("DNN_TC_Time",match.group(1))
                    self.Current_stats['DNN_TC_Time'] = float(match.group(1))
            scorefile.close()
        else: Auxiliar.printWarning('Statistics Warnning '+ Dataset_filename_WithouttExt+'*'+self.DScoreAlignmentExtension+' not found')

        # Library statistics
        if self.Debug: print('Library statistics')
        libraryfile = None
        if os.path.isfile(Library_filename):
            libraryfile = open(Library_filename)
        if libraryfile:
            pairs_count = sum(1 if line.startswith('#') else 0 for line in libraryfile)
            libraryfile.seek(0)
            regex = re.compile("(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)")
            entries_count = sum(1 if regex.search(line) else 0 for line in libraryfile)

            if self.Debug: print ("Number of pairs:",pairs_count)
            if self.Debug: print ("Number of entries:",entries_count)
            if self.Debug: print('Lib size:',os.path.getsize(Library_filename)/(1024*1024))
            self.Current_stats['LibPairs'] = int(pairs_count)
            self.Current_stats['LibEntries'] = int(entries_count)
            self.Current_stats['LibSize'] = os.path.getsize(Library_filename)/(1024*1024)
            libraryfile.close()
        else: Auxiliar.printWarning('Statistics Warnning '+ Library_filename+' not found')

        # Add architecture statistics
        self.SetArchitectureParams(self.Current_stats)

        with self.StatsMutex:
            Statistics_df = pd.concat([Statistics_df, pd.DataFrame(self.Current_stats, index=[0])])

        if not self.StatisticsFile.is_file() or not self.AppendStatistics:
            file = open(self.StatisticsFile, 'w')
            file.close()

        if self.StatisticsFile.is_file():
#            if self.AppendStatistics and self.CurrentEpoch!=self.DoAlignmentSteps and not Path(self.StatisticsFile.name).stat().st_size==0:
            if self.AppendStatistics and not self.StatisticsFile.stat().st_size == 0:
                Statistics_df.to_csv(   self.StatisticsFile, mode='a', sep=self.DStatisticsFieldSeparator, index=False, \
                                        header=False, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                        decimal=self.DStatisticsDecimalSeparator)
            else:
                Statistics_df.to_csv(   self.StatisticsFile, mode='w', sep=self.DStatisticsFieldSeparator, index=False, \
                                        header=True, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                        decimal=self.DStatisticsDecimalSeparator)
        else:
            Auxiliar.printWarning('Statistics Warnning '+ self.StatisticsFile.name + ' not found')

        return self.Current_stats['DNN_TCS_score']



    def CalculateTCoffeAlignmentStatisticsFile(self, Dataset_filename: str, fut, alignStartTime: float) -> tuple[float, float, float]:

        if self.Debug: print("CalculateTCoffeAlignmentStatisticsFile(",Dataset_filename, fut,")")

        # Alignment statistics
        TC_Align_Time: float = 0.0
        TC_TCS_score: float = 0.0
        TC_Time: float = 0.0

        Dataset_filename_WithouttExt = os.path.splitext(Dataset_filename)[0]
        Dataset_Name_WithouttExt = os.path.splitext(Path(Dataset_filename).name)[0]

        # Waitng for the alignment finish
        if fut:
            fut.result()
            self.AlignmentTime = time.time() - alignStartTime

        if fut.result().returncode:
            Auxiliar.printError('TCoffee Alignment Error ' + fut.result().returncode)
            Auxiliar.printError(fut.result().stderr)
            return

        float_regexp = re.compile(r'[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?')
        timefile = open(LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixTC + self.DTimeOutputExtension)
        if timefile:
            time_text = timefile.read()
            matches = float_regexp.findall(time_text)
            #print(matches)
            if len(matches)==3:
                user_time = float(matches[1][0])
                sys_time = float(matches[2][0])
                total_time = user_time + sys_time
                #print("User Time: ", user_time," Sys Time: ", sys_time," Total Time: ", total_time)
                TC_Align_Time = total_time
                if TC_Align_Time==0:
                    TC_Align_Time = self.AlignmentTime
                timefile.close()
        else: Auxiliar.printWarning('Statistics Warnning '+ LocalConf.DTimeOutputDir + Dataset_filename + self.DTimeOutputExtension +' not found')

        # Read TCS score and time
        score_regexp = re.compile(r'SCORE=([0-9.-]+)')
        cputime_regexp = re.compile(r'CPU TIME:([0-9.-]+)')
        scorefile = None
        if os.path.isfile(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixTC+self.DScoreAlignmentExtension):
            scorefile = open(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixTC+self.DScoreAlignmentExtension)
        elif os.path.isfile(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixTC+self.DClustalAlignmentExtension+self.DScoreAlignmentExtension):
            scorefile = open(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixTC+self.DClustalAlignmentExtension+self.DScoreAlignmentExtension)
        if scorefile:
            for line in scorefile:
                match = score_regexp.match(line)
                if match:
                    if self.Debug: print("TC_TCS_score",match.group(1))
                    TC_TCS_score = float(match.group(1))
                match = cputime_regexp.match(line)
                if match:
                    if self.Debug: print("TC_Time",match.group(1))
                    TC_Time = float(match.group(1))
            scorefile.close()
        else:
            Auxiliar.printWarning('Statistics Warnning '+ Dataset_filename_WithouttExt+'*'+self.DScoreAlignmentExtension+' not found')

        return TC_Align_Time,  TC_TCS_score, TC_Time



    def GetAlignmentScore(self, Dataset_filename, fut, AlignPrefix: str) -> float:
        TC_score: float = 0.0
        Dataset_Name_WithouttExt = os.path.splitext(Path(Dataset_filename).name)[0]

        # Waiting for the alignment to finish
        if fut and fut.result().returncode!=0:
            Auxiliar.printError(AlignPrefix + 'TCoffee Alignment Error ' + fut.result().returncode)
            Auxiliar.printError(fut.result().stderr)
        else:
            # Read TCS score
            score_regexp = re.compile(r'SCORE=([0-9.-]+)')
            scorefile = None
            if os.path.isfile(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+AlignPrefix+self.DScoreAlignmentExtension):
                scorefile = open(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+AlignPrefix+self.DScoreAlignmentExtension)
            elif os.path.isfile(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+AlignPrefix+self.DClustalAlignmentExtension+self.DScoreAlignmentExtension):
                scorefile = open(self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+AlignPrefix+self.DClustalAlignmentExtension+self.DScoreAlignmentExtension)
            if scorefile:
                for line in scorefile:
                    match = score_regexp.match(line)
                    if match:
                        TC_score = float(match.group(1))
                scorefile.close()
            else:
                Auxiliar.printWarning('GetAlignmentScore Warnning',self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+AlignPrefix+'*'+self.DScoreAlignmentExtension,'not found')

        return TC_score



    def TCoffee_Alignment(self, Dataset_filename) -> tuple[float, float, float]:

        TC_Align_Time: float = 0.0
        TC_TCS_score: float = 0.0
        TC_Time: float = 0.0

        Dataset_Name_WithouttExt = os.path.splitext(Path(Dataset_filename).name)[0]
        Executor = concurrent.futures.ThreadPoolExecutor(1)

        # Build T-coffee command
        command =  "dir "
        so = platform.system()
        if so == "Darwin":
            command = '/usr/bin/time -o ' + LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixTC + self.DTimeOutputExtension
        elif so == "Linux":
            command = '/usr/bin/time -f "%e %U %S" -o ' + LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixTC + self.DTimeOutputExtension
        else:
            Auxiliar.printError("Unknown plataform for time command.\n")

        command += " " + LocalConf.DTCoffeePgm  + " -in=" + Dataset_filename
        #command += " -outfile=" + self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt + self.DPrefixTC + self.DTfaAlignmentExtension
        command += " -run_name=" + self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt + self.DPrefixTC
        command += " -output " + self.DDefaultAlignmentOutput
        command += " " + self.DOtherParameters
        #print('--- ', Dataset_filename, '-->', command)
        args = shlex.split(command)
        alignStartTime = time.time()
        fut = Executor.submit(subprocess.run, args, shell=False,
                              stderr=subprocess.PIPE, stdout=subprocess.PIPE)

        if fut.result().returncode==0:
            if (self.CalculateAlignmentStatistics):
                #print("--- Calculate Stadistics of ",Path(Dataset_filename).name, " with library",Path(Library_filename).name)
                #fut = Executor.submit(CalculateAlignmentStatisticsFile, Dataset_filename, Library_filename, fut)
                TC_Align_Time,  TC_TCS_score, TC_Time = self.CalculateTCoffeAlignmentStatisticsFile(Dataset_filename, fut, alignStartTime)
            else:
                TC_TCS_score = self.GetAlignmentScore(Dataset_filename,  fut, self.DPrefixTC)
        else:
            Auxiliar.printError("Alignment Error: \n"+fut.result().stderr.decode())

        return TC_Align_Time,  TC_TCS_score, TC_Time



    def DNN_TCoffee_Alignment(self, Dataset_filename, Library_filename, do_statistics) -> float:

        self.DNN_TC_score: float = 0.0

        Dataset_Name_WithouttExt = os.path.splitext(Path(Dataset_filename).name)[0]
        Executor = concurrent.futures.ThreadPoolExecutor(1)

        # Build T-coffee command
        #command =  "dir "
        command = '/usr/bin/time -o ' + LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixDNN + self.DTimeOutputExtension
        so = platform.system()
        if so == "Darwin":
            command = '/usr/bin/time -o ' + LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixDNN + self.DTimeOutputExtension
        elif so == "Linux":
            command = '/usr/bin/time -f "%e %U %S" -o ' + LocalConf.DTimeOutputDir + Dataset_Name_WithouttExt + self.DPrefixDNN + self.DTimeOutputExtension
        else:
            Auxiliar.printError("Unknown plataform for time command.\n")
        command += " " + LocalConf.DTCoffeePgm  + " -in=" + Dataset_filename
        #command += " -outfile=" + self.OutputAlignmentsDirectory+Dataset_Name_WithouttExt+self.DPrefixDNN+self.DTfaAlignmentExtension
        command += " -run_name=" + self.OutputAlignmentsDirectory + Dataset_Name_WithouttExt + self.DPrefixDNN
        command += " -output " + self.DDefaultAlignmentOutput
        command += " -lib " + Library_filename
        command += " " + self.DOtherParameters
        #print('--- ', Dataset_filename, '-->', command)
        args = shlex.split(command)
        alignStartTime = time.time()
        #print ("\n"+command);
        fut = Executor.submit(subprocess.run, args, shell=False,
                              stderr=subprocess.PIPE, stdout=subprocess.PIPE)

        if fut.result().returncode==0:
            if (self.CalculateAlignmentStatistics and do_statistics):
                #print("--- Calculate Stadistics of ",Path(Dataset_filename).name, " with library",Path(Library_filename).name)
                #fut = Executor.submit(CalculateAlignmentStatisticsFile, Dataset_filename, Library_filename, fut)
                self.DNN_TC_score = self.CalculateDNNAlignmentStatisticsFile(Dataset_filename, Library_filename, fut, alignStartTime)
            else:
                self.DNN_TC_score = self.GetAlignmentScore(Dataset_filename,  fut, self.DPrefixDNN)
        else:
            Auxiliar.printError("Alignment Error: \n"+fut.result().stderr.decode())

        return self.DNN_TC_score



    # Processing  arguments
    def init_argparse(self) -> argparse.ArgumentParser:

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
            help='Shows Debugging messages'
        )
        parser.add_argument('-en', "--experiment_name",
            dest='ExperimentName',
            default=self.ExperimentName,
            help='Experiment Name'
        )
        parser.add_argument("-r", "--random_seed",
            dest='Random',
            action='store_true',
            default=self.Random,
            help='Initialize the random seed for torch and python'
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
            #nargs='*',
            help = 'Directory/ies that contains the inputs datasets to process'
        )
        parser.add_argument('-o', '--output_file',
            dest='OutLibraryFilename',
            type=argparse.FileType('w'),
            help = 'Output library filename'
        )
        parser.add_argument('-od', '--output_dir',
            dest='OutputDir',
            #type=PathType(exists=False, type='dir'),
            help = 'Output libraries directory'
        )
        parser.add_argument('-om', '--model_output_file',
            dest='OutModelFilename',
            type=argparse.FileType('w'),
            help = 'DNN Model filename'
        )
        parser.add_argument("-no", "--new_only",
            dest='DoOnlyNewLibraries',
            action='store_true',
            default=self.DoOnlyNewLibraries,
            help='When training multiple libraries, calculate only the news ones'
        )
        parser.add_argument('-ten', '--training_executions_number',
            dest='TrainingExecsNumber',
            type = int,
            default = self.TrainingExecsNumber,
            help='Number of execution of each DNN Trainings'
        )

        self.Arch_Group = parser.add_argument_group(title='DNN Architecture', description='Define the neuronal network architecture')
        self.Arch_Group.add_argument('-a', '--architecture',
            dest = 'DNN_Architecture',
            choices = ['autoencoder', 'mlp', 'generic', 'classificator'],
            default = 'mlp',
            help = 'DNN Architecture'
        )
        self.Arch_Group.add_argument('-ai', '--arch_inputs',
            dest='Inputs',
            type = int,
            default = self.Inputs,
            help='Architecture Inputs'
        )
        self.Arch_Group.add_argument('-ao', '--arch_outputs',
            dest='Outputs',
            type = int,
            default = self.Outputs,
            help='Architecture outputs'
        )
        self.Arch_Group.add_argument('-el', '--embedding_layer',
            dest='EmbeddingLayer',
            action ='store_true',
            default = self.EmbeddingLayer,
            help='Architecture use Embedding Layer'
        )
        self.Arch_Group.add_argument('-es', '--embedding_size',
            dest='EmbeddingSize',
            type = int,
            default = self.EmbeddingSize,
            help='Architecture Embedding size'
        )
        self.Arch_Group.add_argument('-ed', '--embedding_dims',
            dest='EmbeddingDims',
            type = int,
            default = self.EmbeddingDims,
            help='Architecture Embedding dimensions'
        )
        self.Arch_Group.add_argument('-ep', '--embedding_padding',
            dest='EmbeddingPadding',
            action ='store_true',
            default = self.EmbeddingPadding,
            help='Architecture use Embedding Padding'
        )
        self.Arch_Group.add_argument('-epi', '--embedding_padding_index',
            dest='EmbeddingPaddingIdx',
            type = int,
            default = self.EmbeddingPaddingIdx,
            help='Architecture Embedding Padding Index'
        )

        autoencoder_arch_group = parser.add_argument_group(title='AutoEncoder Architecture', description='Define the MLP neuronal network architecture')
        autoencoder_arch_group.add_argument('-er', '--encoder_replicated_entries',
            dest='Replicated_Entries',
            default = self.Replicated_Entries,
            type=int,
            help='AutoEncoder input data replicated entries'
        )
        autoencoder_arch_group.add_argument('-erc', '--encoder_replicated_columns',
            dest='Replicated_Columns',
            nargs='+',
            type=int,
            help='AutoEncoder input data replicated columns'
        )
        mlp_arch_group = parser.add_argument_group(title='MLP Architecture', description='Define the MLP neuronal network architecture')
        mlp_arch_group.add_argument('-mls', '--mlp_layers_size',
            dest='Layers_Size',
            nargs='+',
            type=int,
            help='MLP Architecture layers size'
        )
        mlp_arch_group.add_argument('-mis', '--mlp_include_score',
            dest='Include_Score',
            action='store_true',
            default=False,
            help='MLP Architecture Include Score in Entries'
        )

        generic_arch_group = parser.add_argument_group(title='Generic Architecture', description='Define the Generic neuronal network architecture')
        generic_arch_group.add_argument('-gls', '--generic_layers_size',
            dest='Layers_Size',
            nargs='+',
            type=int,
            help='Generic Architecture layers size'
        )
        generic_arch_group.add_argument('-gis', '--generic_include_score',
            dest='Include_Score',
            action='store_true',
            default=False,
            help='Generic Architecture Include Score in Entries'
        )
        generic_arch_group.add_argument('-glt', '--generic_layers_types',
                                        dest='Layers_Types',
                                        nargs='+',
                                        type=DnnLayerType,
                                        choices=list(DnnLayerType),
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
                                        type=DnnLayerActivation,
                                        choices=list(DnnLayerActivation),
                                        help='Generic Architecture layers activation'
                                        )
        parser.add_argument('-dn', '--dataset_normalized',
            dest='DatasetNormalized',
            action='store_true',
            default=False,
            help='Use normalized dataset'
        )
        parser.add_argument('-dnt', '--dataset_normalization_type',
            dest='DatasetNormalizationType',
            type=TDatasetNormalizationType,
            choices=list(TDatasetNormalizationType),
            default='NormMaxMin',
            help='Dataset normalization type'
        )
        parser.add_argument('-ds', '--dataset_sorted',
            dest='DatasetSorted',
            action='store_true',
            default=False,
            help='Sort Dataset'
        )
        parser.add_argument('-ln', '--library_normalized',
            dest='LibraryNormalized',
            action='store_true',
            default=False,
            help='Use normalized library'
        )
        parser.add_argument('-ls', '--library_sorted',
            dest='LibrarySorted',
            action='store_true',
            default=False,
            help='Sort library by columns'
        )
        parser.add_argument('-lfls', '--library_filter_low_scores',
            dest='FilterLowScores',
            action='store_true',
            default=False,
            help='Remove library low scores'
        )
        parser.add_argument('-lfms', '--library_filter_min_score',
            dest='FilterMinScore',
            type=int,
            default=self.FilterMinScore,
            help='Filter library minimum scores'
        )
        training_group = parser.add_argument_group(title='DNN training parameters', description='Define the neuronal network training parameters')
        training_group.add_argument('-d', '--dropout',
            dest = 'NeuralNetworkDropProbability',
            type=float,
            default = self.NeuralNetworkDropProbability,
            help = 'Dropout probability'
        )
        training_group.add_argument('-sd', '--score_dropout',
            dest='RandomDropScoreEntries',
            action='store_true',
            default=False,
            help='Random Dropout Score Entries'
        )
        training_group.add_argument('-sdp', '--score_dropout_prob',
            dest = 'RandomDropScoreEntriesProbability',
            type=float,
            default = self.RandomDropScoreEntriesProbability,
            help = 'Score Entries Dropout probability'
        )
        training_group.add_argument('-sni', '--sequences_not_include',
            dest='Include_Sequences',
            action='store_false',
            default=True,
            help='Not Include input sequences on training'
        )
        training_group.add_argument('-sqd', '--sequence_dropout',
            dest='RandomDropSeqEntries',
            action='store_true',
            default=False,
            help='Random Dropout Sequences Entries'
        )
        training_group.add_argument('-sqdp', '--sequence_dropout_prob',
            dest = 'RandomDropSeqEntriesProbability',
            type=float,
            default = self.RandomDropScoreEntriesProbability,
            help = 'Sequences Entries Dropout probability'
        )
        training_group.add_argument('-b', '--batch_size',
            dest = 'BatchSize',
            type=int,
            default = self.DBatchSize,
            help = 'Batch size'
        )
        training_group.add_argument('-s', '--shuffle_data',
            dest = 'ShuffleTrainingData',
            action='store_true',
            default=False,
            help = 'Shuffle training data'
        )
        training_group.add_argument('-lr', '--learning_rate',
            dest = 'LearningRate',
            type=float,
            default = self.LearningRate,
            help = 'DNN Architecture'
        )
        training_group.add_argument('-to', '--optimizer',
            dest = 'OptimizerType',
            choices = ['sgd', 'adam', 'sparseadam'],
            default = 'sgd',
            help = 'DNN Architecture'
        )
        training_group.add_argument('-tec', '--training_end_cond',
            dest = 'TrainingEndCondition',
            type = TTrainingEndConditionType,
            choices = list(TTrainingEndConditionType),
            default = 'byEpochs',
            help = 'Training Finalization Condition'
        )
        training_group.add_argument('-e', '--Epochs',
            dest = 'Epochs',
            type=int,
            default = self.DEpochs,
            help = 'Training Epochs'
        )
        training_group.add_argument('-tecv', '--end_cond_max_value',
            dest = 'EndCondMaxValue',
            type=float,
            default = self.DEndCondMaxValue,
            help = 'Training End Condition finish value'
        )
        training_group.add_argument('-teci', '--end_cond_epochs_without_improvement',
            dest = 'EndCondEpochsWithoutImprovement',
            type=int,
            default = self.DEndCondEpochsWithoutImprovement,
            help = 'Training End Condition epochs without improvement'
        )

        Alignment_group = parser.add_argument_group(title='NN-Coffee Alignment parameters', description='Define the NN-Coffee Alignment calculation parameters')
        Alignment_group.add_argument('-na', '--n_alignment',
            dest = 'DoAlignment',
            action='store_true',
            default=False,
            help = 'Calculate NN-Coffee Alignment'
        )
        Alignment_group.add_argument('-nas', '--n_align_steps',
            dest = 'DoAlignmentSteps',
            type=int,
            default = self.DoAlignmentSteps,
            help = 'Every steps to calculate alignment'
        )
        Alignment_group.add_argument('-nad','--n_align_dir',
            dest='OutputAlignmentsDirectory',
            #type = PathType(exists=True, type='dir'),
            help = 'Directory where NN-Coffee alignments will be generated'
        )
        Alignment_group.add_argument('-ns', '--n_stats',
            dest = 'CalculateAlignmentStatistics',
            action='store_true',
            default=False,
            help = 'Calculate NN-Coffee Alignment statistics'
        )
        Alignment_group.add_argument('-nstf','--n_stats_file',
            dest='StatisticsFile',
            type=str,
            help = 'NN-Coffee Alignments Statistics file path/name'
        )
        Alignment_group.add_argument('-nsa', '--n_add_stats',
            dest = 'AppendStatistics',
            action='store_true',
            default=False,
            help = 'Append current alignment statistics to the file'
        )
        Alignment_group.add_argument('-nstn', '--n_stats_name',
            dest = 'StatisticsTestName',
            default = self.StatisticsTestName,
            help = 'NN-Coffee Alignments Statistics test name'
        )
        Alignment_group.add_argument('-nsan', '--n_add_neural_stats',
            dest = 'IncludeNeuralNetworkStatistics',
            action='store_true',
            default=False,
            help = 'Include Neural Networs statistics to the file'
        )

        Testing_group = parser.add_argument_group(title='DNN Testing parameters', description='Define the DNN testing parameters')
        Testing_group.add_argument('-t', '--do_testing',
            dest = 'DoTestTrainingParameters',
            action='store_true',
            default=False,
            help = 'Perform DNN testing'
        )
        Testing_group.add_argument('-tn', '--testing_name',
            dest = 'TestingTestName',
            default = self.TestingTestName,
            help = 'Testing test name'
        )
        Testing_group.add_argument('-ts', '--t_show_stats',
            dest = 'TestingShowTestingStats',
            action='store_true',
            default=self.TestingShowTestingStats,
            help = 'Shows testing statistics'
        )
        Testing_group.add_argument('-tw', '--t_write_stats',
            dest = 'TestingWriteTestingStats',
            action='store_true',
            default=False,
            help = 'Shows testing statistics'
        )
        Testing_group.add_argument('-twa', '--t_add_stats',
            dest = 'TestingAppendStats',
            action='store_true',
            default=False,
            help = 'Append current alignment statistics to the file'
        )

        return parser


    def setArguments(self, args) -> None:
        if (args.Verbose):
            print('Verbose: ', args.Verbose)
            self.Debug = args.Verbose

        if (args.ExperimentName):
            print('ExperimentName: ', args.ExperimentName)
            self.ExperimentName = args.ExperimentName

        if (args.Random):
            print('Random: ', args.Random)
            self.Random = args.Random

        if self.Random or self.TrainingExecsNumber>1:
            seed = int(time.time()) % 2 ** 32
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        '''
        if (args.InputsDir):
            print('Inputs Directory: ', args.InputsDir)
            self.InputDir = args.InputsDir

        if (args.OutputDir):
            print('Output Directory: ', args.OutputDir)
            self.OutputDir = args.OutputDir
        '''

        if (args.DoOnlyNewLibraries):
            print('Do Only New Libraries: ', args.DoOnlyNewLibraries)
            self.DoOnlyNewLibraries = args.DoOnlyNewLibraries

        if (args.TrainingExecsNumber):
            print('TrainingExecsNumber: ', args.TrainingExecsNumber)
            self.TrainingExecsNumber = int(args.TrainingExecsNumber)

        if (args.DNN_Architecture):
            print('DNN_Architecture: ', args.DNN_Architecture)
            if (args.DNN_Architecture == 'mlp'):
                self.DNN_Architecture = DnnArchitecture.MLP
            elif (args.DNN_Architecture == 'autoencoder'):
                self.DNN_Architecture = DnnArchitecture.Autoencoder
            elif (args.DNN_Architecture == 'generic'):
                self.DNN_Architecture = DnnArchitecture.Generic
            else:
                self.DNN_Architecture = DnnArchitecture.Unknown

        if (args.Inputs):
            print('Inputs: ', args.Inputs)
            self.Inputs = int(args.Inputs)

        if (args.Outputs):
            print('Outputs: ', args.Outputs)
            self.Outputs = int(args.Outputs)

        print('NeuralNetworkDropProbability: ', args.NeuralNetworkDropProbability)
        self.NeuralNetworkDropProbability = args.NeuralNetworkDropProbability

        if (args.RandomDropScoreEntries):
            print('RandomDropScoreEntries: ', args.RandomDropScoreEntries)
            self.RandomDropScoreEntries = args.RandomDropScoreEntries

        print('RandomDropScoreEntriesProbability: ', args.RandomDropScoreEntriesProbability)
        self.RandomDropScoreEntriesProbability = args.RandomDropScoreEntriesProbability

        if (not args.Include_Sequences):
            print('Include_Sequences: ', args.Include_Sequences)
            self.Include_Sequences = args.Include_Sequences

        if (args.RandomDropSeqEntries):
            print('RandomDropSeqEntries: ', args.RandomDropSeqEntries)
            self.RandomDropSeqEntries = args.RandomDropSeqEntries

        if (args.RandomDropSeqEntriesProbability):
            print('RandomDropSeqEntriesProbability: ', args.RandomDropSeqEntriesProbability)
            self.RandomDropSeqEntriesProbability = args.RandomDropSeqEntriesProbability

        if (args.EmbeddingLayer):
            print('EmbeddingLayer: ', args.EmbeddingLayer)
            self.EmbeddingLayer = args.EmbeddingLayer

        if (args.EmbeddingSize):
            print('EmbeddingSize: ', args.EmbeddingSize)
            self.EmbeddingSize = args.EmbeddingSize

        if (args.EmbeddingDims):
            print('EmbeddingDims: ', args.EmbeddingDims)
            self.EmbeddingDims = args.EmbeddingDims

        if (args.EmbeddingPadding):
            print('EmbeddingPadding: ', args.EmbeddingPadding)
            self.EmbeddingPadding = args.EmbeddingPadding
            print('EmbeddingPaddingIdx: ', args.EmbeddingPaddingIdx)
            self.EmbeddingPaddingIdx = args.EmbeddingPaddingIdx

        if (self.DNN_Architecture == DnnArchitecture.Generic):
            # Generic Architecture
            if (args.Layers_Size):
                print('Layers_Size: ', args.Layers_Size)
                self.Layers_Size = args.Layers_Size

            print('Include_Score: ', args.Include_Score)
            self.Include_Score = args.Include_Score

            if (args.Layers_Types):
                print('Layers_Types: ', args.Layers_Types)
                self.Layers_Types = args.Layers_Types

            if (args.Layers_Dropout):
                print('Layers_Dropout: ', args.Layers_Dropout)
                self.Layers_Dropout = args.Layers_Dropout

            if (args.Layers_Activation):
                print('Layers_Activation: ', args.Layers_Activation)
                self.Layers_Activation = args.Layers_Activation

        if (self.DNN_Architecture == DnnArchitecture.MLP):
            # MLP Architecture
            if (args.Layers_Size):
                print('Layers_Size: ', args.Layers_Size)
                self.Layers_Size = args.Layers_Size

            print('Include_Score: ', args.Include_Score)
            self.Include_Score = args.Include_Score

        if (self.DNN_Architecture == DnnArchitecture.Autoencoder):
            # Autoencoder Architecture
            if (args.Replicated_Entries):
                print('Replicated_Entries: ', args.Replicated_Entries)
                self.Replicated_Entries = args.Replicated_Entries
            if (args.Replicated_Columns):
                print('Replicated_Columns: ', args.Replicated_Columns)
                self.Replicated_Columns = args.Replicated_Columns
            self.Include_Score = True
        else:
            self.Replicated_Entries = 0
            self.Replicated_Columns = 0

        if (args.LibraryNormalized):
            print('LibraryNormalized: ', args.LibraryNormalized)
            self.LibraryNormalized = args.LibraryNormalized

        if (args.LibrarySorted):
            print('LibrarySorted: ', args.LibrarySorted)
            self.LibrarySorted = args.LibrarySorted

        if (args.DatasetNormalized):
            print('DatasetNormalized: ', args.DatasetNormalized)
            self.DatasetNormalized = args.DatasetNormalized

        if (args.DatasetNormalizationType):
            print('DatasetNormalizationType: ', args.DatasetNormalizationType)
            self.DatasetNormalizationType = args.DatasetNormalizationType

        if (args.DatasetSorted):
            print('DatasetSorted: ', args.DatasetSorted)
            self.DatasetSorted = args.DatasetSorted

        if (args.FilterLowScores):
            print('FilterLowScores: ', args.FilterLowScores)
            self.FilterLowScores = args.FilterLowScores

        if (args.FilterMinScore):
            print('FilterMinScore: ', args.FilterMinScore)
            self.FilterMinScore = args.FilterMinScore

        # Training Parameters
        if (args.BatchSize):
            print('BatchSize: ', args.BatchSize)
            self.BatchSize = int(args.BatchSize)

        if (args.ShuffleTrainingData):
            print('ShuffleTrainingData: ', args.ShuffleTrainingData)
            self.ShuffleTrainingData = int(args.ShuffleTrainingData)

        if (args.TrainingEndCondition):
            print('TrainingEndCondition: ', args.TrainingEndCondition)
            self.TrainingEndCondition = args.TrainingEndCondition

        if (args.Epochs):
            print('Epochs: ', args.Epochs)
            self.Epochs = int(args.Epochs)

        if (args.EndCondMaxValue):
            print('EndCondMaxValue: ', args.EndCondMaxValue)
            self.EndCondMaxValue = float(args.EndCondMaxValue)

        if (args.EndCondEpochsWithoutImprovement):
            print('EndCondEpochsWithoutImprovement: ', args.EndCondEpochsWithoutImprovement)
            self.EndCondEpochsWithoutImprovement = int(args.EndCondEpochsWithoutImprovement)

        if (args.LearningRate):
            print('LearningRate: ', args.LearningRate)
            self.LearningRate = float(args.LearningRate)

        if (args.OptimizerType):
            print('OptimizerType: ', args.OptimizerType)
            if (args.OptimizerType == 'sgd'):
                self.OptimizerType = DnnOptimizer.SGD
            elif (args.OptimizerType == 'adam'):
                self.OptimizerType = DnnOptimizer.ADAM
            elif (args.OptimizerType == 'sparseadam'):
                self.OptimizerType = DnnOptimizer.SparseADAM
            else:
                self.OptimizerType = DnnOptimizer.Unknown

        if (args.OutLibraryFilename):
            print('OutLibraryFilename: ', args.OutLibraryFilename)
            self.outputLibraryFilename = args.OutLibraryFilename

        # NN-Coffee alignment Parameters
        if (args.DoAlignment):
            print('DoAlignment: ', args.DoAlignment)
            self.DoAlignment = args.DoAlignment

        if (args.DoAlignmentSteps):
            print('DoAlignmentSteps: ', args.DoAlignmentSteps)
            self.DoAlignmentSteps = int(args.DoAlignmentSteps)

        if (args.OutputAlignmentsDirectory):
            print('OutputAlignmentsDirectory: ', args.OutputAlignmentsDirectory)
            self.OutputAlignmentsDirectory = LocalConf.DOutputHome + args.OutputAlignmentsDirectory

        if (args.CalculateAlignmentStatistics):
            print('CalculateAlignmentStatistics: ', args.CalculateAlignmentStatistics)
            self.CalculateAlignmentStatistics = args.CalculateAlignmentStatistics

        if (args.AppendStatistics):
            print('AppendStatistics: ', args.AppendStatistics)
            self.AppendStatistics = args.AppendStatistics

        if (args.StatisticsFile):
            print('StatisticsFile: ', args.StatisticsFile)
            print('StatisticsFile2: ', self.DStatisticsDirectory+args.StatisticsFile)
            self.StatisticsFile = Path(self.DStatisticsDirectory+args.StatisticsFile)
            self.StatisticsFile.parent.mkdir(parents=True, exist_ok=True)
            #print(self.StatisticsFile.resolve())
            #print('StatisticsFile3: ', self.StatisticsFile.absolute())
            #print('StatisticsFile3: ', self.StatisticsFile.resolve())



        if (args.StatisticsTestName):
            print('StatisticsTestName: ', args.StatisticsTestName)
            self.StatisticsTestName = args.StatisticsTestName

        if (args.IncludeNeuralNetworkStatistics):
            print('IncludeNeuralNetworkStatistics: ', args.IncludeNeuralNetworkStatistics)
            self.IncludeNeuralNetworkStatistics = args.IncludeNeuralNetworkStatistics

        if (args.CalculateAlignmentStatistics):
            print('CalculateAlignmentStatistics: ', args.CalculateAlignmentStatistics)
            self.CalculateAlignmentStatistics = args.CalculateAlignmentStatistics

        # Testing
        if (args.DoTestTrainingParameters):
            print('DoTestTrainingParameters: ', args.DoTestTrainingParameters)
            self.DoTestTrainingParameters = args.DoTestTrainingParameters

        if (args.TestingTestName):
            print('TestingTestName: ', args.TestingTestName)
            self.TestingTestName = args.TestingTestName

        if (args.TestingShowTestingStats):
            print('TestingShowTestingStats: ', args.TestingShowTestingStats)
            self.TestingShowTestingStats = args.TestingShowTestingStats

        if (args.TestingWriteTestingStats):
            print('TestingWriteTestingStats: ', args.TestingWriteTestingStats)
            self.TestingWriteTestingStats = args.TestingWriteTestingStats

        if (args.TestingAppendStats):
            print('TestingAppendStats: ', args.TestingAppendStats)
            self.TestingAppendStats = args.TestingAppendStats


        self.InputArgs = args




    def process(self) -> None:

        self.Initialization()

        # Input files
        if (self.InputArgs.input_files):
            print('Input files: ', self.InputArgs.input_files)
            for file in self.InputArgs.input_files:
                libdataset = file.name
                print(libdataset)
                if Path(libdataset).suffix==".tc_pri_lib":
                    for x in range(1):
                        #self.ProcessDatasetFile(libdataset, self.outputLibraryFilename.name)
                        self.MultipleProcessDatasetFile(libdataset,  self.outputLibraryFilename.name)

        if (self.InputArgs.InputDir):
            print('Input Dir: ', self.InputArgs.InputDir)
            DatasetsDirectory = self.InputArgs.InputDir
            OutputDirectory = Path(LocalConf.DOutputHome+self.InputArgs.OutputDir).parent
            self.ProcesssDatasetsDirectory(self.InputArgs.InputDir, LocalConf.DOutputHome + self.InputArgs.OutputDir)




    def TestTrainingParameters(self) -> None:
        '''

        :return:
        '''

        '''
        #BatchSize -> Rango
        # ShuffleTrainingData -> boolean
        Random = False
        RandomDropScoreEntries = False  # ¿Random null entries?
        RandomDropScoreEntriesProbability = 0.0  # Random null entries probability
        # NeuralNetworkDropProbability = 0.0
        LearningRate = 1e-3
        Momentum = 0.9
        '''

        #self.initTestTraining()

        # Testing Original Parameters
        #original_stats = self.DoTest("Original")
        #self.AddTestStats(original_stats, "Original")

        # Testing Neural Network Epochs
        if self.DDoTesting["Epochs"]:
            original_epochs = self.Epochs
            for epochs in range(self.DFirstEpochRange, self.DLastEpochRange+1, self.DStepEpochRange):
                if epochs != original_epochs:
                    print(bcolors.MAGENTA + f'(Testing Parameters: Epochs = {epochs}).' + bcolors.ENDC, end='\n')
                    self.Epochs = epochs
                    epochs_stats = self.DoTest("Epochs_"+str(epochs))
                    #self.AddTestStats(epochs_stats, "Epochs_"+str(epochs))
                #else:
                    #self.AddTestStats(original_stats, "Epochs_Orig_"+str(epochs))
            self.Epochs = original_epochs

        # Testing Shuffle TrainingData
        if self.DDoTesting["Suffle"]:
            original_suffletrainingdata = self.ShuffleTrainingData
            for suffle in [False, True]:
                if (suffle!=original_suffletrainingdata):
                    print(bcolors.MAGENTA + f'(Testing Parameters: ShuffleTrainingData = {suffle}).' + bcolors.ENDC, end='\n')
                    self.ShuffleTrainingData = suffle
                    suffle_stats = self.DoTest("ShuffleTrainingData_"+str(self.ShuffleTrainingData))
                    #self.AddTestStats(suffle_stats, "ShuffleTrainingData_"+str(self.ShuffleTrainingData))
                #else:
                    #self.AddTestStats(original_stats, "ShuffleTrainingData_Orig_"+str(self.ShuffleTrainingData))
            self.ShuffleTrainingData = original_suffletrainingdata

        # Testing Batch size
        if self.DDoTesting["BatchSize"]:
            original_batchsize = self.BatchSize
            #for batchsize in range(int(self.BatchSize / 2), self.BatchSize * 2, int(self.BatchSize / 2)):
            for batchsize in self.DBatchSizeRange:
                #if (batchsize != original_batchsize):
                    print(bcolors.MAGENTA + f'(Testing Parameters: Batch size = {batchsize}).' + bcolors.ENDC, end='\n')
                    self.BatchSize = batchsize
                    batch_stats = self.DoTest("BatchSize_"+str(batchsize))
                    #self.AddTestStats(batch_stats, "BatchSize_"+str(batchsize))
                #else:
                    #self.AddTestStats(original_stats, "BatchSize_Orig_"+str(batchsize))
            self.BatchSize = original_batchsize


        # Testing Neural Network Drop Probability
        if self.DDoTesting["DropProbability"]:
            original_dropprobability = self.NeuralNetworkDropProbability
            '''
            original_power_prob = math.log10(original_dropprobability)
            power_prob_range = np.array(self.DDropProbabilityRange)+original_power_prob
            for drop_power in power_prob_range:
                dropprobability = pow(10,float(drop_power))
            '''
            for dropprobability in self.DDropProbabilityRange:
                #dropprobability = float(dropprobability)
                #if (dropprobability != original_dropprobability):
                    if dropprobability<1.0:
                        print(bcolors.MAGENTA + f'(Testing Parameters: NeuralNetworkDropProbability = {dropprobability}).' + bcolors.ENDC, end='\n')
                        self.NeuralNetworkDropProbability = dropprobability
                        dropprobability_stats = self.DoTest("DropProbability_"+"{:.4f}".format(dropprobability))
                        #self.AddTestStats(dropprobability_stats, "DropProbability_"+"{:.4f}".format(dropprobability))
                #else:
                    #self.AddTestStats(original_stats, "DropProbability_Orig_"+"{:.4f}".format(original_dropprobability))
            self.NeuralNetworkDropProbability = original_dropprobability


        # Testing Neural Network LearningRate
        if self.DDoTesting["LearningRate"]:
            original_learningrate = self.LearningRate
            for learningrate in self.DLearningRateRange:
                #dropprobability = float(dropprobability)
                #if learningrate != original_learningrate:
                    if learningrate<1.0:
                        print(bcolors.MAGENTA + f'(Testing Parameters: LearningRate = {learningrate}).' + bcolors.ENDC, end='\n')
                        self.LearningRate = learningrate
                        learningrate_stats = self.DoTest("LearningRate_"+"{:.6f}".format(learningrate))
                        #self.AddTestStats(learningrate_stats, "LearningRate_"+"{:.4f}".format(learningrate))
                #else:
                    #self.AddTestStats(original_stats, "LearningRate_Orig_"+"{:.4f}".format(learningrate))
            self.LearningRate = original_learningrate

        # Testing Neural Network Optimizer
        if self.DDoTesting["Optimizer"]:
            original_optimizer = self.OptimizerType
            for optimizertype in self.DOptimizerTypeRange:
                if optimizertype != original_optimizer:
                    print(bcolors.MAGENTA + f'(Testing Parameters: OptimizerType = {optimizertype}).' + bcolors.ENDC, end='\n')
                    self.OptimizerType = optimizertype
                    optimizer_stats = self.DoTest("OptimizerType_" + optimizertype.name)
                    #self.AddTestStats(optimizer_stats, "OptimizerType_" + optimizertype.name)
                #else:
                    #self.AddTestStats(original_stats, "OptimizerType_Orig_" + optimizertype.name)
            self.OptimizerType = original_optimizer

        # Testing Neural Network Layers Types
        if self.DDoTesting["LayerType"]:
            original_layertype = self.Layers_Types[0]
            for layertype in self.DLayerTypeRange:
                if layertype != original_layertype:
                    print(bcolors.MAGENTA + f'(Testing Parameters: Layers_Types = {layertype}).' + bcolors.ENDC, end='\n')
                    self.Layers_Types = [layertype]*len(self.Layers_Types)
                    optimizer_stats = self.DoTest("LayerType_" + layertype.name)
                    #self.AddTestStats(optimizer_stats, "LayerType_" + layertype.name)
                #else:
                    #self.AddTestStats(original_stats, "LayerType_Orig_" + layertype.name)
            self.Layers_Types = [original_layertype]*len(self.Layers_Types)


        # Testing Neural Network Layers Activation Types
        if self.DDoTesting["Layers_Activation"]:
            original_layeractivation = self.Layers_Activation[0]
            for layeractivation in self.DLayerActivationRange:
                if layeractivation != original_layeractivation:
                    print(bcolors.MAGENTA + f'(Testing Parameters: Layers_Activation = {layeractivation}).' + bcolors.ENDC, end='\n')
                    self.Layers_Activation = [layeractivation]*len(self.Layers_Activation)
                    optimizer_stats = self.DoTest("Layers_Activation_" + layeractivation.name)
                    #self.AddTestStats(optimizer_stats, "Layers_Activation_" + layeractivation.name)
                #else:
                    #self.AddTestStats(original_stats, "Layers_Activation_Orig_" + layeractivation.name)
            self.Layers_Activation = [original_layeractivation]*len(self.Layers_Activation)


        # Testing Neural Network Layers Activation Types
        if self.DDoTesting["GenericNet_Layers_Size"]:
            layers_size = self.DGenericNetworkLayersSizeRange
            original_layers_size = self.Layers_Size
            original_layers_dropout = self.Layers_Dropout
            for layers_conf in range(0,len(layers_size)):
                layersize = layers_size[layers_conf]
                print(bcolors.MAGENTA + f'(Testing Parameters: layers_conf = {layers_conf}).' + bcolors.ENDC, end='\n')
                if True or layersize != original_layers_size:
                    self.Layers_Size = layersize
                    self.Layers_Types = [self.Layers_Types[0]] * len(layersize)
                    self.Layers_Activation = [self.Layers_Activation[0]] * len(layersize)
                    self.Layers_Dropout = self.DGenericNetworkLayersDropoutRange[layers_conf]
                    layersize_stats = self.DoTest("Layers_Size_" + str(layersize))
                    #self.AddTestStats(layersize_stats, "Layers_Size_" + str(layersize))
                #else:
                    #self.AddTestStats(original_stats, "Layers_Size_" + str(layersize))
            self.Layers_Size = original_layers_size
            self.Layers_Types = [self.Layers_Types[0]] * len(original_layers_size)
            self.Layers_Activation = [self.Layers_Activation[0]]* len(original_layers_size)
            self.Layers_Dropout = original_layers_dropout

        if self.EmbeddingLayer:
            # Testing Embedding Layer Dimension
            if self.DDoTesting["EmbeddingSize"]:
                original_embeddingsize = self.EmbeddingSize
                for embeddingsize in self.DEmbeddingSizeRange:
                    if (embeddingsize != original_embeddingsize):
                        print(bcolors.MAGENTA + f'(Testing Parameters: EmbeddingSize = {embeddingsize}).' + bcolors.ENDC,end='\n')
                        self.EmbeddingSize = embeddingsize
                        batch_stats = self.DoTest("EmbeddingSize_"+str(embeddingsize))
                        #self.AddTestStats(batch_stats, "EmbeddingSize_"+str(embeddingsize))
                    #else:
                        #self.AddTestStats(original_stats, "EmbeddingSize_Orig_"+str(embeddingsize))
                self.EmbeddingSize = original_embeddingsize

            # Testing Embedding Layer Dimension
            if self.DDoTesting["EmbeddingDims"]:
                original_embeddingdims = self.EmbeddingDims
                for embeddingdims in self.DEmbeddingDimsRange:
                    if (embeddingdims != original_embeddingdims):
                        print(bcolors.MAGENTA + f'(Testing Parameters: EmbeddingDims = {embeddingdims}).' + bcolors.ENDC,end='\n')
                        self.EmbeddingDims = embeddingdims
                        batch_stats = self.DoTest("EmbeddingDims_"+str(embeddingdims))
                        #self.AddTestStats(batch_stats, "EmbeddingDims_"+str(embeddingdims))
                    #else:
                        #self.AddTestStats(original_stats, "EmbeddingDims_Orig_"+str(embeddingdims))
                self.EmbeddingDims = original_embeddingdims

            # Testing End Condition Epochs
            if self.DDoTesting["EndCondEpochs"]:
                original_endcondepochs = self.EndCondEpochsWithoutImprovement
                for endcondepochs in self.DEndCondEpochsRange:
                    if (endcondepochs != original_endcondepochs):
                        print(bcolors.MAGENTA + f'(Testing Parameters: EndCondEpochs = {endcondepochs}).' + bcolors.ENDC, end='\n')
                        self.EndCondEpochsWithoutImprovement = endcondepochs
                        batch_stats = self.DoTest("EndCondEpochs_"+str(endcondepochs))
                        #self.AddTestStats(batch_stats, "EndCondEpochs_"+str(endcondepochs))
                self.EndCondEpochsWithoutImprovement = original_endcondepochs


    def DoTest(self, sec: str) -> {}:
        self.TestSectionName = sec
        self.process()


    '''
    def DoTest(self, sec:str) -> {}:
        test_stats = {}
        total_stats = {}
        for self.CurrentExecNumber in range(1,self.TestTrainingExecsNumber+1):
            self.ResetTestStats()
            self.Training()
            self.SetTestStats(test_stats)
            print("Exec_"+str(self.CurrentExecNumber),end=" ")
            self.ShowTestStats(test_stats)

            if self.DTestingPartialFile:
                self.WritePartialTestStats(test_stats, sec+"_"+str(self.CurrentExecNumber))

            if self.CurrentExecNumber==1:
                self.SetTestStats(total_stats)
            else:
                self.addTestStats(total_stats, test_stats)

        # Calculate average statistics
        for key in self.DTestingMetricsFields:
            total_stats[key] = float(total_stats[key]) / self.TestTrainingExecsNumber

        if self.TestTrainingExecsNumber>1:
            print("Mean",end=" ")
            self.ShowTestStats(total_stats)

        if self.DTestingPartialFile and self.TestTrainingExecsNumber>1:
            self.WritePartialTestStats(total_stats, sec+"_Mean")

        return total_stats

    def addTestStats(self, total: {}, stat: {}) -> None:
        for key in self.DTestingMetricsFields:
            total[key] = total[key] + stat[key]

    def ResetTestStats(self) -> None:
        # Init DNN training statistics
        self.TrainMeanError = 0
        self.TrainMeanErrorSquared = 0
        self.TrainMeanScaledError = 0
        self.TrainMeanScaledErrorSquared = 0
        self.TrainingTime = 0

    def SetTestStats(self, stat:{}) -> None:
        if self.DTestingIncludeTestingStats: self.SetTestingStats(stat)
        if self.DTestingIncludeTrainingStats: self.SetTrainingStats(stat)
        if self.DTestingIncludeArchParameters: self.SetArchitectureParams(stat)

    def SetTestingStats(self, stat: {}) -> None:
        stat['TestName'] = self.TestingTestName


        stat['TestSectionName'] = None
        stat['TestDate'] = datetime.datetime.now()
        stat['TestTrainingExecsNumber'] = self.TestTrainingExecsNumber

    def SetTrainingStats(self, stat: {}) -> None:
        # DNN training statistics
        stat['TotalEpochs'] = self.Epochs
        stat['CurrentEpoch'] = self.CurrentEpoch
        stat['ShuffleTrainingData'] = self.ShuffleTrainingData
        stat['BatchSize'] = self.BatchSize
        stat['Loss'] = self.Loss.item()
        stat['TrainingTime'] = self.TrainingTime
        stat['TrainMeanError'] = self.TrainMeanError
        stat['TrainMeanErrorSquared'] = self.TrainMeanErrorSquared
        stat['TrainMeanScaledError'] = self.TrainMeanScaledError
        stat['TrainMeanScaledErrorSquared'] = self.TrainMeanScaledErrorSquared
        stat['TrainMeanErrorPer'] = self.TrainMeanErrorPercentage
        stat['TrainMeanSquaredErrorPer'] = self.TrainMeanErrorSquaredPercentage
        ''
        stat["TrainMaxError"] = self.Mean_max_error
        stat["TrainMinError"] = self.Mean_min_error
        stat["TrainMedianError"] = self.Mean_median_error
        stat['TrainMeanErrorPer'] = self.Total_percentage_mean_mean_error
        stat["TrainMaxErrorPer"] = self.Total_percentage_mean_max_error
        stat["TrainMinErrorPer"] = self.Total_percentage_mean_min_error
        stat["TrainMedianErrorPer"] = self.Total_percentage_mean_median_error
        ''

    def SetArchitectureParams(self, stat: {}) -> None:
        # DNN architecture statistics
        stat['Arch_Type'] = self.DNN_Architecture.name
        stat['Arch_DropProbability'] = self.NeuralNetworkDropProbability
        stat['Arch_LearningRate'] = self.LearningRate
        stat['Arch_Optimizer'] = self.OptimizerType.name
        stat['Arch_Layers_Activation'] = str(self.Layers_Activation)
        stat['Arch_EmbeddingLayer'] = self.EmbeddingLayer
        stat['Arch_EmbeddingSize'] = self.EmbeddingSize
        stat['Arch_EmbeddingDims'] = self.EmbeddingDims
        stat['Arch_EmbeddingPadding'] = self.EmbeddingPadding
        stat['Arch_EmbeddingPaddingIdx'] = self.EmbeddingPaddingIdx
        if  self.DNN_Architecture==DnnArchitecture.Generic:
            stat['Arch_Gen_LayersNumber'] = len(self.Layers_Size)
            stat['Arch_Gen_LayersSize'] = str(self.Layers_Size)
            stat['Arch_Gen_LayersDropout'] = str(self.Layers_Dropout)
            stat['Arch_Gen_LayersTypes'] = str(self.Layers_Types)

    def AddTestStats(self, stat: {}, section) -> None:
        stat['TestSectionName'] = section
        with self.TestStatsMutex:
            self.TestingStatistics_df = pd.concat([self.TestingStatistics_df, pd.DataFrame(stat, index=[0])])

        if self.TestingShowTestingStats: self.ShowTestStats(stat)


    def ShowTestStats(self, stat:{}) -> None:
        print(stat)

    def WriteTestStats(self, stat_df: pd.DataFrame) -> None:

        if not (os.path.isfile(self.TestingFileName)) or not self.TestingAppendStats:
            file = open(self.TestingFileName, 'w')
            file.close()

        if (os.path.isfile(self.TestingFileName)):
            if self.TestingAppendStats and not Path(self.TestingFileName).stat().st_size==0:
                stat_df.to_csv( self.TestingFileName, mode='a', sep=self.DStatisticsFieldSeparator, index=False, \
                                header=False, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                decimal=self.DStatisticsDecimalSeparator)
            else:
                stat_df.to_csv( self.TestingFileName, mode='w', sep=self.DStatisticsFieldSeparator, index=False, \
                                header=True, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                decimal=self.DStatisticsDecimalSeparator)
        else:
            Auxiliar.printWarning('Statistics Warnning '+ self.TestingFileName+' not found')


    def WritePartialTestStats(self, stat:{}, sec: str) -> None:

        #backup_sec = stat['TestSectionName']
        stat['TestSectionName'] = sec
        partialStatistics_df = pd.DataFrame(np.empty(0, dtype=self.TestingStatisticsColsTypes))
        partialStatistics_df = pd.concat([partialStatistics_df, pd.DataFrame(stat, index=[0])])
        #stat['TestSectionName'] = backup_sec

        if Path(self.TestingPartialFileName).stat().st_size==0:
            partialStatistics_df.to_csv(self.TestingPartialFileName, mode='w', sep=self.DStatisticsFieldSeparator, index=False, \
                                        header=True, float_format=self.DStatisticsFloatFormat,
                                        date_format=self.DStatisticsDateFormat, \
                                        decimal=self.DStatisticsDecimalSeparator)
        else:
            partialStatistics_df.to_csv(self.TestingPartialFileName, mode='a', sep=self.DStatisticsFieldSeparator, index=False, \
                                        header=False, float_format=self.DStatisticsFloatFormat, date_format=self.DStatisticsDateFormat, \
                                        decimal=self.DStatisticsDecimalSeparator)

        '''