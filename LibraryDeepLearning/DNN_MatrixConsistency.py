#!/usr/bin/env python3
import sys

import os

os.environ['KMP_DUPLICATE_LIB_OK']='True'

from MatrixDeepLearning import *

try:
    # python 3.4+ should use builtin unittest.mock not mock package
    from unittest.mock import patch
except ImportError:
    from mock import patch


def main() -> None:
    global DnnMatrix

    # Create library object
    DnnMatrix = MatrixDeepLearning()

    # Process arguments
    parser = DnnMatrix.init_argparse()
    parser.print_help()
    #args = parser.parse_args()
    args, unknown = parser.parse_known_args()
    args = parser.parse_args()
    #print('Main:',args)

    # setting up arguments in the class.
    DnnMatrix.setArguments(args)

    if DnnMatrix.DoTestTrainingParameters:
        DnnMatrix.TestTrainingParameters()
    else:
        DnnMatrix.initTestTraining()
        original_stats = DnnMatrix.DoTest("Original")
        DnnMatrix.AddTestStats(original_stats, "Original")
        DnnMatrix.WriteTestStats(DnnMatrix.TestingStatistics_df)
        # DnnMatrix.Training()

        # Save model
        if DnnMatrix.Debug: summary(DnnMatrix.DNN_Model, input_size=(DnnMatrix.BatchSize, 2), dtypes=[torch.long])
        torch.save(DnnMatrix.DNN_Model.state_dict(), "./Output/Models/"+DnnMatrix.ExperimentName+'.pth')



def test():

    # Test MLP DNN architecture
    testargs = ["DNN_MatrixConsistency.py",\
                "-a", "mlp", "-ai", "2", "-ao", "1",\
                "-mls", "6", "12", "6", "1",\
                "-dn", "-d", "0", "-b", "50", "-e", "1000", "-to", "sgd"
               ]


    # Test generic DNN architecture
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-gls", "6", "12", "24", "12", "6", "1", \
                "-gld", "0.1", "0.2", "0.2", "0.2", "0.1", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "tanh", "tanh", "tanh", "tanh", "tanh", "tanh", \
                "-dn", "-d", "0", "-b", "25", "-e", "100", "-to", "sgd"
               ]

    # Test generic DNN architecture
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-gls", "4", "8", "1",  \
                "-gld", "0", "0", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "-dn", "-d", "0.0", "-b", "50", "-s", "-e", "100", "-to", "adam"
               ]

    # Test Clasificator DNN architecture
    testargs = ["DNN_MatrixConsistency.py", \
                "-c", \
                "-a", "classificator",
                "-cls", "15", "25", "15", \
                "-cld", "0", "0", "0",  \
                "-clt", "linear", "linear", "linear", \
                "-cla", "relu", "relu", "relu", \
                "-d", "0.1", "-b", "100", "-s", "-e", "1500", "-to", "sgd", \
                "-dn", "-de", "2000", "-lr","0.00001"
                ]

    # Epoch 1500: 100%|██████████| 1500/1500 [00:39<00:00, 38.12it/s, acc=30.1, loss=1.97]


    # Test generic DNN architecture
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-gls", "6", "12", "24", "12", "6", "1", \
                "-gld", "0", "0", "0", "0", "0", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", "relu", \
                "-dn", "-d", "0.1", "-b", "50", "-e", "200", "-to", "sgd", \
                "-de", "2000", "-dn", "-lr","0.0001"
               ]

    # Test generic DNN architecture
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-gls", "6", "12", "6", "1", \
                "-gld", "0", "0", "0", "0", \
                "-glt", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", \
                "-dn", "-d", "0", "-b", "50", "-e", "100", "-to", "sgd", \
                "-de", "2000", "-dn", "-lr","0.0001"
               ]


    # Best Parameters: Test generic DNN architecture with Enbending Layer
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-el", "-ed", "8", \
                "-gls", "30", "15", "1", \
                "-gld", "0.01", "0.01", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "-dn", "--dropout", "0.01", "--batch_size", "15", "-e", "500", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "-dnt", "MaxMin", \
                "--do_testing", "-tn", "TestMatrixEnbedingGenArch_Epochs", "-ts", "-twa"
                ]

    # Test generic DNN architecture with Enbending Layer
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-el", "-ed", "8", \
                "-gls", "30", "15", "1", \
                #                "-gls", "20", "10", "1", \
                "-gld", "0.01", "0.01", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "-dn", "-d", "0.01", "-b", "128", "-e", "200", "-to", "adam", \
                "-dn", "-lr", "0.01", \
                "-na", \
                "-dnt", "MaxMin", \
                "--do_testing", "-tn", "TestMatrixEnbedingGenArch_200", "-ts", "-twa"
                ]

    # Best Parameters: Test generic DNN architecture with Enbending Layer
    testargs = ["DNN_MatrixConsistency.py", \
                "-en", "BestParameters", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-el", "-ed", "15", \
#                "-gls", "30", "15", "1", \
                "-gls", "50", "20", "1", \
                "-gld", "0.01", "0.01", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "-dn", "--dropout", "0.01", "--batch_size", "100", "-e", "1000", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "-dnt", "MaxMin", \
                "--do_testing", "-tn", "TestMatrixEnbedingGenArch_Best_Epoch", "-ts", "-twa"
                ]

    # Best Generic DNN architecture with Enbending Layer
    testargs = ["DNN_MatrixConsistency.py", \
                "-en", "BestGenericMatrixLearning", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-el", "-ed", "4", \
#                "-gls", "30", "15", "1", \
                "-gls", "50", "25", "1", \
                "-gld", "0.01", "0.01", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "-dn", "--dropout", "0.01", "--batch_size", "20", "-e", "2000", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "-dnt", "MaxMin", \
                "-tn", "TestMatrixEnbedding", "-twa"
                ]

    with patch.object(sys, 'argv', testargs):
        main()
        #assert setup == "/home/fenton/project/setup.py"


if __name__== "__main__":
    test()


