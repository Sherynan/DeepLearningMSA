#!/usr/bin/env python3

from LibraryDeepLearning import *

try:
    # python 3.4+ should use builtin unittest.mock not mock package
    from unittest.mock import patch
except ImportError:
    from mock import patch


def main() -> None:

    outputLibraryFilename = ''

    # Create library object
    global DnnLib
    DnnLib = LibraryDeepLearning()

    # Process arguments
    print(' '.join(sys.argv))
    parser = DnnLib.init_argparse()
    #args = parser.parse_args()
    args, unknown = parser.parse_known_args()
    args = parser.parse_args()
    #print('Main:',args)

    # setting up arguments in the class.
    DnnLib.setArguments(args)

    if DnnLib.DoTestTrainingParameters:
        DnnLib.TestTrainingParameters()
    else:
        DnnLib.process()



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
                "-dn", "-de", "2000", "-lr", "0.00001"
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
                "-de", "2000", "-dn", "-lr", "0.0001"
               ]

    # Test generic DNN architecture
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-gls", "6", "12", "6", "1", \
                "-gld", "0", "0", "0", "0", \
                "-glt", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", \
                "-dn", "-d", "0", "-b", "50", "-e", "200", "-to", "sgd", \
                "-des", "2000", "-dn", "-lr", "0.0001"
               ]


    # Test generic DNN architecture with Enbending Layer
    testargs = ["DNN_MatrixConsistency.py", \
                "-a", "generic", "-ai", "2", "-ao", "1", \
                "-el", "-ed", "8", \
                "-gls", "30", "15", "1", \
                "-gld", "0.01", "0.01", "0", \
                "-glt", "linear", "linear", "linear",  \
                "-gla", "relu", "relu", "relu", \
                "-dn", "-d", "0.01", "-b", "20", "-e", "10000", "-to", "sgd", \
                "-dn", "-lr", "0.001", \
                "-na"
               ]

    # Test DNN-TCoffe original architecture
    testargs = ["DNN-TCoffee_v1.py",\
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib",\
                "-a", "generic", "-ai", "6", "-ao", "1",\
                "-gls", "12", "6", "1",\
                "-gld", "0.1", "0", "0",\
                "-glt", "linear", "linear", "linear",\
                "-gla", "sigmoid", "sigmoid", "sigmoid",\
                "-ln",  "--dropout", "0.01", "-b", "100", "-e", "100", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/",\
                "--n_stats", "--n_stats_file", "./Output/BB11001.AligStats",\
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "-dnt", "Rate"
               ]

    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB11005)
    testargs = ["DNN-TCoffee_v1.py", \
                "-en", "EmbenddingSize", \
                "../Test/BB11005.tc_pri_lib", "-o", "../NewLibs/BB11005.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "6", \
                #                "-gls", "30", "10", "1", \
                "-gls", "50", "25", "1", \
                "-gld", "0.01", "0.01", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                #                "-gls", "30", "15", "1",\
                #                "-gld", "0.1", "0", "0",\
                #                "-glt", "linear", "linear", "linear",\
                #                "-gla", "relu", "relu", "relu",\
                "--dropout", "0.01", "-b", "100", "-e", "500", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11005.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Small Alignment (BB11005)
    testargs = ["DNN-TCoffee_v1.py",\
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib",\
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "8", "--embedding_size", "6", \
                "-gls", "30", "20", "10", "1",\
                "-gld", "0.1", "0.02", "0.01", "0",\
                "-glt", "linear", "linear", "linear", "linear",\
                "-gla", "relu", "relu", "relu", "relu",\
#                "-gls", "30", "15", "1",\
#                "-gld", "0.1", "0", "0",\
#                "-glt", "linear", "linear", "linear",\
#                "-gla", "relu", "relu", "relu",\
                "--dropout", "0.01", "-b", "20", "-e", "2000",\
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/",\
                "--n_stats", "--n_stats_file", "./Output/BB11001.AligStats",\
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "-ln", "-dn", "-dnt", "MaxMin"
               ]


    # Test generic DNN architecture with Enbending Layer (without Sequences) - Small Alignment (BB11005)
    testargs = ["DNN-TCoffee_v1.py", \
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", '4', "-ao", "1", \
                "-el", "--embedding_dims", "8", \
                "-gls", "50", "25", "1", \
                "-gld", "0.01", "0.001", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "--dropout", "0.05", "-b", "200", "-e", "100", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11001_Adam20_SeqDrop25.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", \
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "100", "25", "1", \
                "-gld", "0.01", "0.001", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                #                "-gls", "30", "15", "1",\
                #                "-gld", "0.1", "0", "0",\
                #                "-glt", "linear", "linear", "linear",\
                #                "-gla", "relu", "relu", "relu",\
                "--dropout", "0.1", "-b", "100", "-e", "2000", \
                "--sequence_dropout", "--sequence_dropout_prob", "1.0", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11001_Adam20_SeqDrop25.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", \
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "100", "25", "1", \
                "-gld", "0.01", "0.001", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "--dropout", "0.1", "-b", "100", "-e", "2000", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11001_Adam20_SeqDrop25.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB11005)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "Library_BB11005", \
                "../Test/BB11005.tc_pri_lib", "-o", "../NewLibs/BB11005.new_batch1000_lr001", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "150", "75" "25", "1", \
                "-gld", "0.01", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                "-e", "1000", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11001_Adam20_SeqDrop25.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]


    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB11005)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "Library_BB11005", \
                "../Test/BB11005.tc_pri_lib", "-o", "../NewLibs/BB11005.new_batch1000_lr001", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "150", "75" "25", "1", \
                "-gld", "0.01", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "5000", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11005_Adam001_B1000.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB12043)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "Library_BB12043_A200-500-150-25-1", \
                "../Test/BB12043.tc_pri_lib", "-o", "../NewLibs/BB12043.new_A200-500-150-25-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "200", "500", "150", "25", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "5000", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB12043_A200-500-150-25-1.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB11005)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "Library_BB11005_A1000-500-150-50-1", \
                "../Test/BB11005.tc_pri_lib", "-o", "../NewLibs/BB11005.new_BB11005_A1000-500-150-50-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "500", "150", "50", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "5000", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11005_BB11005_A1000-500-150-50-1.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]


    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB12043)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "Library_A1000-500-150-50-1", \
                "../Test/BB12043.tc_pri_lib", "-o", "../NewLibs/BB12043.new_A1000-500-150-50-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "500", "150", "50", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB12043_A1000-500-150-50-1.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', 'BB11001_Arch100-25-1_EncCond', \
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "100", "25", "1", \
                "-gld", "0.05", "0.005", "0", \
                "-glt", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", \
                "--dropout", "0.2", "-b", "75", \
                "--training_end_cond", 'byEpochs','-tecv','0.16','-teci', '50', '-e', "1000", \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB11001_Adam100.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]


    # Test generic DNN architecture with Enbending Layer - Big Alignment (BB20039)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "LibraryBB20039_NoSequencesMean_A1000-1500-500-100-1", \
                "../Test/BB20039.tc_pri_lib", "-o", "../NewLibs/BB20039_NoSequencesMean.new_A1000-1500-500-100-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "300", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB20039_NoSequences_A1000-1500-500-100-1_Epochs300.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB12043)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "Library_NoSequencesMean_Filter300_A1000-500-150-50-1", \
                "../Test/BB12043.tc_pri_lib", "-o", "../NewLibs/BB12043_NoSequencesMean_Filter300.new_A1000-500-150-50-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "750", "250", "50", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byEpochs', '-e', "500", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB12043_NoSequencesMean_Filter300_A1000-500-150-50-1_Epochs500.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test generic DNN architecture with Enbending Layer - Medium Alignment (BB12043)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "LibraryBB12043_A1000-1500-500-100-1", \
                "../Test/BB12043.tc_pri_lib", "-o", "../NewLibs/BB12043.new_A1000-1500-500-100-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "300", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB12043_A1000-1500-500-100-1_Epochs300.AligStats.csv", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test Balibase - DNN architecture with Enbending Layer
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "TestSubset2_A1000-1500-500-100-1_LR-001", \
                "--input_dir", "../Test/RV11/", "--output_dir", "../NewLibs/RV11/", "--new_only", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.10', '-teci', '50', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/TestBalibase_A1000_A1000-1500-500-100-1.AligStats.csv", \
                "--training_executions_number", "5", \
                "--n_stats_name", "TestBalibase_A1000-1500-500-100-1", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Test Subset2 - DNN architecture with Enbending Layer
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "TestSubset2_A1000-1500-500-100-1_NoSeqAcc30", \
                "--input_dir", "../Test/Arch_Test/", "--output_dir", "../NewLibs/Arch_Test/", "--new_only" \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                '--sequences_not_include', \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byEpochs', '-e', "100", '-tecv', '0.10', '-teci', '30', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/TestSubset2_A1000-1500-500-100-1_NoSeqAcc30.AligStats.csv", \
                "--training_executions_number", "3", \
                "--n_stats_name", "TestSubset2_A1000-1500-500-100-1_NoSeqAcc30", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

### Test generic DNN architecture with Enbending Layer - Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "LibraryBB11001_A1000-1500-500-100-1", \
                "../Test/BB12043.tc_pri_lib", "-o", "../NewLibs/BB12043.new_A1000-1500-500-100-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.16', '-teci', '50', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB12043-1500-500-100-1_Epochs300.AligStats.csv", \
                "--training_executions_number", "3", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]


    # Test generic DNN architecture with Enbending Layer Filtering low scores -  Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "LibraryBB11001_A1000-1500-500-100-1", \
                "../Test/BB12043.tc_pri_lib", "-o", "../NewLibs/BB12043.new_A1000-1500-500-100-1", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--library_filter_low_scores", "--library_filter_min_score", "50", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.16', '-teci', '50', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB12043-1500-500-100-1_Epochs300.AligStats.csv", \
                "--training_executions_number", "3", \
                "--n_stats_name", "TC_Progress_Embedding", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]


    # Testing Training Parameters - Balibase Subset - DNN architecture with Enbending Layer
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "TestBalibase_A1000-1500-500-100-1_LR-001", \
                "--input_dir", "../Test/RV11/", "--output_dir", "../NewLibs/RV11/", "--new_only", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.16', '-teci', '60', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/TestBalibase_A1000_A1000-1500-500-100-1.AligStats.csv", \
                "--n_stats_name", "TestBalibase_A1000-1500-500-100-1", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]

    # Testing Training Parameters - Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', 'ParameterTesting_TrainingSet_ArchitectureSize', \
                "--input_dir", "../Test/Params_Test/", "--output_dir", "./NewLibs/Params_Test/", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "100", '-tecv', '0.10', '-teci', '10', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/ParametersTesting_TrainingSet_ArchitectureSize.AligStats.csv", \
                "--n_stats_name", "ParameterTesting_TrainingSet_ArchitectureSize", "--n_add_neural_stats", \
                "--training_executions_number", "1", \
                "--n_add_stats", "--library_normalized", "--dataset_normalized", "-dnt", "MaxMin", \
                "--do_testing", "-tn", "ParameterTesting_TrainingSet_EndCodition", "--t_show_stats", "--t_add_stats"
                ]

    # Test generic DNN architecture with Enbending Layer - Small Alignment (BB11001)
    testargs = ["DNN-Toffee_v1.py", '--experiment_name', 'LibraryBB11001_A1000-1500-500-100-1', \
                "../Test/BB11001.tc_pri_lib", "-o", "../NewLibs/BB11001.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                "--training_end_cond", 'byLoss', '-e', "2000", '-tecv', '0.005', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/LibraryBB11001_A1000-1500-500-100-1.AligStats.csv", \
                "--n_stats_name", "LibraryBB11001_A1000-1500-500-100-1", "--n_add_neural_stats", \
                "--training_executions_number", "3", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin", \
                "--random_seed"
                ]

    # --> Testing Training Parameters - Small Alignment (BB11001)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', 'ParameterTesting_TrainingSet_ArchitectureSize', \
                "--input_dir", "../Test/Params_Test/", "--output_dir", "../NewLibs/Params_Test/", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "100", '-tecv', '0.10', '-teci', '10', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", "--n_align_steps", "100", \
                "--n_stats", "--n_stats_file", "./Output/ParametersTesting_TrainingSet_ArchitectureSize.AligStats.csv", \
                "--n_stats_name", "ParameterTesting_TrainingSet_ArchitectureSize", "--n_add_neural_stats", \
                "--training_executions_number", "1", \
                "--n_add_stats", "--library_normalized", "--dataset_normalized", "-dnt", "MaxMin", \
                "--do_testing", "-tn", "ParameterTesting_TrainingSet_EndCodition", "--t_show_stats", "--t_add_stats"
                ]

#--------------------------->
    # --> Testing Architecture Size - Test_Params
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', 'ParameterTesting_TrainingSet_ArchitectureSize', \
                "--input_dir", "../Test/Arch_Test/", "--output_dir", "./NewLibs/Arch_Test/", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                "--training_end_cond", 'byAccuracyThreshold_&_Loss', '-e', "2000", '-tecv', '0.5', '-teci', '100', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", \
                "--n_stats", "--n_stats_file", "ParametersTesting_TrainingSet_ArchitectureSize.AligStats.csv", \
                "--n_stats_name", "ParameterTesting_TrainingSet_ArchitectureSize", "--n_add_neural_stats", \
                "--training_executions_number", "1", \
                "--n_add_stats", "--library_normalized", "--dataset_normalized", "-dnt", "MaxMin", \
                "--do_testing", "-tn", "ParameterTesting_TrainingSet_ArchitectureSize", "--t_show_stats",
                "--t_add_stats", \
                "--random_seed"
                ]
    '''
    testargs = ["DNN-Toffee_v1.py", '--experiment_name', 'BlosumTesting_BB11028', \
                "../Test/BB11028.tc_pri_lib", "-o", "../NewLibs/BB11028.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "100", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "2000", '-tecv', '0.10', '-teci', '40', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BlosumTesting_BB11028.AligStats.csv", \
                "--n_stats_name", "BlosumTesting_BB11028", "--n_add_neural_stats", \
                "--training_executions_number", "1", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin", \
                "--library_filter_low_scores", "--library_filter_min_score", "50", \
                "--shuffle_data"
                ]


    # Testing Training Parameters - Architecture Size (BB11013)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', 'ParameterTesting_BB11013_ArchitectureSize', \
                "../Test/BB11013.tc_pri_lib", "-o", "../NewLibs/BB11013.new_1000_rep_pri_lib", \
                "-a", "generic", "-ai", "6", "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.10', '-teci', '40', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment","--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/ParameterTesting_BB11013_ArchitectureSize.AligStats.csv", \
                "--n_stats_name", "ParameterTesting_BB11013_ArchitectureSize", "--n_add_neural_stats", \
                "--training_executions_number", "3", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin", \
                "--do_testing", "-tn", "TestArchitectureSize_BB11013"
                ]


    # Test generic DNN architecture with Enbending Layer - Big Alignment (BB20039)
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "LibraryBB20039_NoSequencesMean_A2000-2000-1000-1000-500-500-250-100-1_B1000_End40", \
                "../Test/BB20039.tc_pri_lib", "-o", "../NewLibs/BB20039_NoSequencesMean_A2000-2000-1000-1000-500-500-250-100-1_B1000_End40.new", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "2000", "2000", "1000", "1000", "500", "250", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.005", "0.001", "0.001", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                '--sequences_not_include', \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "300", '-tecv', '0.16', '-teci', '40', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/BB20039_NoSequences_A2000-2000-1000-1000-500-500-250-100-1_B1000_End40.AligStats.csv", \
                "--n_stats_name", "BB20039_NoSequences", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]
                

    # Test Balibase - DNN architecture with Enbending Layer
    testargs = ["DNN-TCoffee_v1.py", '--experiment_name', "TestSubset2_A1000-1500-500-100-1_LR-001", \
                "--input_dir", "../Test/Arch_Test/", "--output_dir", "../NewLibs/Arch_Test/", "--new_only", \
                "-a", "generic", "-ai", '6', "-ao", "1", \
                "-el", "--embedding_dims", "10", \
                "-gls", "1000", "1500", "500", "100", "1", \
                "-gld", "0.01", "0.005", "0.005", "0.001", "0", \
                "-glt", "linear", "linear", "linear", "linear", "linear", \
                "-gla", "relu", "relu", "relu", "relu", "relu", \
                "--dropout", "0.005", "-b", "1000", \
                #                "--sequence_dropout", "--sequence_dropout_prob", "0.01", \
                "--training_end_cond", 'byAccuracyThreshold', '-e', "1000", '-tecv', '0.10', '-teci', '40', \
                "--optimizer", "adam", "-dn", "--learning_rate", "0.0001", \
                "--n_alignment", "--n_align_dir", "./Output/Alignments/", \
                "--n_stats", "--n_stats_file", "./Output/TestBalibase_A1000_A1000-1500-500-100-1.AligStats.csv", \
                "--training_executions_number", "1", \
                "--n_stats_name", "TestBalibase_A1000-1500-500-100-1", "--n_add_neural_stats", \
                "--n_add_stats", "-ln", "-dn", "-dnt", "MaxMin"
                ]
    '''

    with patch.object(sys, 'argv', testargs):
        main()
        #assert setup == "/home/fenton/project/setup.py"


if __name__== "__main__":

    if len(sys.argv)>1:
        main()
    else:
        test()


