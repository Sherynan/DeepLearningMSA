#!/usr/bin/env python3
import math

import blosum as bl  # https://pypi.org/project/blosum/
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import biotite.sequence as seq
import biotite.sequence.align as align

from LibraryDeepLearning import *
from Errors import Error

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

'''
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
    TanhShrink = 'tanhshrink'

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


# type = PathType(exists=True, type='dir')
class PathType(object):
    def __init__(self, exists=True, type='file', dash_ok=True):
            exists:
                True: a path that does exist
                False: a path that does not exist, in a valid parent directory
                None: don't care
           type: file, dir, symlink, None, or a function returning True for valid paths
                None: don't care
           dash_ok: whether to allow "-" as stdin/stdout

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
'''



class MatrixDeepLearning(LibraryDeepLearning):
    """
    MatrixDeepLearning Main Class
    """

    # Define default parameters
    Classification = False
    Features = None

    # Initialize Training Dataset
    OrigDataset = []
    TrainingDataset = []
    ValidationDataset = []
    MaxDataset = []
    MinDataset = []
    DiffDataset = []
    #DDatasetInputs = 2
    #DDatasetScore = 2
    #DatasetNormalized = True
    #DNormalizeAroundZero = False
    #DatasetSorted = False
    ExpandDatasetSize = 0
    RandomDataset = False

    # Initialization Blosum Matrix Training
    # Scores = 2
    BlosumVersion = 62
    BlosumMatrix:  bl.BLOSUM = None
    BlosumArray = []
    BlosumKeys = []
    BlosumNpArray = []
    BlosumCategoryResults = []
    LossValues = []

    LearnedMatrix = None
    LearnedMatrixScaled  = None

    DTestSequencesFile = "../Test/BB11001.tfa"

    def __init__(self):
        """ MatrixDeepLearning class constuctor
        """
        self.DDatasetInputs = 2
        self.DDatasetScore = 2
        self.DatasetScore = self.DDatasetScore
        self.DatasetNormalizationType = TDatasetNormalizationType.NormMaxMin
        self.DatasetNormalized = True
        self.DatasetNormalizeInput = True
        self.DatasetNormalizeOutput = True
        self.DNormalizeAroundZero = False
        self.DatasetSorted = False
        self.OutputAlignmentsDirectory = self.DOutputAlignmentsDirectory

    def Initialization(self) -> None:
        """ MatrixDeepLearning class initialization
        :return: none
        """

        self.CheckDNNDevice()

        if aux.is_notebook():
            self.DoAlignment = False

        return


    def InitTrainingData(self):
        """
        Function to initialize training data set (Blosum Matrix)
        :return:
        """
        # Load BlosumVersion original blosum matrix
        self.LoadBlosumMatrix(self.BlosumVersion)
        # Generate original & training Blosum substitution matriz
        self.TrainingDataset = self.OrigDataset = self.GenerateBlosumMatrix()

        if self.EmbeddingLayer:
            # If embedding layer used, does not normalize the input
            self.DatasetNormalizeInput = False
        if self.DatasetNormalized:
            # Normalize training dataset
            self.TrainingDataset = self.NormalizeDataset(self.TrainingDataset)

        self.SetTrainingData(self.TrainingDataset)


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


    def GenerateBlosumMatrix(self) -> np.array:
        """ Generates the blosum matrix for the training
        :return: blosum matrix (np.array)
        """
        if self.RandomDataset:
            self.BlosumArray = self.GenerateRandomBlosumMatrix()  # Blosum matrix with randomize position entries
        elif self.EmbeddingLayer:
            self.BlosumArray = self.GenerateIndexBlosumMatrix()   # Blosum matrix using index instead of residues
        else:
            self.BlosumArray = self.GenerateOriginalBlosumMatrix() # Original Blosum matrix (using residues and original positions)

        # Convert Blosum array matrix to np.array
        self.BlosumNpArray = np.array(self.BlosumArray)

        if self.Classification:
            # if results==classification then convert blosum scores into categories.
            self.BlosumCategoryResults = self.ConverOutputToCategories(self.BlosumNpArray)
            '''
            maxScore = np.max(self.BlosumNpArray[:, 2], axis=0)
            minScore = np.min(self.BlosumNpArray[:, 2], axis=0)
            self.Features = (maxScore-minScore) + 1
            '''

        return self.BlosumNpArray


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


    def GenerateIndexBlosumMatrix(self) -> []:
        """ Function for converting Blosum Matrix into an Array, using residues indexs (0-15) as keys. It removes * and J residues
        :return: blosum matrix (Array)
        """
        blosumArray = []
        keys = self.BlosumMatrix.keys()
        self.BlosumKeys = list(dict(sorted(self.BlosumMatrix.items())).keys())
        for res1, rest in sorted(self.BlosumMatrix.items()):
            if (res1 == 'J'):
                continue;
            if (False and res1 == '*'):
                continue;
            for res2 in sorted(rest):
                try:
                    if (res2 == 'J'):
                        continue;
                    if (True or res2 != '*'):
                        blosumArray.append((self.BlosumKeys.index(res1), self.BlosumKeys.index(res2), self.BlosumMatrix[res1][res2]))

                except KeyError:
                    print("Error")

        #self.BlosumArray = blosumArray
        #self.BlosumNpArray = np.array(blosumArray)

        # Set the Embedding layer size to the number of keys
        self.EmbeddingSize = len(self.BlosumKeys )
        if self.EmbeddingPadding:
            self.EmbendingPaddingIdx = self.BlosumKeys.index('*')

        if (self.ExpandDatasetSize>0):
            blosumArray = self.GenerateExpandedOriginalBlosumMatrix(blosumArray)

        return blosumArray


    def GenerateExpandedOriginalBlosumMatrix(self, blosumArray) -> []:
        """ Function to generate a expanded blosum matrix, replicating entries.
        The replicated residues appear in the same order than in the original.
        :return: the generated blosum matrix (array)
        """
        # Get original blosum matrix
        expandedDataset = blosumArray

        # Expands original blosum matrix in ExpandDatasetSize new replicated entries.
        length = len(blosumArray)
        dest = 0
        for i in range(length, self.ExpandDatasetSize):
            if (dest==length):
                dest = 0
            expandedDataset.append(blosumArray[dest])
            dest+=1

        return expandedDataset


    def GenerateRandomBlosumMatrix(self) -> []:
        """ Function to generate a random blosum matrix performing a random swap of values
        The new created blosum matrix can be expanded if this option is activated.
        :return: the generated blosum matrix array
        """

        # First generate/load original Blosum matrix
        blosumArray = self.GenerateOriginalBlosumMatrix()
        # if activated, we expand the dataset replicating entries
        if (self.ExpandDatasetSize>0):
            # Expand the matrix size in ExpandDatasetSize new entries
            blosumArray = self.GenerateExpandedSubsMatrix(blosumArray)

        # Generate random positions blosum matrix
        length = len(blosumArray)
        for i in range(length):
            #Randoly swap of values
            dest = random.randrange(length)
            aux = blosumArray[i]
            blosumArray[i] = blosumArray[dest]
            blosumArray[dest] = aux

        return blosumArray


    def GenerateExpandedSubsMatrix(self, subsMatrixArray) -> []:
        """ Function to create an expanded version of the substitution matrix
        :param subsMatrixArray: original substitution matrix (Array)
        :return: new expanded substitution matrix (Array)
        """
        expandedDataset = []

        # Generate expanded random substitution matrix
        length = len(subsMatrixArray)
        # Increase dataset size self.ExpandDatasetSize elements replicating the existing ones.
        for i in range(self.ExpandDatasetSize):
            dest = random.randrange(length)
            expandedDataset.append(subsMatrixArray[dest])

        return expandedDataset


    def ConverOutputToCategories(self, matrix) -> np.array:
        """ Converts matrix dataset output from integer value to category using a OneHotEncoder
        :param data: substitution matrix (np.array)
        :return: categorized scores/output array (np.array)
        """
        from sklearn.preprocessing import OneHotEncoder

        #y = np.array(self.BlosumArray)[:, self.DDatasetScore]
        y = matrix[:, self.DDatasetScore]
        print(y[0:10])
        # Use One Hot encoder to encode matrix substitutio scores/output
        enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        ycoded = enc.fit_transform(y.reshape(-1, 1))
        print("Original Output: {0}".format(y[0]))
        print("Encodde Output: {0}".format(ycoded[0]))
        print("Categorias: {0}".format(enc.categories_))
        self.Features = ycoded.shape[1]

        return (ycoded)


    def SetTrainingData(self, data) -> None:
        """
        Sets the training data based if doing a classification model or a memorization.
        :param data: training dataset
        :return: none
        """
        if self.Classification:
            # Create a categorized dataset
            self.DNN_Dataset = self.BlosumCategorizedDataset(self,data)
        else:
            # Create a value dataset
            self.DNN_Dataset = self.BlosumDataset(self,data)

        # Create de data loader for DNN training
        self.DNN_Dataloader = DataLoader(self.DNN_Dataset, batch_size=self.BatchSize, shuffle=self.ShuffleTrainingData)


    class BlosumDataset(Dataset):
        """
        Score based substitution matrix dataset class definition
        """
        # load the dataset
        def __init__(self, mainself, data):
            # load the csv file as a dataframe
            # df = read_csv(path, header=None)
            # store the inputs and outputs
            self.X = data[:, 0:mainself.DDatasetInputs].astype('float32')
            # Use score values as dataset output
            self.y = data[:, mainself.DDatasetScore].astype('float32')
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


    class BlosumCategorizedDataset(Dataset):
        """
        categorized substitution matrix dataset class definition
        """
        # load the dataset
        def __init__(self, mainself):
            # load the csv file as a dataframe
            # df = read_csv(path, header=None)
            # store the inputs and outputs
            self.X = mainself.TrainingDataset[:, 0:mainself.DDatasetInputs].astype('float32')
            # Use score categories as dataset output
            self.y = mainself.BlosumCategoryResults.astype('float32')
            # ensure target has the right shape
            self.y = self.y.reshape((len(self.y), mainself.Features))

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


    def InitDeepNeuronalNetwork(self) -> Error:
        """
        Initialize the Deep Neuronal Network (DNN)
        :return: Error code
        """
        # Call super InitDeepNeuronalNetwork method.
        err = super().InitDeepNeuronalNetwork()
        if err==Error.Ok or err!=Error.ErrUnknownArchitecture:
            return err

        # Create Classificator DNN Architecture
        if self.DNN_Architecture == DnnArchitecture.Classificator:
            self.CreateClassificatorArchitecture()
        else:
            print("Error: Uknown architecture ", self.DNN_Architecture.name)
            return Error.ErrUnknownArchitecture

        print("DNN Architecture:")
        print(self.DNN_Model)
        self.DNN_Architecture_Size = self.CalculateArchitectureSize(self.DNN_Model)
        print("DNN Architecture Size: {:.3f}MB".format(self.DNN_Architecture_Size))
        summary(self.DNN_Model, input_size=(self.BatchSize, 2), dtypes=[torch.long])

        return Error.Ok



    def CreateClassificatorArchitecture(mainself) -> None:
        """
        Create DNN Classificator Architecture
        # https://machinelearningmastery.com/building-a-multiclass-classification-model-in-pytorch/
        :return: None
        """

        Layers = nn.ModuleList()
        Activations = nn.ModuleList()

        # model definition
        class Classificator(Module):

            # define model elements
            def __init__(self):
                super().__init__()
                '''
                n_inputs = mainself.DDatasetInputs
                n_outputs = mainself.Features
                layer1_in = mainself.Layers_Size[0]
                layer2_in = mainself.Layers_Size[1]
                #layer3_in = n_outputs
                self.hidden1 = Linear(n_inputs, layer1_in)
                self.act1 = ReLU()
                # second hidden layer
                self.hidden2 = Linear(layer1_in, layer2_in)
                self.act2 = ReLU()
                # ouput hidden layer and output
                self.output = Linear(layer2_in, n_outputs)
                '''

                layers: List[nn.Module] = []
                for l in range(len(mainself.Layers_Size)):
                    if True or mainself.Debug: print('Create Layer', l, 'de', len(mainself.Layers_Size), ':',
                                                     mainself.Layers_Dropout[l], mainself.Layers_Size[l],
                                                     mainself.Layers_Types[l], mainself.Layers_Activation[l])

                    # Dropout
                    if mainself.Layers_Dropout[l]>0:
                        layers.append(nn.Dropout(float(mainself.Layers_Dropout[l])))
                    # Layer
                    layer_inputs = mainself.DDatasetInputs if l==0 else int(mainself.Layers_Size[l-1])
                    layer_outputs = mainself.Features if l==len(mainself.Layers_Size) else int(mainself.Layers_Size[l])
                    if True or mainself.Debug: print('Layer Type:', mainself.Layers_Types[l])
                    if (mainself.Layers_Types[l]==DnnLayerType.Linear):
                        ly = nn.Linear(layer_inputs, layer_outputs)
                        #nn.init.kaiming_uniform_(ly.weight, nonlinearity="relu")
                        nn.init.xavier_uniform_(ly.weight, gain=nn.init.calculate_gain('relu'))
                        Layers.append(ly)
                    elif (mainself.Layers_Types[l] == DnnLayerType.Bilinear):
                        Layers.append(Bilinear(layer_inputs, layer_outputs))
                    else: print("Error: Uknown layer", l, " type", mainself.Layers_Types[l])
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
                        elif (mainself.Layers_Activation[l] == DnnLayerActivation.TanhShrink):
                            Activations.append(Tanhshrink())
                        else: print("Error: Uknown activation layer ", l, " type", mainself.Layers_Activation[l])

                    layers.append(Activations[l])

                self.layers: nn.Module = nn.Sequential(*layers)


            '''
            # forward propagate input
            def forward(self, X):
                # input to first hidden layer
                X = self.hidden1(X)
                X = self.act1(X)
                # second hidden layer
                X = self.hidden2(X)
                X = self.act2(X)
                # output
                X = self.output(X)
                return X
            '''

            # forward propagate input
            def forward(self, X):
#                return self.layers(X)
                for l in range(len(Layers)):
                    X = Layers[l](X)
                    if l<len(Layers):
                        X = Activations[l](X)
                return X

        mainself.DNN_Model = Classificator().to(mainself.DNN_Device)
        mainself.DNN_Criterion = nn.CrossEntropyLoss()
        mainself.OptimizerType = DnnOptimizer.SGD
        mainself.InitOptimizer()


    def printArchTensors(self) -> None:
        """ Print tensor for all architecture layers
        :return: None
        """
        for l in range(0, len(self.DNN_Model.layers)-1,2):
            #print("Layer {0} weigths: {1}".format(l+1, self.DNN_Model.layers[l].weigth))
            print(f'Layer {l+1} weigths: {self.DNN_Model.layers[l].weight}')


    def TrainNeuronalNetwork(self) -> None:
        """
        Method for training neuronal network:
        :return:
        """

        if self.Debug: print('\nTraining Neuronal Network:')
        startTrainingTime = time.time()
        progress_bar = tqdm(total=self.Epochs, mininterval=10, desc="Processing")
        X_size = self.TrainingDataset.shape[0]
        self.DNN_Model.train()      # Activate training mode
        nn.Dropout(self.NeuralNetworkDropProbability)   # Set inputs dropout probability

        # Do training for N epochs
        for self.CurrentEpoch in range(1,self.Epochs+1):
            batch = 1
            totalLoss = 0
            totalAcc = 0
            mean_error = 0
            progress_bar.set_description(f"\nEpoch [{self.CurrentEpoch}/{self.Epochs}]")
            # Get data batch from DNN dataloader
            for data, result in self.DNN_Dataloader:
                # ===================forward=====================
                # Train batch and obtain error, loss and accuracy
                ( error, loss, acc) = self.TrainBatch(batch, data, result, "Before Training")
                totalLoss += loss * len(data)
                totalAcc += acc  * len(data)
                mean_error += error  * len(data)
                '''
                output = self.DNN_Model(data.float())
                self.Loss = self.DNN_Criterion(output.float(), result.float())
                self.LossValues.append(self.Loss.item())
                totalLoss += self.Loss.item()
                acc = (torch.argmax(output, 1) == torch.argmax(result, 1)).float().sum()
                totalAcc += acc
                if False and self.Debug and batch==1:
                    torch.set_printoptions(threshold=10_000)
                    torch.set_printoptions(linewidth=self.BatchSize)
                    print(f'Input {batch}: \t {data[:2]}')
                    print(f'Output {batch}: \t {output[:2]}')
                    print(f'Result {batch}: \t {result[:2]}')
                    print(f'Lost {batch}: \t {self.Loss.item()}')
                    print(f'Acc {batch}: \t {(torch.argmax(output[:10], 1) == torch.argmax(result[:10], 1))}')
                if self.DNN_Required_Hardware != "cpu":
                    mean_error = math.sqrt(mean_squared_error(output.cpu().detach().numpy(), result.cpu().detach().numpy()))
                else:
                    mean_error = math.sqrt(mean_squared_error(output.detach().numpy(), result.detach().numpy()))
                i = 0
                if (int((self.CurrentEpoch)%50) == 0 or self.CurrentEpoch==self.Epochs):
                    for d,o,r in zip(data.detach().numpy(),output.cpu().detach().numpy(),result.cpu().detach().numpy()):
                        df = [ '%.3f' % elem for elem in d ]
                        if True or self.Debug: print("{0}:{1}{2}-> Data:{3} Out:{4:.3f} Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(self.CurrentEpoch,batch,i,df,o[0],r[0],float(r[0]-o[0]),self.Loss.item(),mean_error))
                        i += 1
                '''
                # ===================backward====================
                # Reconfigure the network weigths
                self.DNN_Optimizer.zero_grad()
                self.Loss.backward()
                self.DNN_Optimizer.step()
                #(auxerror, auxloss, auxacc) = self.TrainBatch(batch, data, result, "After Training")
                batch += 1
            # ===================log========================
            endTrainingTime = time.time()
            slapsedTrainingTime = endTrainingTime - startTrainingTime
            loss = totalLoss / X_size
            acc = totalAcc / X_size
            error = mean_error / X_size
            #print(f'[{slapsedTrainingTime:.3f}] Epoch [{self.CurrentEpoch}/{self.Epochs}], Loss:{loss*100:.3f}%, Error:{error*100:.3f}%, Accuracy:{acc*100:.3f}%', end='\n')
            '''
            X_test = torch.tensor(self.TrainingDataset[:, 0:self.DDatasetInputs].astype('float32'), dtype=torch.float32)
            y_test = torch.tensor(self.BlosumCategoryResults.astype('float32'), dtype=torch.float32)
            y_pred = self.DNN_Model(X_test.float())
            '''
            #total_loss, total_error = self.CalculateError()
            # Update the progress bar
            progress_bar.update(1)
            progress_bar.set_postfix(
                loss=float(loss*100),
                sqrt_error=float(error * 100),
                #total_loss=float(total_loss * 100),
                #total_error=float(total_error * 100)
                #acc=float(acc * 100)
            )
            #print(f"Epoch {self.CurrentEpoch} validation: Cross-entropy={float(ce)}, Accuracy={float(acc)}")

        endTrainingTime = time.time()
        self.TrainingTime = endTrainingTime - startTrainingTime
        #print("Output: "+auxoutput.cpu().detach().numpy())
        #print("Result: "+auxresult.cpu().detach().numpy())
        print(f'[{self.TrainingTime:.3f}] Epoch [{self.CurrentEpoch}/{self.Epochs}], error:{error * 100:.4f}, loss:{loss * 100:.4f}',end='\n')


    def TrainBatch(self, batch, data, result, title) -> (float, float, float):
        """
        Train a batch of data for the current neuronal networ.
        :param batch: batch number (int)
        :param data: input data for the batch (tensor array)
        :param result: output/result data for the batch (tensor array)
        :param title: Training Title (string)
        :return: {mean_error, loss, acc} triplet with the mean error, loss and accuracy  for this batch
        """

        # Training the model based on the output layer type
        if self.EmbeddingLayer:
            output = self.DNN_Model(data.int())
        else:
            output = self.DNN_Model(data.float())
        # Calculate batch loss/error
        self.Loss = self.DNN_Criterion(output.float(), result.float()) # Calculate batch loss
        self.LossValues.append(self.Loss.item())
        loss = self.Loss.item()
        acc = 0
        #acc = (torch.argmax(output, 1) == torch.argmax(result, 1)).float().sum()
        #totalAcc += acc
        if False or self.Debug and batch == 1:
            torch.set_printoptions(threshold=10_000)
            torch.set_printoptions(linewidth=self.BatchSize)
            print(title)
            print(f'Input {batch}: \t {data[:2]}')
            print(f'Output {batch}: \t {output[:2]}')
            print(f'Result {batch}: \t {result[:2]}')
            print(f'Lost {batch}: \t {self.Loss.item()}')
            self.printArchTensors()
            #print(f'Acc {batch}: \t {(torch.argmax(output[:10], 1) == torch.argmax(result[:10], 1))}')

        # Calculate mean squared error.
        if self.DNN_Required_Hardware != "cpu":
            mean_error = math.sqrt(mean_squared_error(output.cpu().detach().numpy(), result.cpu().detach().numpy()))
        else:
            mean_error = math.sqrt(mean_squared_error(output.detach().numpy(), result.detach().numpy()))

        # Show training results for debugging
        i = 0
        if (int((self.CurrentEpoch) % 50) == 0 or self.CurrentEpoch == self.Epochs):
            for d, o, r in zip(data.detach().numpy(), output.cpu().detach().numpy(), result.cpu().detach().numpy()):
                df = ['%.3f' % elem for elem in d]
                if self.Debug: print(
                    "{0}:{1}{2}-> Data:{3} Out:{4:.3f} Res:{5:.3f} = Error:{6:.3f} ({7:.3f}-{8:.3f})".format(
                        self.CurrentEpoch, batch, i, df, o[0], r[0], float(r[0] - o[0]), self.Loss.item(), mean_error))
                i += 1

        return mean_error, loss, acc


    def EvalutateDataset(self) -> (np.array, bl.BLOSUM, bl.BLOSUM):
        '''

        :return: array with the learned results (Score) as array, the learned Blosum Matrix as bl.BLOSUM and the learned Blosum Matrix scaled as bl.BLOSUM
        '''
        if self.Debug: print('EvalutateDataset ()')

        results = np.empty((0, 3))
        dnnMatrix = bl.BLOSUM(self.BlosumVersion)
        dnnMatrixScaled = bl.BLOSUM(self.BlosumVersion)
        # Reset dnnMatrix
        for res1, rest in dnnMatrix.items():
            for res2 in rest:
                try:
                    # indexedArray[list_keys.index(res1)][list_keys.index(res2)] = DnnMatrix.BlosumMatrix[res1][res2]
                    dnnMatrix[res1][res2] = 0
                    dnnMatrixScaled[res1][res2] = 0
                except KeyError:
                    print("Error")
        nn.Dropout(0)
        if self.Debug: print(self.DNN_Model)
        with torch.no_grad():
            self.DNN_Model.eval()
            for data, result in self.DNN_Dataloader:
                input = data
                if self.EmbeddingLayer:
                    res = self.DNN_Model(data.int())
                else:
                    res = self.DNN_Model(data.float())
                if self.DNN_Required_Hardware != "cpu":
                    input = input.to(self.DNN_Device)
                    res = res.to(self.DNN_Device)
                self.Loss = self.DNN_Criterion(res.float(), result.float())
                if self.DNN_Required_Hardware != "cpu":
                    new =  torch.cat((input, res), dim=1)
                    results = np.append(results, new.cpu().numpy(), axis=0)
                    #results = np.concatenate((input.cpu().numpy(),res.cpu().numpy()), axis=0)
                    #results = np.append(results, torch.cat((input.cpu(), res.cpu()), dim=1), axis=0)
                else:
                    results = np.append(results, torch.cat((input, res), dim=1), axis=0)

                # Create Blosum Matrix
                resBlosum = torch.cat((input, res), dim=1)
                resBlosum_des = self.DenormalizeDataset(resBlosum.cpu().numpy())
                for entry in resBlosum_des:
                    dnnMatrix[self.BlosumKeys[int(entry[0])]][self.BlosumKeys[int(entry[1])]] = round(entry[2],1)

        if True and self.DCalculateScaledResults:
            results_scaled = np.array(results)
            results_scaled_des = self.DenormalizeDataset(results_scaled)
            resBlosumScaled = self.ScaleOutput(results_scaled_des)
            for entry in resBlosumScaled:
                dnnMatrixScaled[self.BlosumKeys[int(entry[0])]][self.BlosumKeys[int(entry[1])]] = round(entry[2],1)

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        nn.Dropout(self.NeuralNetworkDropProbability)

        return results[:,self.DDatasetScore], dnnMatrix, dnnMatrixScaled


    def CalculateError(self) -> (float, float):
        if self.Debug: print('CalculateError ()')

        trained_results = np.empty((0, 1))
        original_results = np.empty((0, 1))
        loss = 0
        nn.Dropout(0)
        if self.Debug: print(self.DNN_Model)
        with torch.no_grad():
            self.DNN_Model.eval()
            for data, result in self.DNN_Dataloader:
                input = data
                if self.EmbeddingLayer:
                    res = self.DNN_Model(data.int())
                else:
                    res = self.DNN_Model(data.float())
                if self.DNN_Required_Hardware != "cpu":
                    input = input.to(self.DNN_Device)
                    res = res.to(self.DNN_Device)
                    result = result.to(self.DNN_Device)
                loss += self.DNN_Criterion(res.float(), result.float())*len(data)
                trained_results = np.append(trained_results, res.numpy(), axis=0)
                original_results = np.append(original_results, result.numpy(), axis=0)
                '''
                if self.DNN_Required_Hardware != "cpu":
                    results = np.concatenate(input.cpu().numpy(),res.cpu().numpy(), axis=0)
                else:
                    results = np.append(results, res.numpy(), axis=0)
                '''

        # Enable training model.
        torch.enable_grad()
        self.DNN_Model.train()
        nn.Dropout(self.NeuralNetworkDropProbability)

        n_samples = len( self.DNN_Dataloader.dataset)
        mean_loss = loss/n_samples
        mean_error = mean_squared_error(trained_results, original_results)

        return(mean_loss, mean_error)


    def CompareSubstitutionMatrices(self) -> (float, float, float, float):
        samples_list =  [ ('A', 'A'), ('B', 'B'), ('C', 'C'), ('D', 'D'), ('E', 'E'), ('F', 'F'),
                          ('A', '*'), ('A', 'B'), ('A', 'C'), ('A', 'D'), ('A', 'E'), ('A', 'F'),
                          ('B', '*'), ('B', 'B'), ('B', 'C'), ('B', 'D'), ('B', 'E'), ('B', 'F'),
                          ('Y', '*'), ('Y', 'B'), ('Y', 'C'), ('Y', 'D'), ('Y', 'E'), ('Y', 'F'),
                          ('Z', '*'), ('Z', 'B'), ('Z', 'C'), ('Z', 'D'), ('Z', 'E'), ('Z', 'F'),
                          ('X', '*'), ('X', 'B'), ('X', 'C'), ('X', 'D'), ('X', 'E'), ('X', 'F'),
                          ('W', 'W'), ('*', '*'), ('H', 'H')
                        ]
        n = 0
        error = total_error = error_scaled = total_error_scaled = 0
        squared_error = total_squared_error = squared_error_scaled = total_squared_error_scaled = 0
        print(self.BlosumMatrix.items())
        print(self.BlosumMatrix.keys())
        print(self.BlosumKeys)
        for res1,res2 in samples_list:
            n+=1
            # Learned Matrix error
            error = self.BlosumMatrix[res1][res2] - self.LearnedMatrix[res1][res2]
            total_error += error
            squared_error = pow(self.BlosumMatrix[res1][res2] - self.LearnedMatrix[res1][res2],2)
            total_squared_error += squared_error
            # Scaled error
            error_scaled = self.BlosumMatrix[res1][res2] - self.LearnedMatrixScaled[res1][res2]
            total_error_scaled += error_scaled
            squared_error_scaled = pow(self.BlosumMatrix[res1][res2] - self.LearnedMatrixScaled[res1][res2],2)
            total_squared_error_scaled += squared_error_scaled
            print(f'{n:2d}. Blosum[{res1}][{res2}] = {self.BlosumMatrix[res1][res2]:4.1f}', end='')
            print(f' & {self.LearnedMatrix[res1][res2]:4.1f}  & {self.LearnedMatrixScaled[res1][res2]:4.1f} \t=> Error={error:6.3f} \tSquared error={squared_error:6.3f} \tMean squared error={total_squared_error/n:6.3f}')
            print(f'\t=> Error_scaled ={error_scaled:6.3f} \tSquared error_scaled={squared_error_scaled:6.3f} \tMean squared error_scaled={total_squared_error_scaled / n:6.3f}')

        total_squared_error = math.sqrt(total_squared_error)
        total_squared_error_scaled = math.sqrt(total_squared_error_scaled)
        print(f'## MEAN Error        = {total_error/n:6.3f} \tMEAN Squared error        = {total_squared_error/n:6.3f} ##')
        print(f'## MEAN Error Scaled = {total_error_scaled / n:6.3f} \tMEAN Squared error Scaled = {total_squared_error_scaled / n:6.3f} ##')
        return total_error/n, total_squared_error/n, total_error_scaled/n, total_squared_error_scaled/n


    def AnalizeResults(self, results) -> (float,float):

        results_orig = np.vstack(self.BlosumArray)[:,self.DDatasetScore]
        np.set_printoptions(formatter={'float': '{:0.4f}'.format})
        if True or self.Debug: print('Original Results:', results_orig[0:10])
        if True or self.Debug: print('Obtained Results:',format(results[0:10]))

        # Desnormalize results
        if self.DatasetNormalized:
            results_norm = np.array(results)
            results_norm = self.DenormalizeResults(results_norm)
            if True or self.Debug: print('Normalized Results:', format(results_norm[0:10]))
        else:
            results_norm = results

        # Scaled results
        if self.DCalculateScaledResults:
            results_scaled = np.array(results_norm)
            results_scaled = self.ScaleResults(results_scaled)
            if True or self.Debug: print('Scaled Results:',  format(results_scaled[0:10]))

        # Calculate error
        mean_error = mean_absolute_error(results_orig, results_norm)
        mean_error_squared = math.sqrt(mean_squared_error(results_orig, results_norm))
        results_error = results_orig - results_norm.ravel()
        results_error_squared = results_error * results_error
        if True or self.Debug: print("Mean Error (Normalized: ", self.DatasetNormalized,"): ",  format(mean_error))
        if True or self.Debug: print("\t Mean Squared Error (Normalized: ", self.DatasetNormalized, "): ", format(mean_error_squared))
        if True or self.Debug: print("\t Results Error (Normalized: ", self.DatasetNormalized, "): ",  format(results_error[0:10]))
        if True or self.Debug: print("\t Results Squared Error (Normalized: ", self.DatasetNormalized, "): ",  format(results_error_squared[0:10]))
        #if msg or self.Debug: print(f'loss:{self.Loss.item():.4f}')

        mean_error_scaled = mean_error_squared_scaled = 0
        if self.DCalculateScaledResults:
            mean_error_scaled = mean_absolute_error(results_orig, results_scaled)
            mean_error_squared_scaled = math.sqrt(mean_squared_error(results_orig, results_scaled))
            #results_error_scaled = mean_squared_error(results_orig, results_scaled, multioutput='raw_values')
            #results_error_scaled_squared = mean_squared_error(results_orig, results_scaled, multioutput='raw_values', squared=True)
            results_error_scaled = results_orig - results_scaled.ravel()
            results_error_scaled_squared = results_error_scaled * results_error_scaled
            if True or self.Debug: print("Mean Error Scaled (Normalized: ", self.DatasetNormalized, "): ", format(mean_error_scaled))
            if True or self.Debug: print("\t Error Scaled (Normalized: ", self.DatasetNormalized , "): ",
                                         format(results_error_scaled[0:10]))
            if True or self.Debug: print("\t Squared Error Scaled (Normalized: ", self.DatasetNormalized , "): ",
                                         format(results_error_scaled_squared[0:10]))

        if True or self.Debug: print("Mean Error (Normalized: {}): {:.3f}".format(self.DatasetNormalized, mean_error))
        if self.DCalculateScaledResults:
            if True or self.Debug: print("Mean Error SCALED (Normalized: {}): {:.3f}".format(self.DatasetNormalized, mean_error_scaled))

        # Show Lost
        #self.ShowLostGraph()

        return mean_error, mean_error_squared, mean_error_scaled, mean_error_squared_scaled

        for e in range(0, 10):
            if True or self.Debug: print(e, "->", dataset_orig[e, 2], '\tLearn:', res_norm[e], '\tError:',
                                        res_norm[e] - dataset_orig[e, 2], '({:.2%})'.format(
                    float(res_norm[e] - dataset_orig[e, 2]) / float(dataset_orig[e, 2])))

        # resLibrary = [(l1[0], l1[1], l1[2], l1[3], l1[4], l1[5], round(l2[0])) for l1, l2 in zip(library_orig, results)]


    def TestLibrary(self, blosumMatrix: bl.BLOSUM) -> float:
        blosumDict = {}
        list_keys = []
        for res1, rest in blosumMatrix.items():
            if res1 == 'J':
                continue;
            list_keys.append(res1)
            for res2 in rest:
                try:
                    # indexedArray[list_keys.index(res1)][list_keys.index(res2)] = DnnMatrix.BlosumMatrix[res1][res2]
                    if res2 == 'J':
                        continue;
                    blosumDict[(res1, res2)] = blosumMatrix[res1][res2]

                except KeyError:
                    print("Error")

        print(blosumDict)
        print(list_keys)
        #alph_keys = seq.Alphabet(list_keys)
        matrix = align.SubstitutionMatrix.std_protein_matrix()
        bio_matrix = align.SubstitutionMatrix(matrix.get_alphabet1(), matrix.get_alphabet2(), blosumDict)
        print(bio_matrix)

        if self.DoAlignment:
            self.DoMatrixAligment(bio_matrix)

        return 0


    def DoMatrixAligment(self, bioMatrix, seqFile=DTestSequencesFile) -> float:

        import biotite.sequence.io.fasta as fasta

        # Read fasta sequences file.
        fasta_file = fasta.FastaFile.read(seqFile)
        sequences = [seq.ProteinSequence(seq_str) for seq_str in fasta_file.values()]

        aligment = align.align_multiple(sequences, bioMatrix)
        print(aligment)

        seq_identity = 0
        #seq_identity = align.get_sequence_identity(aligment)
        #seq_pairwise_identity = align.get_pairwise_sequence_identity(aligment)
        score = align.score(aligment, bioMatrix)

        print("Alignment Scores -> Identity: {} Score: {}".format(seq_identity, score))


    def ShowLostGraph(self) -> None:
        step = np.linspace(0, self.Epochs, 10500)

        fig, ax = plt.subplots(figsize=(8, 5))
        plt.plot(step, np.array(self.LossValues))
        plt.title("Step-wise Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.show()


    def Training(self) -> float:
        error = 0

        # Init Training Dataset
        self.InitTrainingData()


        # Training
        self.InitDeepNeuronalNetwork()
        print(self.DNN_Model)
        try:
            self.TrainNeuronalNetwork()
        except KeyboardInterrupt:
            print("Entrenamiento interrumpido manualmente.")
        except Exception as e:
            print(f"Error durante el entrenamiento: {e}")
        finally:
            print("Cierre limpio del proceso.")

        dnn_results, self.LearnedMatrix, self.LearnedMatrixScaled = self.EvalutateDataset()

        self.TrainMeanError, self.TrainMeanErrorSquared, self.TrainMeanScaledError, self.TrainMeanScaledErrorSquared = self.AnalizeResults(dnn_results)

        mean_error, mean_error_squared, mean_error_scaled, mean_error_squared_scaled = self.CompareSubstitutionMatrices()

# To-Do
#        original_acurracy = self.TestLibrary(self.BlosumMatrix)
#        trained_acurracy = self.TestLibrary(selfLearnedMatrix)

        return (error)

        '''
        error, NewLibrary = self.EvalutateLibrary(self.Training_Library, self.Library, True, self.DatasetNormalized, True)
        if True or self.Debug: print("Mean error (Normalized library):",error)
        
        self.SaveMatrix(dnn_library_filename, NewLibrary)

        # Calculate DNN Alignment
        if self.DoAlignment:
            sequence_filename = os.path.splitext(library_filename)[0] + self.DSequencesExtension
            self.DNN_TC_Score = self.DNN_TCoffee_Alignment(sequence_filename, dnn_library_filename)
            print(f'DNN Alignment score: {self.DNN_TC_Score}/{self.TCoffee_TCS_score} with {self.Epochs} self.Epochs (loss:{self.Loss.item():.4f}). ', end='\n')

        return(error)
        '''

 #       return(0)


    # Processing  arguments
    def init_argparse(self) -> argparse.ArgumentParser:

        parser = super().init_argparse()
        parser.add_argument("-c", "--classification",
            dest='Classification',
            action='store_true',
            default=self.Classification,
            help='Enable classification DNN problem'
        )
        parser.add_argument('-dr', '--dataset_random',
            dest='RandomDataset',
            action='store_true',
            default=self.RandomDataset,
            help='Sort Dataset'
        )
        parser.add_argument('-des', '--dataset_expanded_size',
            dest='ExpandDatasetSize',
            type=int,
            default=0,
            help='Expand Dataset of the defined size (0 = not expand)'
        )

        classificator_arch_group = parser.add_argument_group(title='Classificator Architecture', description='Define the Classificator neuronal network architecture')
        classificator_arch_group.add_argument('-cls', '--classificator_layers_size',
            dest='Layers_Size',
            nargs='+',
            type=int,
            help='Classificator Architecture layers size'
        )
        classificator_arch_group.add_argument('-clt', '--classificator_layers_types',
                                              dest='Layers_Types',
                                              nargs='+',
                                              type=DnnLayerType,
                                              choices=list(DnnLayerType),
                                              help='Generic Architecture layers types'
                                              )
        classificator_arch_group.add_argument('-cld', '--classificator_layers_dropout',
            dest='Layers_Dropout',
            nargs='+',
            type=float,
            help='Generic Architecture layers dropout probability'
        )
        classificator_arch_group.add_argument('-cla', '--classificator_layers_activation',
                                              dest='Layers_Activation',
                                              nargs='+',
                                              type=DnnLayerActivation,
                                              choices=list(DnnLayerActivation),
                                              help='Generic Architecture layers activation'
                                              )

        '''
        parser = argparse.ArgumentParser(
            description="Train Deep neuronal network to calculat Blosum Matrix."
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
        parser.add_argument("-r", "--random_seed",
            dest='Random',
            action='store_true',
            default=self.Random,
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
        
        Arch_Group = parser.add_argument_group(title='DNN Architecture', description='Define the neuronal network architecture')
        arch_group.add_argument('-a', '--architecture',
            dest = 'DNN_Architecture',
            choices = ['autoencoder', 'mlp', 'generic'],
            default = 'mlp',
            help = 'DNN Architecture'
        )
        arch_group.add_argument('-ai', '--arch_inputs',
            dest='Inputs',
            type = int,
            default = self.Inputs,
            help='Architecture Inputs'
        )
        arch_group.add_argument('-ao', '--arch_outputs',
            dest='Outputs',
            type = int,
            default = self.Outputs,
            help='Architecture outputs'
        )
        autoencoder_arch_group = arch_group.add_argument_group(title='AutoEncoder Architecture', description='Define the MLP neuronal network architecture')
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
            help='AotoEncoder input data replicated columns'
        )
        mlp_arch_group = arch_group.add_argument_group(title='MLP Architecture', description='Define the MLP neuronal network architecture')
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
        generic_arch_group = arch_group.add_argument_group(title='Generic Architecture', description='Define the Generic neuronal network architecture')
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

        parser.add_argument('-dn', '--dataset_normalized',
            dest='DatasetNormalized',
            action='store_true',
            default=False,
            help='Use normalized dataset'
        )
        parser.add_argument('-ds', '--dataset_sorted',
            dest='DatasetSorted',
            action='store_true',
            default=False,
            help='Sort Dataset'
        )
        parser.add_argument('-dr', '--dataset_random',
            dest='RandomDataset',
            action='store_true',
            default=self.RandomDataset,
            help='Sort Dataset'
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
        training_group.add_argument('-e', '--Epochs',
            dest = 'Epochs',
            type=int,
            default = self.DEpochs,
            help = 'DNN Architecture'
        )
        training_group.add_argument('-lr', '--learning_rate',
            dest = 'LearningRate',
            type=float,
            default = self.LearningRate,
            help = 'DNN Architecture'
        )
        training_group.add_argument('-to', '--optimizer',
            dest = 'OptimizerType',
            choices = ['sgd', 'adam'],
            default = 'sgd',
            help = 'DNN Architecture'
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
            type = PathType(exists=True, type='dir'),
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
            type=argparse.FileType('w'),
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
        '''

        return parser


    def setArguments(self, args) -> None:

        super().setArguments(args)

        if (args.Classification):
            print('Classification: ', args.Classification)
            self.Classification = args.Classification

        if (args.RandomDataset):
            print('RandomDataset: ', args.RandomDataset)
            self.RandomDataset = args.RandomDataset

        if (args.DNN_Architecture):
            if (args.DNN_Architecture == 'classificator'):
                self.DNN_Architecture = DnnArchitecture.Classificator

            if (args.Layers_Size):
                print('Layers_Size: ', args.Layers_Size)
                self.Layers_Size = args.Layers_Size

            if (args.Layers_Types):
                print('Layers_Types: ', args.Layers_Types)
                self.Layers_Types = args.Layers_Types

            if (args.Layers_Dropout):
                print('Layers_Dropout: ', args.Layers_Dropout)
                self.Layers_Dropout = args.Layers_Dropout

            if (args.Layers_Activation):
                print('Layers_Activation: ', args.Layers_Activation)
                self.Layers_Activation = args.Layers_Activation

        if (args.ExpandDatasetSize):
            print('ExpandDatasetSize: ', args.ExpandDatasetSize)
            self.ExpandDatasetSize = args.ExpandDatasetSize

        if (args.RandomDataset):
            print('RandomDataset: ', args.RandomDataset)
            self.RandomDataset = args.RandomDataset

        self.InputArgs = args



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
        self.initTestTraining()

        # Testing Original Parameters
        original_stats = self.DoTest("Original")
        self.AddTestStats(original_stats, "Original")

        # Testing Neural Network Epochs
        if self.DDoTesting["Epochs"]:
            original_epochs = self.Epochs
            for epochs in range(self.DFirstEpochRange, self.DLastEpochRange+1, self.DStepEpochRange):
                #dropprobability = float(dropprobability)
                if epochs != original_epochs:
                    self.Epochs = epochs
                    epochs_stats = self.DoTest("Epochs_"+str(epochs))
                    self.AddTestStats(epochs_stats, "Epochs_"+str(epochs))
                else:
                    self.AddTestStats(original_stats, "Epochs_Orig_"+str(epochs))
            self.Epochs = original_epochs

        # Testing Shuffle TrainingData
        if self.DDoTesting["Suffle"]:
            original_suffletrainingdata = self.ShuffleTrainingData
            for suffle in [False, True]:
                if (suffle!=original_suffletrainingdata):
                    self.ShuffleTrainingData = suffle
                    suffle_stats = self.DoTest("ShuffleTrainingData_"+str(self.ShuffleTrainingData))
                    self.AddTestStats(suffle_stats, "ShuffleTrainingData_"+str(self.ShuffleTrainingData))
                else:
                    self.AddTestStats(original_stats, "ShuffleTrainingData_Orig_"+str(self.ShuffleTrainingData))
            self.ShuffleTrainingData = original_suffletrainingdata

        # Testing Batch size
        if self.DDoTesting["BatchSize"]:
            original_batchsize = self.BatchSize
            #for batchsize in range(int(self.BatchSize / 2), self.BatchSize * 2, int(self.BatchSize / 2)):
            for batchsize in self.DBatchSizeRange:
                if (batchsize != original_batchsize):
                    print(bcolors.MAGENTA + f'(( Testing Parameters: Batch size = {batchsize} )).' + bcolors.ENDC,end='\n')
                    self.BatchSize = batchsize
                    batch_stats = self.DoTest("BatchSize_"+str(batchsize))
                    self.AddTestStats(batch_stats, "BatchSize_"+str(batchsize))
                else:
                    self.AddTestStats(original_stats, "BatchSize_Orig_"+str(batchsize))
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
                if (dropprobability != original_dropprobability):
                    if dropprobability<1.0:
                        self.NeuralNetworkDropProbability = dropprobability
                        dropprobability_stats = self.DoTest("DropProbability_"+"{:.4f}".format(dropprobability))
                        self.AddTestStats(dropprobability_stats, "DropProbability_"+"{:.4f}".format(dropprobability))
                else:
                    self.AddTestStats(original_stats, "DropProbability_Orig_"+"{:.4f}".format(original_dropprobability))
            self.NeuralNetworkDropProbability = original_dropprobability


        # Testing Neural Network LearningRate
        if self.DDoTesting["LearningRate"]:
            original_learningrate = self.LearningRate
            for learningrate in self.DLearningRateRange:
                #dropprobability = float(dropprobability)
                if learningrate != original_learningrate:
                    if learningrate<1.0:
                        self.LearningRate = learningrate
                        learningrate_stats = self.DoTest("LearningRate_"+"{:.4f}".format(learningrate))
                        self.AddTestStats(learningrate_stats, "LearningRate_"+"{:.4f}".format(learningrate))
                else:
                    self.AddTestStats(original_stats, "LearningRate_Orig_"+"{:.4f}".format(learningrate))
            self.LearningRate = original_learningrate

        # Testing Neural Network Optimizer
        if self.DDoTesting["Optimizer"]:
            original_optimizer = self.OptimizerType
            for optimizertype in self.DOptimizerTypeRange:
                if optimizertype != original_optimizer:
                    self.OptimizerType = optimizertype
                    optimizer_stats = self.DoTest("OptimizerType_" + optimizertype.name)
                    self.AddTestStats(optimizer_stats, "OptimizerType_" + optimizertype.name)
                else:
                    self.AddTestStats(original_stats, "OptimizerType_Orig_" + optimizertype.name)
            self.OptimizerType = original_optimizer

        # Testing Neural Network Layers Types
        if self.DDoTesting["LayerType"]:
            original_layertype = self.Layers_Types[0]
            for layertype in self.DLayerTypeRange:
                if layertype != original_layertype:
                    self.Layers_Types = [layertype]*len(self.Layers_Types)
                    optimizer_stats = self.DoTest("LayerType_" + layertype.name)
                    self.AddTestStats(optimizer_stats, "LayerType_" + layertype.name)
                else:
                    self.AddTestStats(original_stats, "LayerType_Orig_" + layertype.name)
            self.Layers_Types = [original_layertype]*len(self.Layers_Types)


        # Testing Neural Network Layers Activation Types
        if self.DDoTesting["Layers_Activation"]:
            original_layeractivation = self.Layers_Activation[0]
            for layeractivation in self.DLayerActivationRange:
                if layeractivation != original_layeractivation:
                    self.Layers_Activation = [layeractivation]*len(self.Layers_Activation)
                    optimizer_stats = self.DoTest("Layers_Activation_" + layeractivation.name)
                    self.AddTestStats(optimizer_stats, "Layers_Activation_" + layeractivation.name)
                else:
                    self.AddTestStats(original_stats, "Layers_Activation_Orig_" + layeractivation.name)
            self.Layers_Activation = [original_layeractivation]*len(self.Layers_Activation)


        # Testing Neural Network Layers Activation Types
        if self.DDoTesting["GenericNet_Layers_Size"]:
            layers_size = self.DGenericNetworkLayersSizeRange
            original_layers_size = self.Layers_Size
            for layers_conf in range(0,len(layers_size)):
                layersize = layers_size[layers_conf]
                if layersize != original_layers_size:
                    self.Layers_Size = layersize
                    self.Layers_Types = [self.Layers_Types[0]] * len(layersize)
                    self.Layers_Activation = [self.Layers_Activation[0]] * len(layersize)
                    self.Layers_Dropout = [self.Layers_Dropout[0]] * len(layersize)
                    layersize_stats = self.DoTest("Layers_Size_" + str(layersize))
                    self.AddTestStats(layersize_stats, "Layers_Size_" + str(layersize))
                else:
                    self.AddTestStats(original_stats, "Layers_Size_" + str(layersize))
            self.Layers_Size = original_layers_size
            self.Layers_Types = [self.Layers_Types[0]] * len(original_layers_size)
            self.Layers_Activation = [self.Layers_Activation[0]]* len(original_layers_size)
            self.Layers_Dropout = [self.Layers_Dropout[0]] * len(original_layers_size)

        if self.EmbeddingLayer:
            # Testing Embedding Layer Dimension
            if self.DDoTesting["EmbeddingSize"]:
                original_embeddingsize = self.EmbeddingSize
                for embeddingsize in self.DEmbeddingSizeRange:
                    if (embeddingsize != original_embeddingsize):
                        self.EmbeddingSize = embeddingsize
                        batch_stats = self.DoTest("EmbeddingSize_"+str(embeddingsize))
                        self.AddTestStats(batch_stats, "EmbeddingSize_"+str(embeddingsize))
                    else:
                        self.AddTestStats(original_stats, "EmbeddingSize_Orig_"+str(embeddingsize))
                self.EmbeddingSize = original_embeddingsize

            # Testing Embedding Layer Dimension
            if self.DDoTesting["EmbeddingDims"]:
                original_embeddingdims = self.EmbeddingDims
                for embeddingdims in self.DEmbeddingDimsRange:
                    if (embeddingdims != original_embeddingdims):
                        self.EmbeddingDims = embeddingdims
                        batch_stats = self.DoTest("EmbeddingDims_"+str(embeddingdims))
                        self.AddTestStats(batch_stats, "EmbeddingDims_"+str(embeddingdims))
                    else:
                        self.AddTestStats(original_stats, "EmbeddingDims_Orig_"+str(embeddingdims))
                self.EmbeddingDims = original_embeddingdims

        self.WriteTestStats(self.TestingStatistics_df)


    def initTestTraining(self) -> None:

        self.initTestingStatistics()

        self.TestingFileName =  self.DTestingStatisticsDir + self.DTestingFilePrefix + \
                                self.TestingTestName + self.DTestingExtension

        if self.DTestingPartialFile:
            self.TestingPartialFileName = self.DTestingStatisticsDir + self.DTestingFilePrefix + \
                                          self.TestingTestName + "_Partial" + self.DTestingExtension
            if not self.TestingAppendStats or not Path(self.TestingPartialFileName).is_file():
                file = open(self.TestingPartialFileName, 'w')
                file.close()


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