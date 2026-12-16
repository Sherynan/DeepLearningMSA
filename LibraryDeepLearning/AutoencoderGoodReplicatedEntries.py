import LibraryDeepLearning
from LibraryDeepLearning import main
import sys

HomeDirectory = '/content/drive/MyDrive/Formacion/Deep_Learning/DeepLearningMSA/'
DatasetsDirectory = HomeDirectory+'Test/'
HomeDirectory = ".\\"
DatasetsDirectory = HomeDirectory+'Test\\'
Dataset = DatasetsDirectory+'BB12043.tc_pri_lib'
OutputLibrary = HomeDirectory + 'NewLibs/' + 'BB12043.new_1000_rep_pri_lib'
Dataset = DatasetsDirectory+'BB11001.tc_pri_lib'
OutputLibrary = HomeDirectory + 'NewLibs/' + 'BB11001.new_500_rep_pri_lib'
Args_str =    "./TestLibraryDeepLearning.py " + \
              Dataset + \
              " -o " + OutputLibrary + \
              " -a autoencoder" \
              " -er 3" \
              " -erc 1 3 5" \
              " -ai 7" \
              " -ao 1" \
              " -gld 0 0 0" \
              " -glt linear linear linear" \
              " -gla sigmoid sigmoid sigmoid" \
              " -ln" \
              " -d 0.10" \
              " -b 25" \
              " -e 500" \
              " -to sgd"
#Args_str =  "./TestLibraryDeepLearning.py" \
#            "-h"
#Args_str = './TestLibraryDeepLearning.py -h'
sys.argv = Args_str.split(' ')
print(Args_str)
print(sys.argv)
main()