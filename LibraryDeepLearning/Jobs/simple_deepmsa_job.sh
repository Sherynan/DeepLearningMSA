#!/bin/bash

## Specifies the interpreting shell for the job.
#$ -S /bin/bash

## Specifies that all environment variables active within the qsub utility be exported to the context of the job.
#$ -V

## Execute the job from the current working directory.
#$ -cwd 

## The  name  of  the  job.
#$ -N LibDNN_BB11001

## Reserve full node.
#$ -pe smp 16

## Send an email at the start and the end of the job.
#$ -m as

## The email to send the queue manager notifications. 
#$ -M Nando.Cores@gmail.com

#$ -j y
#$ -o ~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/$JOB_NAME.o$JOB_ID


# Definir variables de entorno
DEEPMSA_HOME=$HOME"/DeepLearningMSA"
EXCLUDE_DIRS="--exclude .git --exclude *.pth --exclude ${DEEPMSA_HOME}/.git --exclude ${DEEPMSA_HOME}/LibraryDeepLearning/Output/Models/"

## Sincronizar código front-end con nodos workers/slaves
if [ [`hostname` != "babel.udl.cat"] ]
then
	# Sincronizar archivo trabajo con respecto archivos front-end (copiar modificaciones código)
	echo "Synchronizing source files to "`hostname`
	rsync -rvz --exclude $EXCLUDE_DIRS -e ssh babel.udl.cat:DeepLearningMSA/ ~/DeepLearningMSA
fi

## Activate micromamba python environment
eval "$(micromamba shell hook --shell bash)"
micromamba activate deeplearningmsa

## Change working directory
cd ~/DeepLearningMSA/LibraryDeepLearning
echo "Do Training on "`pwd`

python ./DNN-TCoffee_v1.py --experiment_name LibraryBB11001_A1000-1500-500-100-1 ../Test/BB11001.tc_pri_lib \
		-o ../NewLibs/BB11001.new_A1000-1500-500-100-1 -a generic -ai 6 -ao 1 -el --embedding_dims 10 -gls 1000 1500 500 100 1 \
		-gld 0.01 0.005 0.005 0.001 0 -glt linear linear linear linear linear -gla relu relu relu relu relu --dropout 0.005 -b 1000  \
		--training_end_cond byAccuracyThreshold -e 1000 -tecv 0.16 -teci 40 --optimizer adam -dn --learning_rate 0.0001  \
		--n_alignment --n_align_dir ./Output/Alignments/ --n_stats --n_stats_file ./Output/BB11001_A1000-1500-500-100-1_Epochs300.AligStats.csv  \
		--training_executions_number 1 --n_stats_name TC_Progress_Embedding --n_add_neural_stats --n_add_stats -ln -dn -dnt MaxMin 


## Sincronizar resultados nodo worker/slave en el front-end
if [ [`hostname` != "babel.udl.cat"] ]
then
	# Sincronizar archivos worker con los archivos front-end (copiar modificaciones resultados)
	echo "Synchronizing results files from "`hostname`
	rsync -rvz --exclude $EXCLUDE_DIRS -e ssh ~/DeepLearningMSA/ babel.udl.cat:DeepLearningMSA
fi

echo "Job $JOB_NAME ($JOB_ID) done on "`hostname`