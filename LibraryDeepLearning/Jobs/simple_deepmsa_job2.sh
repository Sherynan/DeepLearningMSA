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
DEEPMSA_HOME="/home/deepmsa/DeepLearningMSA"
TEST_HOME="/hadoop/HDFSdisks/data2"
BALIBASE_DIR=$TEST_HOME"/Balibase"
BALIBASE_DATASET="/BAliBASE_R1-5"
REFERENCIA="RV11"
DIRECTORIO="${BALIBASE_DIR}${BALIBASE_DATASET}/${REFERENCIA}"
#DIRECTORIO=$BALIBASE_DIR+"../Test/"
RESULTS_DIR="${TEST_HOME}/DeepMSA/Results"
EXCLUDE_DIRS="--exclude .git --exclude *.pth --exclude ${DEEPMSA_HOME}/.git --exclude ${DEEPMSA_HOME}/LibraryDeepLearning/Output/Models/"

## Sincronizar código front-end con nodos workers/slaves
if [ [`hostname` != "babel.udl.cat"] ]
then
	# Sincronizar archivo trabajo con respecto archivos front-end (copiar modificaciones código)
	echo "Synchronizing source files to "`hostname`
	rsync -rvz $EXCLUDE_DIRS -e ssh babel.udl.cat:"${DEEPMSA_HOME}/" $DEEPMSA_HOME

	# Sincronizar Balibase Datasets.
	echo "Synchronizing Balibase Datasets ($BALIBASE_DIR) files to "`hostname`
	echo "CMD: 	rsync -rvz -e ssh babel.udl.cat:"${BALIBASE_DIR}/" $BALIBASE_DIR"
	rsync -rvz -e ssh babel.udl.cat:"${BALIBASE_DIR}/" $BALIBASE_DIR
fi

## Activate micromamba python environment
eval "$(micromamba shell hook --shell bash)"
micromamba activate deeplearningmsa


# Configuración Entrenamiento
EPOCAS="1000"
BATCHS_SIZE="1000"
ARCHITETURE="-gls 1000 1500 500 100 1 \
			 -gld 0.01 0.005 0.005 0.001 0 \
			 -glt linear linear linear linear linear \
			 -gla relu relu relu relu relu"
EXPERIMENTE_NAME="DATASET"

DATASET=$DIRECTORIO"/BB11001.tc_pri_lib"
NAME=$(basename "$DATASET")
NAME="${NAME%.*}"
RESULTS_FILE_NAME="${JOB_NAME}_${REFERENCIA}_${NAME}"

## Change working directory
cd ~/DeepLearningMSA/LibraryDeepLearning
echo "Do Training on "`pwd`

echo "Procesando fichero $DATASET con nombre $NAME en el nodo "`hostname`

echo "python ./DNN-TCoffee_v1.py --experiment_name "Library${JOB_NAME}_${NAME}_A1000-1500-500-100-1" $DATASET \
		-o ../NewLibs/${RESULTS_FILE_NAME}.new_A1000-1500-500-100-1 -a generic -ai 6 -ao 1 -el \
		--embedding_dims 10 $ARCHITETURE --dropout 0.005 -b $BATCHS_SIZE  \
		--training_end_cond byAccuracyThreshold -e $EPOCAS -tecv 0.16 -teci 40 --optimizer adam -dn --learning_rate 0.0001  \
		--n_alignment --n_align_dir "${RESULTS_DIR}/Output/Alignments/" --n_stats --n_stats_file ${RESULTS_DIR}/Output/${RESULTS_FILE_NAME}_A1000-1500-500-100-1_Epochs${EPOCAS}.AligStats.csv  \
		--training_executions_number 3 --n_stats_name ${s}EXPERIMENTE_NAME} --n_add_neural_stats --n_add_stats -ln -dn -dnt MaxMin "

python ./DNN-TCoffee_v1.py --experiment_name "Library${RESULTS_FILE_NAME}_A1000-1500-500-100-1" $DATASET \
		-o "${RESULTS_DIR}/NewLibs/${RESULTS_FILE_NAME}.new_A1000-1500-500-100-1" -a generic -ai 6 -ao 1 -el \
		--embedding_dims 10 $ARCHITETURE --dropout 0.005 -b $BATCHS_SIZE  \
		--training_end_cond byAccuracyThreshold -e $EPOCAS -tecv 0.16 -teci 40 --optimizer adam -dn --learning_rate 0.0001  \
		--n_alignment --n_align_dir "${RESULTS_DIR}/Output/Alignments/" --n_stats --n_stats_file "${RESULTS_DIR}/Output/${RESULTS_FILE_NAME}_A1000-1500-500-100-1_Epochs${EPOCAS}.AligStats.csv"  \
		--training_executions_number 3 --n_stats_name $EXPERIMENTE_NAME --n_add_neural_stats --n_add_stats -ln -dn -dnt MaxMin 


## Sincronizar resultados nodo worker/slave en el front-end
if [ [`hostname` != "babel.udl.cat"] ]
then
	# Sincronizar archivos worker con los archivos front-end (copiar modificaciones resultados)
	echo "Synchronizing archivos worker from "`hostname`
	rsync -rvz $EXCLUDE_DIRS -e ssh "${DEEPMSA_HOME}/" babel.udl.cat:$DEEPMSA_HOME

	# Sincronizar resultados worker (copiar modificaciones resultados)
	echo "Synchronizing results files from "`hostname`
	rsync -rvz -e ssh "${RESULTS_DIR}/" babel.udl.cat:$RESULTS_DIR
fi

echo "Job $JOB_NAME ($JOB_ID) done on "`hostname`