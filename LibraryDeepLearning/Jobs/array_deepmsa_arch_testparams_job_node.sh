#!/bin/bash

## Specifies the interpreting shell for the job.
#$ -S /bin/bash

## Specifies that all environment variables active within the qsub utility be exported to the context of the job.
#$ -V

## Execute the job from the current working directory.
#$ -cwd 

## The  name  of  the  job.
#$ -N ParamTest_ArchSize_2000_Node

## Reserve full node.
#$ -pe smp 16

## Send an email at the start and the end of the job.
#$ -m as

## The email to send the queue manager notifications. 
#$ -M Nando.Cores@gmail.com

#$ -j y
#$ -o ~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/
##$ -o ~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/$JOB_NAME.o$JOB_ID

# Indicar a SGE que se trata de un trabajo conjunto, con "tareas“ numeradas 1 a 25:
#$ -t 1-6

# Definir variables de entorno
DEEPMSA_HOME=$HOME"/DeepLearningMSA"
TEST_HOME="/hadoop/HDFSdisks/data2"
BALIBASE_DIR=$TEST_HOME"/Balibase"
#BALIBASE_DATASET="/BAliBASE_R1-5"
#REFERENCIA="RV11"
#DIRECTORIO="${BALIBASE_DIR}${BALIBASE_DATASET}/${REFERENCIA}"
TEST_DIR="/Test"
TEST="Arch_Test"
DIRECTORIO="${BALIBASE_DIR}${TEST_DIR}/${TEST}"
RESULTS_DIR="${TEST_HOME}/DeepMSA/Results"
OUTPUT_DIR="Output/"
OUTPUT_HOME=$TEST_HOME"/"${OUTPUT_DIR}
EXCLUDE_DIRS="--exclude .git --exclude *.pth --exclude ${DEEPMSA_HOME}/.git --exclude ${DEEPMSA_HOME}/LibraryDeepLearning/Output/Models/"

## Sincronizar código front-end con nodos workers/slaves
if [ [`hostname` != "babel.udl.cat"] ]
then
	# Borrar ficheros no necesarios
	bash Jobs/clean_local.sh

	# Sincronizar archivo trabajo con respecto archivos front-end (copiar modificaciones código)
	echo "Synchronizing source files to "`hostname`
	echo "sync -rvz --exclude $EXCLUDE_DIRS -e ssh babel.udl.cat:"${DEEPMSA_HOME}/" $DEEPMSA_HOME"
	rsync -rqz $EXCLUDE_DIRS -e ssh babel.udl.cat:"${DEEPMSA_HOME}/" $DEEPMSA_HOME

	# Sincronizar Balibase Datasets.
	echo "Synchronizing Balibase Datasets ($BALIBASE_DIR) files to "`hostname`
	echo "rsync -rvz -e ssh babel.udl.cat:"${BALIBASE_DIR}/" $BALIBASE_DIR"
	rsync -rqz -e ssh babel.udl.cat:"${BALIBASE_DIR}/" $BALIBASE_DIR
fi

## Activate micromamba python environment
eval "$(micromamba shell hook --shell bash)"
micromamba activate deeplearningmsa
 

# Patrón de búsqueda
PATRON="*.tc_pri_lib"

# Configuración Entrenamiento
EPOCAS="2000"
BATCHS_SIZE="1000"
ARCHITECTURE="-gls 1000 1500 500 100 1 \
			   -gld 0.01 0.005 0.005 0.001 0 \
			   -glt linear linear linear linear linear \
			   -gla relu relu relu relu relu"
EXPERIMENTE_NAME="BALIBASE_${REFERENCIA}"
EXPERIMENTE_NAME="BALIBASE"
TECI="100"
TECV="0.005"
LEARNING_RATE="0.0001"
EXECS_NUMBER="5"
RANDOM_SEED="--random_seed"


## Change working directory
cd ~/DeepLearningMSA/LibraryDeepLearning
echo ""
echo "Do Training on "`pwd`

# Crear array con los ficheros encontrados
mapfile -t archivos < <(find "$DIRECTORIO" -maxdepth 3 -type f -name "$PATRON" | sort)
echo "Se procesaran ${#archivos[@]} archivos."
echo "Se procesaran ${#archivos[@]} archivos: ${archivos[*]}"

# Procesar el archivo que me toca en el array
if [ $SGE_TASK_ID -gt ${#archivos[@]} ]
then
	echo "No hay fichero de entrada disponible para la tarea $SGE_TASK_ID (total ficheros $DIRECTORIO:  ${#archivos[@]}) en el nodo "`hostname`
	echo ""
else
	DATASET=${archivos[$SGE_TASK_ID-1]}
	NAME=$(basename "$DATASET")
	NAME="${NAME%.*}"
	RESULTS_FILE_NAME="${JOB_NAME}_${TEST}_${NAME}"

	echo "Procesando $SGE_TASK_IDº fichero $DATASET con nombre $NAME en el nodo "`hostname`
	mkdir "${RESULTS_DIR}/Output/${JOB_ID}"

	echo "python .DNN-TCoffee_v1.py --experiment_name "Library${JOB_NAME}_${NAME}_Epochs${EPOCAS}_Teci${TECI}_Tecv${TECV}_Lr${LEARNING_RATE}" $DATASET \
			-o "${RESULTS_DIR}/NewLibs/${RESULTS_FILE_NAME}.new_Arch" -a generic -ai 6 -ao 1 -el \ 
			--embedding_dims 10 "${ARCHITECTURE}" --dropout 0.005 -b $BATCHS_SIZE  \
			--training_end_cond 'byAccuracyThreshold_&_Loss' -e $EPOCAS -tecv ${TECV} -teci ${TECI} --optimizer adam -dn --learning_rate  ${LEARNING_RATE} \
			--n_alignment --n_align_dir "${OUTPUT_DIR}/Alignments/" --n_align_steps 500 --n_stats --n_stats_file "${JOB_ID}/${RESULTS_FILE_NAME}_Epochs${EPOCAS}_Teci${TECI}_Tecv${TECV}_Lr${LEARNING_RATE}.AligStats.csv" \
			--n_stats_name ParameterTesting_ArchSize_${JOB_NAME} --n_add_neural_stats \
			--training_executions_number ${EXECS_NUMBER} --n_add_stats --library_normalized --dataset_normalized -dnt MaxMin \
			--do_testing -tn ParameterTesting_ArchSize --t_show_stats --t_add_stats \
			${RANDOM_SEED} "

	python ./DNN-TCoffee_v1.py --experiment_name "Library${JOB_NAME}_${NAME}_Epochs${EPOCAS}_Teci${TECI}_Tecv${TECV}_Lr${LEARNING_RATE}" $DATASET \
			-o "${RESULTS_DIR}/NewLibs/${RESULTS_FILE_NAME}.new_Arch" -a generic -ai 6 -ao 1 -el \
			--embedding_dims 10 -gls 1000 1500 500 100 1 -gld 0.01 0.005 0.005 0.001 0 \
			-glt linear linear linear linear linear -gla relu relu relu relu relu --dropout 0.005 -b $BATCHS_SIZE  \
			--training_end_cond 'byAccuracyThreshold_&_Loss' -e $EPOCAS -tecv ${TECV} -teci ${TECI} --optimizer adam -dn --learning_rate  ${LEARNING_RATE} \
			--n_alignment --n_align_dir "${OUTPUT_DIR}/Alignments/" --n_align_steps 500 --n_stats --n_stats_file "${JOB_ID}/${RESULTS_FILE_NAME}_Epochs${EPOCAS}_Teci${TECI}_Tecv${TECV}_Lr${LEARNING_RATE}.AligStats.csv" \
			--n_stats_name ParameterTesting_ArchSize_${JOB_NAME} --n_add_neural_stats \
			--training_executions_number ${EXECS_NUMBER}  --n_add_stats --library_normalized --dataset_normalized -dnt MaxMin \
			--do_testing -tn ParameterTesting_ArchSize --t_show_stats --t_add_stats \
			${RANDOM_SEED}

	cp -r ${JOB_ID} "${RESULTS_DIR}/Statistics/"

fi


## Sincronizar resultados nodo worker/slave en el front-end
if [ [`hostname` != "babel.udl.cat"] ]
then
	# Sincronizar archivos worker con los archivos front-end (copiar modificaciones resultados)
	echo "Synchronizing archivos worker from "`hostname`
	rsync -rqz $EXCLUDE_DIRS -e ssh "${DEEPMSA_HOME}/" babel.udl.cat:$DEEPMSA_HOME

	# Sincronizar resultados worker (copiar modificaciones resultados)
	echo "Synchronizing results files from "`hostname`
	rsync -rqz -e ssh "${RESULTS_DIR}/" babel.udl.cat:$RESULTS_DIR
fi

echo "Job $JOB_NAME ($JOB_ID:$SGE_TASK_ID) done on "`hostname`