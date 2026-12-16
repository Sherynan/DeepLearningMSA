#!/bin/bash

## declare cluster nodes
declare -a nodes=("client1" "client2" "client3" "client4")

# Definir variables de entorno
DEEPMSA_HOME="/home/deepmsa/DeepLearningMSA"
TEST_HOME="/hadoop/HDFSdisks/data2"
BALIBASE_DIR=$TEST_HOME"/Balibase"
BALIBASE_DATASET="/BAliBASE_R1-5"
REFERENCIA="RV11"
DIRECTORIO="${BALIBASE_DIR}${BALIBASE_DATASET}/${REFERENCIA}"
#DIRECTORIO=$BALIBASE_DIR+"../Test/"
RESULTS_DIR="${TEST_HOME}/DeepMSA/Results"

## loop through cluster nodes a syncronize jobs output
for i in "${nodes[@]}"
do
	if [ [$i != "babel.udl.cat"] ]
	then
		# Sincronizar Balibase Datasets.
		echo "Synchronizing Balibase Datasets ($BALIBASE_DIR) files to $i"
		rsync -avz -e ssh "${BALIBASE_DIR}/" $i":"$BALIBASE_DIR
	fi
done