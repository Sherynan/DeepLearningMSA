#!/bin/bash

# Script for removing files for several DeepMsa folders on several nodes for an user
#   + folders variable has the list of folders to be cleanned.
#   + nodes variable has the list of nodes to clean up.


# Definir variables de entorno
DEEPMSA_HOME="$HOME/DeepLearningMSA"

## declare cluster nodes
declare -a nodes=("babel.udl.cat" "client1" "client2" "client3" "client4")
declare -a folders=(	"LibraryDeepLearning/Output/Models/CheckPoints" \
						"LibraryDeepLearning/Output/Models" \
						"LibraryDeepLearning/Output/output/Models" \
						"LibraryDeepLearning/Output/output/Models/CheckPoints" \
				  	)

## loop through cluster nodes a syncronize jobs output
for node in "${nodes[@]}"
do
	for folder in "${folders[@]}"
	do
		# Clean DeepMSA output files.du -
		echo "Cleaning DeepMSA folder $folder files from node $node."
		echo "ssh $node rm $DEEPMSA_HOME/$folder/*"
		ssh $node "rm -f $DEEPMSA_HOME/$folder/*"
	done
done