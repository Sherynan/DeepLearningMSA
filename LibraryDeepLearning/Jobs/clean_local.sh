#!/bin/bash

# Script for removing files for several DeepMsa folders on several nodes for an user
#   + folders variable has the list of folders to be cleanned.
#   + nodes variable has the list of nodes to clean up.


# Definir variables de entorno
DEEPMSA_HOME=$1

## declare cluster nodes
declare -a folders=(	"LibraryDeepLearning/Output/Models/CheckPoints" \
						"LibraryDeepLearning/Output/Models" \
						"LibraryDeepLearning/Output/output/Models" \
						"LibraryDeepLearning/Output/output/Models/CheckPoints" \
				  	)

## loop through cluster nodes a syncronize jobs output
for folder in "${folders[@]}"
do
	# Clean DeepMSA output files.du -
	echo "Cleaning DeepMSA folder $folder files"
	echo "rm $DEEPMSA_HOME/$folder/*"
	rm -f "$DEEPMSA_HOME/$folder/"*
done