#!/bin/bash

## declare cluster nodes
declare -a nodes=("client1" "client2" "client3" "client4")

## loop through cluster nodes a syncronize jobs output
for i in "${nodes[@]}"
do
   echo "Synchronizing $i"
   echo "rsync -avz -e ssh $i":"~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/ ~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/"
   rsync -avz -e ssh $i":"~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/ ~/DeepLearningMSA/LibraryDeepLearning/Jobs/output/
done