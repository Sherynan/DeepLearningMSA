#!/bin/bash 

DIRECTORIO_RESULTS=$1
RESULTS_FILENAME=$2
PATRON="*Mean.csv"

echo "Procesando directorio resultados $DIRECTORIO_RESULTS." >&2
echo "$DIRECTORIO_RESULTS/$PATRON" >&2

(
    head -n 1 "$DIRECTORIO_RESULTS"/$PATRON | tail -n 1
    for f in "$DIRECTORIO_RESULTS"/$PATRON; do
        echo "concatenando fichero $f." >&2
        sed -n '2,$p' "$f"
    done | sort -t';' -k4,4 -d
) > $DIRECTORIO_RESULTS/$RESULTS_FILENAME