#!/bin/bash

set -e

export PATH

echo "$1"
python Lenstronomy_modeling.py $1

mkdir output_modeling
mv *.pdf output_modeling
mv *.png output_modeling
mv *.txt output_modeling
tar -czvf output_${1}.tar.gz output_modeling/
