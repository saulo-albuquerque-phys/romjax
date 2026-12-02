#!/bin/bash
# Build every (variant, model) pair that has no report.json yet, one at a time (8 GB RAM).
PY=${PY:-python}
VARIANTS=${VARIANTS:-"model_1_downsampling model_3_downsampling_amp_pha_pn_res model_4_pca model_2_amp_pha_pn_res"}
MODELS=${MODELS:-"IMRPhenomTHM SEOBNRv5HM TEOBResumS NRHybSur3dq8"}
for v in $VARIANTS; do for m in $MODELS; do
  [ -f models/$m/$v/report.json ] && { echo "skip $m/$v"; continue; }
  echo "=== $m/$v $(date +%H:%M)"
  PYTHONPATH=src $PY scripts/build_model.py $m $v > /dev/null 2> models/.err_${m}_${v} \
    && rm -f models/.err_${m}_${v} && tail -1 models/$m/$v/build.log || echo "FAILED $m/$v"
done; done
echo ALL DONE $(date +%H:%M)
