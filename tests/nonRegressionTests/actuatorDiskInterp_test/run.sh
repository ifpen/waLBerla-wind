#!/bin/bash

set -euo pipefail


TEST_FOLDER=$( realpath $( dirname "$0" ) )
TEMPLATE_FOLDER="$TEST_FOLDER/template"

# defaults
TARGET="CPU"
RUN_ALL=false
PLOT=false

# Accept tags in any order
for arg in "$@"; do
    case "$arg" in
        CPU)
            TARGET="CPU"
            ;;
        GPU)
            TARGET="GPU"
            ;;
        --all)
            RUN_ALL=true
            ;;
        --plot)
            PLOT=true
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: $0 [CPU|GPU] [--all] [--plot]" >&2
            exit 1
            ;;
    esac
done

if [[ "$TARGET" == "GPU" ]]; then
    EXEC="TurbineLBM_GPU_CP"
    N_CORES=1
else
    EXEC="TurbineLBM_CPU_CP"
    N_CORES=6
fi


if [[ "$RUN_ALL" == true ]]; then
    velocities=(5 10 15 20)
else
    velocities=(10)
fi


RESULTS_FOLDER="${TEST_FOLDER}/results/${EXEC}"
# clean previous runs
rm -rf $RESULTS_FOLDER
mkdir -p $RESULTS_FOLDER

cd $RESULTS_FOLDER
for velocity in "${velocities[@]}"; do
    run_name=$( printf "%02dms" "${velocity}" )

    cp -r $TEMPLATE_FOLDER $RESULTS_FOLDER/${run_name}
    cd $run_name

    # optional improvement: multiply the number of timesteps to have the same
    # number of flow-through cycles.
    sed -i "s/velocity_SI[[:space:]]*[0-9.]*;/velocity_SI    $velocity;/" input.prm

    mpirun -np $N_CORES "$EXEC" input.prm

    cd $RESULTS_FOLDER
done

cd $TEST_FOLDER
args_post=""
[[ $PLOT == true ]] && args_post="${args_post} --plot"
python postprocess.py $RESULTS_FOLDER $args_post
