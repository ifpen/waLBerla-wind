""" actuatorDiskInterp_test/postprocess.py

Compares average power and thrust to referene run, plots thurst and power curves.

"""


import argparse
import re
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('folder', type=Path, help='parent folder to runs')
parser.add_argument('--plot', action='store_true', default=False)
args = parser.parse_args()

TEST_FOLDER = Path(__file__).parent.resolve()
REF_FOLDER = TEST_FOLDER / 'ref'
RESULTS_FOLDER = args.folder.resolve()
assert RESULTS_FOLDER.is_dir(), f'Folder {RESULTS_FOLDER} does not exist.'

rotor_diameter = 126 # m
rotor_area = np.pi * (rotor_diameter / 2.0)**2

results = []
for run_folder in sorted(RESULTS_FOLDER.glob('*/')):

    # get imposed inflow velocity from input file
    with open(run_folder / 'input.prm','r') as f:
        content = f.read()
        inlet_u = re.search(
            r'velocity_SI\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)',
            content
            ).group(1)
    inlet_u = float(inlet_u)

    pattern = r'-\s*(C_[lt])\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
    with open(run_folder / 'WindTurbine_Logging_concurrent.log','r') as f:
        content = f.read()
        conversion = {
            key: float(value)
            for key, value in re.findall(pattern, content)
        }

    data = np.loadtxt(
        run_folder / 'TurbineOutput/Turbine1/Disk_Turbine_Performances.txt',
        delimiter='\t'
        )
    
    # calculate average for last 10% of timesteps
    window_size = int( len(data) * 0.1 )
    data_avg = np.mean(data[-window_size:,:], axis=0)

    _, _, rotor_u, rotor_rho, rotor_cp, rotor_ct = data_avg
    dyn_pressure = 0.5 * rotor_rho * rotor_u**2.0
    dyn_force = dyn_pressure * rotor_area

    thrust = rotor_ct * dyn_force
    power = rotor_cp * rotor_u * dyn_force

    # get the average inflow velocity from the line output
    # because of the very coarse mesh and short run,
    # the selected velocity is not exactly the inlet velocity
    inflow = np.loadtxt(
        run_folder / 'LineOutput/LineOutput00_Line00.txt',
        comments='///'
        )
    avg_inflow = np.mean(inflow,axis=0)[3]
    avg_inflow *= conversion['C_l'] / conversion['C_t']
    
    results.append([inlet_u,avg_inflow,thrust,power])


results = np.array(results)
with open( RESULTS_FOLDER / 'avg.dat', 'w') as f:
    f.write('input_u,avg_u,avg_thrust,avg_power\n')
    np.savetxt(f,results,delimiter=',',)


# may not always be the case!
app_name = RESULTS_FOLDER.name
ref_results = np.loadtxt( REF_FOLDER / f'{app_name}.dat',skiprows=1,delimiter=',')
if results.shape[0] == ref_results.shape[0]:
    np.testing.assert_allclose(results,ref_results,rtol=1e-5)
else:
    for row in results:
        index_ref = np.argwhere(ref_results[:,0] == row[0])
        np.testing.assert_allclose(row,ref_results[index_ref,:].squeeze(),rtol=1e-5)


if args.plot:
    
    import matplotlib.pyplot as plt
    
    operation_data = np.loadtxt(
        TEST_FOLDER / 'ref' / 'operational_data.txt',
        comments='//'
        )
    ref_u, _, _, ref_power, ref_thrust = operation_data.T

    fig, axs = plt.subplots(1,2,layout='constrained',sharex=True)

    axs[0].plot(ref_u,ref_thrust/1e3,'-k')
    axs[0].plot(results[:,1],results[:,2]/1e6,'o')
    axs[0].set_ylabel('thrust, MN')

    axs[1].plot(ref_u,ref_power/1e3,'-k',label='operational_data.txt')
    axs[1].plot(results[:,1],results[:,3]/1e6,'o',label='current')
    axs[1].set_ylabel('power, MW')
    axs[1].legend()

    for ax in axs:
        ax.grid()
        ax.set(xlabel=r'$U_\infty$, m/s')
    fig.savefig( RESULTS_FOLDER / 'graph_power.png')


